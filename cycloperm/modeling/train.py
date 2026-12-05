"""Train and rigorously evaluate baseline permeability models.

Protocol (per seed):
  1. Split by scaffold into train / val / test (test is never used for any decision).
  2. For each model, tune hyperparameters with scaffold-grouped CV *inside train only*.
  3. Compare models on validation; report test once as the unbiased estimate.
  4. Repeat over several seeds and report mean +/- std (a single split is very noisy).

GNN models (gcn, dmpnn, and the graph+descriptor hybrid dmpnn_desc) take SMILES directly and use fixed hyperparameters with early stopping
on a held-out slice of the training data (no grouped-CV search: far too slow for a laptop).

Run:  python -m cycloperm.modeling.train --seeds 42 43 44
      python -m cycloperm.modeling.train --models gcn dmpnn   # only the GNNs; results are merged
                                                              # into the saved baseline results
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import rdkit
import sklearn
from scipy.stats import loguniform, pearsonr, spearmanr
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import torch

from cycloperm import config
from cycloperm.dataset import load_dataset, split_indices
from cycloperm.features import (
    FEATURE_VERSION,
    build_preprocessor,
    featurize_cached,
    pack_smiles_and_descriptors,
)
from cycloperm.modeling.gnn import DEFAULT_EPOCHS, GNNRegressor

logger = logging.getLogger("cycloperm.train")


def banner(title: str) -> None:
    logger.info("\n%s\n %s\n%s", "=" * 70, title, "=" * 70)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def regression_metrics(y_true, y_pred) -> dict[str, float]:
    constant_pred = np.std(y_pred) < 1e-12
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "pearson": np.nan if constant_pred else pearsonr(y_true, y_pred)[0],
        "spearman": np.nan if constant_pred else spearmanr(y_true, y_pred)[0],
    }


# --------------------------------------------------------------------------- #
# Models: every model shares the same leakage-safe preprocessing and a
# standardised target (so SVR's C/epsilon are on a sensible scale).
# --------------------------------------------------------------------------- #
def _wrap(regressor) -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor()),
            ("model", TransformedTargetRegressor(regressor=regressor, transformer=StandardScaler())),
        ]
    )


def model_specs(seed: int, epochs: int = DEFAULT_EPOCHS) -> dict[str, tuple[object, dict]]:
    p = "model__regressor__"
    return {
        "dummy_mean": (_wrap(DummyRegressor(strategy="mean")), {}),
        "ridge_regression": (
            _wrap(Ridge()),
            {p + "alpha": loguniform(1e0, 1e5)},
        ),
        "svm": (
            _wrap(SVR(kernel="rbf")),
            {
                p + "C": loguniform(1e-1, 1e2),
                p + "epsilon": [0.01, 0.05, 0.1, 0.2],
                p + "gamma": ["scale", 1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
            },
        ),
        "random_forest": (
            _wrap(RandomForestRegressor(n_estimators=300, n_jobs=1, random_state=seed)),
            {
                p + "max_features": [0.1, 0.3, "sqrt", 1.0],
                p + "min_samples_leaf": [1, 2, 5],
                p + "max_depth": [None, 20],
            },
        ),
        "hist_gradient_boosting": (
            _wrap(
                HistGradientBoostingRegressor(
                    max_iter=500, early_stopping=True, n_iter_no_change=20, random_state=seed
                )
            ),
            {
                p + "learning_rate": loguniform(2e-2, 2e-1),
                p + "max_leaf_nodes": [8, 15, 31],
                p + "min_samples_leaf": [10, 20, 40],
                p + "l2_regularization": loguniform(1e-3, 1e1),
            },
        ),
        # GNNs: no search space ({}), so fit_with_search just fits them once.
        "gcn": (GNNRegressor(arch="gcn", epochs=epochs, random_state=seed), {}),
        "dmpnn": (GNNRegressor(arch="dmpnn", epochs=epochs, random_state=seed), {}),
        # Hybrid: D-MPNN graph vector + normalised RDKit descriptors in the final MLP.
        "dmpnn_desc": (
            GNNRegressor(arch="dmpnn", use_descriptors=True, epochs=epochs, random_state=seed),
            {},
        ),
    }


def _select(specs: dict, models: list[str] | None) -> dict:
    return {n: v for n, v in specs.items() if not models or n in models}


def _inputs_for(pipe, smiles_all, X_all):
    """What each model consumes: SMILES (GNNs), SMILES + raw descriptors (hybrid), or features."""
    if getattr(pipe, "use_descriptors", False):
        return pack_smiles_and_descriptors(smiles_all, X_all)
    return smiles_all if getattr(pipe, "takes_smiles", False) else X_all


def fit_with_search(pipe, params, X, y, groups, n_iter, cv_folds, grouped, seed):
    """Tune on the training set only. Returns (fitted_estimator, best_params, cv_rmse)."""
    if not params:
        return pipe.fit(X, y), {}, np.nan
    cv = GroupKFold(n_splits=cv_folds) if grouped else KFold(cv_folds, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        pipe, params, n_iter=n_iter, cv=cv, scoring="neg_root_mean_squared_error",
        n_jobs=-1, random_state=seed, refit=True,
    )
    search.fit(X, y, groups=groups if grouped else None)
    return search.best_estimator_, search.best_params_, -search.best_score_


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def diagnose(name, best, y_train, y_test, test_pred) -> None:
    lo, hi = float(y_train.min()), float(y_train.max())
    logger.info(
        "   [Diagnostic] test preds in [%.2f, %.2f] | train targets in [%.2f, %.2f] | test target std %.3f",
        test_pred.min(), test_pred.max(), lo, hi, y_test.std(),
    )
    span = hi - lo
    if test_pred.min() < lo - span or test_pred.max() > hi + span:
        logger.warning("   [WARNING] %s extrapolates far outside the training target range.", name)

    if not hasattr(best, "named_steps"):  # GNNs: nothing sklearn-specific to inspect
        return

    prep = best.named_steps["prep"]
    n_fp = int(prep.named_transformers_["fp"].named_steps["freq"].mask_.sum())
    reg = best.named_steps["model"].regressor_
    if name == "ridge_regression":
        c = reg.coef_
        logger.info("   [Diagnostic] Ridge |coef| L2 %.3f, max %.3f (%d fp + rest descriptors)",
                    np.linalg.norm(c), np.abs(c).max(), n_fp)
    elif name == "svm":
        n_sv = len(reg.support_)
        logger.info("   [Diagnostic] SVR support vectors: %d / %d (%.1f%%)",
                    n_sv, len(y_train), 100 * n_sv / len(y_train))
    elif name == "random_forest":
        imp = reg.feature_importances_
        logger.info("   [Diagnostic] RF importance share: fingerprints %.1f%% (%d feats) | descriptors %.1f%% (%d feats)",
                    100 * imp[:n_fp].sum(), n_fp, 100 * imp[n_fp:].sum(), len(imp) - n_fp)


def _ms(series: pd.Series) -> str:
    sd = series.std() if len(series) > 1 else 0.0
    return f"{series.mean():.3f}±{sd:.3f}"


def print_summary(results: pd.DataFrame) -> None:
    banner("SUMMARY (mean ± std across seeds)")
    for model, g in results.groupby("model", sort=False):
        logger.info("--- %s ---", model.upper())
        for split in ("train", "val", "test"):
            s = g[g["split"] == split]
            logger.info("   %-5s RMSE %s | MAE %s | R2 %s | Spearman %s",
                        split, _ms(s["rmse"]), _ms(s["mae"]), _ms(s["r2"]), _ms(s["spearman"]))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def _read_json(path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _merge_saved_results(results: pd.DataFrame, split: str, prev_meta: dict) -> tuple[pd.DataFrame, bool]:
    """Keep saved rows of models that were not re-run (e.g. baselines when only GNNs are trained).

    Only done when the saved results used the same split type; otherwise they are replaced.
    """
    path = config.REPORTS_DIR / "cv_results.csv"
    if not path.exists():
        return results, False
    prev_split = prev_meta.get("split", split)  # no metadata.json (fresh clone): assume same split
    if prev_split != split:
        logger.warning("Saved results used split=%r, this run uses %r: replacing them.", prev_split, split)
        return results, False
    old = pd.read_csv(path)
    old = old[~old["model"].isin(results["model"].unique())]
    if old.empty:
        return results, False
    logger.info("Keeping saved results for models not re-run: %s", sorted(old["model"].unique()))
    return pd.concat([old, results], ignore_index=True), True


def train_baselines(
    seeds, split="scaffold", n_iter=20, cv_folds=5, save=True, models=None, epochs=DEFAULT_EPOCHS
) -> pd.DataFrame:
    banner("1. DATASET")
    df = load_dataset()
    y_all = df["y"].to_numpy()
    scaffolds = df["scaffold"].to_numpy()
    smiles_all = df["smiles"].to_numpy()  # GNN models consume SMILES directly

    banner("2. FEATURES (computed once; preprocessing is fit per training fold)")
    selected = _select(model_specs(seeds[0], epochs), models)
    if any(not getattr(p, "takes_smiles", False) or getattr(p, "use_descriptors", False)
           for p, _ in selected.values()):
        X_all = featurize_cached(df["smiles"].tolist())
        logger.info("Raw feature matrix: %s | non-finite entries: %d", X_all.shape, int((~np.isfinite(X_all)).sum()))
    else:
        X_all = None
        logger.info("Only graph-only models selected: graph features are built inside the models.")

    rows, first_seed_models, first_seed_params = [], {}, {}
    for k, seed in enumerate(seeds):
        banner(f"3. SEED {seed} ({split} split)")
        tr, va, te = split_indices(df, method=split, seed=seed)
        for label, idx in (("Train", tr), ("Val", va), ("Test", te)):
            y = y_all[idx]
            logger.info("   %-5s n=%-5d mean %.3f | std %.3f | min %.3f | max %.3f",
                        label, len(idx), y.mean(), y.std(), y.min(), y.max())

        for name, (pipe, params) in _select(model_specs(seed, epochs), models).items():
            logger.info("\n--- %s ---", name.upper())
            inputs = _inputs_for(pipe, smiles_all, X_all)
            best, best_params, cv_rmse = fit_with_search(
                pipe, params, inputs[tr], y_all[tr], scaffolds[tr], n_iter, cv_folds,
                grouped=(split == "scaffold"), seed=seed,
            )
            if best_params:
                logger.info("   best params: %s | CV RMSE %.4f", best_params, cv_rmse)
            preds = {}
            for split_name, idx in (("train", tr), ("val", va), ("test", te)):
                preds[split_name] = best.predict(inputs[idx])
                m = regression_metrics(y_all[idx], preds[split_name])
                rows.append({"seed": seed, "model": name, "split": split_name, "cv_rmse": cv_rmse, **m})
                logger.info("   [%-5s] MAE %.4f | RMSE %.4f | R2 %.4f | Spearman %.4f",
                            split_name, m["mae"], m["rmse"], m["r2"], m["spearman"])
            diagnose(name, best, y_all[tr], y_all[te], preds["test"])
            if k == 0:
                first_seed_models[name] = best
                first_seed_params[name] = best_params

    results = pd.DataFrame(rows)
    prev_meta = _read_json(config.MODELS_DIR / "metadata.json") if save else {}
    merged = False
    if save:
        results, merged = _merge_saved_results(results, split, prev_meta)
    print_summary(results)

    # Model selection uses VALIDATION only (never test).
    val = results[(results["split"] == "val") & (results["model"] != "dummy_mean")]
    best_name = val.groupby("model")["rmse"].mean().idxmin()
    logger.info("\nSelected model (lowest mean validation RMSE): %s", best_name)

    if save:
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        for name, model in first_seed_models.items():
            joblib.dump(model, config.MODELS_DIR / f"{name}_model.pkl")
        results.to_csv(config.REPORTS_DIR / "cv_results.csv", index=False)
        summary = results.groupby(["model", "split"])[["mae", "rmse", "r2", "pearson", "spearman"]].mean()
        old_params = prev_meta.get("best_params_first_seed", {}) if merged else {}
        meta = {
            "best_model": best_name,
            "split": split,
            "seeds": sorted(int(x) for x in results["seed"].unique()),
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "feature_version": FEATURE_VERSION,
            "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                         "rdkit": rdkit.__version__, "numpy": np.__version__, "torch": torch.__version__},
            "best_params_first_seed": {**old_params, **first_seed_params},
            "mean_metrics": {f"{m}/{s}": row.to_dict() for (m, s), row in summary.iterrows()},
            "note": "Saved models were fit on the training split of the first seed only.",
        }
        with open(config.MODELS_DIR / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2, default=str)
        logger.info("Saved models, metadata.json and reports/cv_results.csv")

    banner("TRAINING COMPLETE")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[config.RANDOM_SEED + i for i in range(3)])
    ap.add_argument("--split", choices=["scaffold", "random"], default="scaffold")
    ap.add_argument("--n-iter", type=int, default=20, help="random-search candidates per model")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--models", nargs="+", choices=list(model_specs(config.RANDOM_SEED)), default=None,
                    help="train only these models (default: all); saved results of the others are kept")
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS,
                    help="max training epochs for the GNN models (early stopping usually ends sooner)")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train_baselines(args.seeds, args.split, args.n_iter, args.cv_folds, save=not args.no_save,
                    models=args.models, epochs=args.epochs)


if __name__ == "__main__":
    main()
