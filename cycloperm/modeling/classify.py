"""Binary classification + confidence calibration from the SAVED model weights (no retraining).

"Permeable" means measured log PAMPA >= cutoff (default -6.0). Each regression model's predicted
value is its score: score >= cutoff -> predicted permeable, and the raw score feeds AUROC / AUPRC.

Which molecules are used for what (this is what keeps the evaluation honest):
  * The saved weights were fit on the TRAINING split of the first training seed.
    This script rebuilds that exact split (same seed, same code) so nothing it touches was seen in training.
  * VALIDATION split  -> fits the confidence tools (conformal quantile, Platt scaling). No weights change.
  * TEST split        -> evaluated once, never used to fit or tune anything here.
  Evaluating on the whole dataset would include training molecules and inflate every number.

Outputs
  reports/classification_metrics.csv   confusion counts, sensitivity, specificity, AUROC, AUPRC, ... (95 % bootstrap CIs)
  reports/conformal_coverage.csv       does the conformal interval really cover 80/90/95 % of test molecules?
  reports/test_predictions.csv         per-molecule test predictions, probabilities, intervals, calls
  reports/figures/confusion_matrices.(png|pdf), reliability_diagram.(png|pdf)
  models/calibration_data.csv          validation predictions the app uses to compute live confidence
  models/calibration_meta.json         seed, cutoff, sizes (shown in the app)

Run:  python -m cycloperm.modeling.classify --models dummy_mean svm dmpnn dmpnn_desc
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from cycloperm import config
from cycloperm.modeling.confidence import ALPHAS, DEFAULT_CUTOFF, Calibrator

logger = logging.getLogger("cycloperm.classify")

HEADLINE_ALPHA = 0.1  # the 90 % interval used for the per-molecule table
CI_KEYS = ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1", "mcc", "auroc", "auprc"]
PRETTY = {
    "dummy_mean": "Mean baseline",
    "svm": "SVM",
    "dmpnn": "D-MPNN",
    "dmpnn_desc": "D-MPNN + descriptors",
    "gcn": "GCN",
    "random_forest": "Random forest",
    "ridge_regression": "Ridge",
    "hist_gradient_boosting": "Grad. boosting",
    "ensemble": "Ensemble (mean)",
}


# --------------------------------------------------------------------------- #
# Metrics (pure numpy / sklearn; no RDKit or PyTorch needed)
# --------------------------------------------------------------------------- #
def binary_metrics(y_bin, score, call) -> dict:
    """y_bin: true label (1 = permeable). score: continuous predicted value. call: hard 0/1 prediction."""
    y_bin = np.asarray(y_bin, dtype=int)
    call = np.asarray(call, dtype=int)
    n = len(y_bin)
    tp = int(((call == 1) & (y_bin == 1)).sum())
    tn = int(((call == 0) & (y_bin == 0)).sum())
    fp = int(((call == 1) & (y_bin == 0)).sum())
    fn = int(((call == 0) & (y_bin == 1)).sum())

    def div(a, b):
        return a / b if b else float("nan")

    sens, spec = div(tp, tp + fn), div(tn, tn + fp)
    denom = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    both_classes = 0 < y_bin.sum() < n
    return {
        "n": n, "prevalence": float(y_bin.mean()), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": div(tp + tn, n), "balanced_accuracy": (sens + spec) / 2,
        "sensitivity": sens, "specificity": spec, "precision": div(tp, tp + fp), "npv": div(tn, tn + fn),
        "f1": div(2 * tp, 2 * tp + fp + fn), "mcc": div(tp * tn - fp * fn, denom),
        "auroc": float(roc_auc_score(y_bin, score)) if both_classes else float("nan"),
        "auprc": float(average_precision_score(y_bin, score)) if both_classes else float("nan"),
    }


def bootstrap_ci(y_bin, score, call, n_boot: int = 1000, seed: int = 0) -> dict:
    """Percentile 95 % CI for each metric in CI_KEYS, resampling TEST molecules with replacement."""
    y_bin, score, call = (np.asarray(a) for a in (y_bin, score, call))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y_bin), len(y_bin))
        if y_bin[i].min() == y_bin[i].max():
            continue
        draws.append(binary_metrics(y_bin[i], score[i], call[i]))
    d = pd.DataFrame(draws)
    out = {}
    for k in CI_KEYS:
        out[f"{k}_ci_lo"], out[f"{k}_ci_hi"] = float(d[k].quantile(0.025)), float(d[k].quantile(0.975))
    return out


def probability_metrics(y_bin, p, prevalence_ref: float, n_bins: int = 8):
    """Brier score, log loss and expected calibration error (equal-frequency bins) of P(permeable)."""
    y, p = np.asarray(y_bin, dtype=float), np.asarray(p, dtype=float)
    bins = np.array_split(np.argsort(p, kind="stable"), n_bins)
    mean_p = np.array([p[b].mean() for b in bins])
    frac = np.array([y[b].mean() for b in bins])
    weight = np.array([len(b) for b in bins]) / len(p)
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    metrics = {
        "brier": float(np.mean((p - y) ** 2)),
        "brier_prevalence_only": float(np.mean((prevalence_ref - y) ** 2)),  # always predict the calibration prevalence
        "log_loss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
        "ece": float((weight * np.abs(frac - mean_p)).sum()),
    }
    return metrics, (mean_p, frac)


def coverage_rows(name: str, cal: Calibrator, y_true, pred, alphas=ALPHAS) -> list[dict]:
    """Empirical check of the conformal guarantee on held-out test molecules."""
    y_true, pred = np.asarray(y_true, dtype=float), np.asarray(pred, dtype=float)
    label = y_true >= cal.cutoff
    hard = pred >= cal.cutoff
    rows = []
    for a in alphas:
        q = cal.quantile(a)
        call = cal.call(pred, a)
        confident = call != "uncertain"
        correct = (call == "permeable") == label  # only meaningful where confident
        rows.append({
            "model": name, "alpha": a, "nominal_coverage": 1 - a,
            "interval_coverage": float(np.mean(np.abs(y_true - pred) <= q)),
            "half_width_log_pampa": q,
            "label_set_coverage": float(np.mean(correct | ~confident)),
            "frac_confident": float(confident.mean()), "n_confident": int(confident.sum()),
            "accuracy_when_confident": float(correct[confident].mean()) if confident.any() else float("nan"),
            "accuracy_when_uncertain": float((hard == label)[~confident].mean()) if (~confident).any() else float("nan"),
        })
    return rows


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _save(fig, stem) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")


def plot_confusion_matrices(cms: dict, cutoff: float, stem) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(cms), figsize=(3.3 * len(cms), 3.6), squeeze=False)
    labels = [f"< {cutoff:g}", f"≥ {cutoff:g}"]
    for ax, (name, cm) in zip(axes[0], cms.items()):
        pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(pct, vmin=0, vmax=1, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.0%})", ha="center", va="center",
                        color="white" if pct[i, j] > 0.5 else "black", fontsize=10)
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set_xlabel("Predicted log PAMPA")
        ax.set_ylabel("Measured log PAMPA")
        ax.set_title(PRETTY.get(name, name), fontsize=10)
    fig.suptitle(f"Held-out test set, cutoff {cutoff:g} (cells: count and % of measured class)", fontsize=10)
    fig.tight_layout()
    _save(fig, stem)
    plt.close(fig)


def plot_reliability(curves: dict, stem) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    for name, (mean_p, frac) in curves.items():
        ax.plot(mean_p, frac, "o-", ms=4, label=PRETTY.get(name, name))
    ax.set_xlabel("Predicted P(permeable)")
    ax.set_ylabel("Observed fraction permeable")
    ax.set_title("Reliability of P(permeable), held-out test set", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, stem)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def run(models=None, seed=None, cutoff=DEFAULT_CUTOFF, n_boot=1000) -> pd.DataFrame:
    # Heavy imports live here so the metric functions above can be tested without RDKit / PyTorch.
    from cycloperm.dataset import load_dataset, split_indices
    from cycloperm.features import featurize_cached
    from cycloperm.modeling.predict import _load_model
    from cycloperm.modeling.train import _inputs_for

    meta_path = config.MODELS_DIR / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    seed = int(seed if seed is not None else (meta.get("seeds") or [config.RANDOM_SEED])[0])
    split = meta.get("split", "scaffold")

    names = list(models) if models else sorted(p.name.removesuffix("_model.pkl") for p in config.MODELS_DIR.glob("*_model.pkl"))
    if not names:
        raise FileNotFoundError(f"No *_model.pkl files in {config.MODELS_DIR}.")

    df = load_dataset()
    tr, va, te = split_indices(df, method=split, seed=seed)
    y = df["y"].to_numpy()
    logger.info("Rebuilt %s split for seed %d: train %d | val %d | test %d. Cutoff %g.",
                split, seed, len(tr), len(va), len(te), cutoff)

    pipes = {n: _load_model(n) for n in names}
    smiles_all = df["smiles"].to_numpy()
    needs_tabular = any(not getattr(p, "takes_smiles", False) or getattr(p, "use_descriptors", False) for p in pipes.values())
    X_all = featurize_cached(df["smiles"].tolist()) if needs_tabular else None

    preds, cv = {}, None
    cv_path = config.REPORTS_DIR / "cv_results.csv"
    if cv_path.exists():
        cv = pd.read_csv(cv_path)
    for n, pipe in pipes.items():
        inputs = _inputs_for(pipe, smiles_all, X_all)
        preds[n] = (np.asarray(pipe.predict(inputs[va]), dtype=float), np.asarray(pipe.predict(inputs[te]), dtype=float))
        # Integrity check: the saved weights must reproduce the test RMSE recorded when they were trained.
        if cv is not None:
            row = cv[(cv["seed"] == seed) & (cv["model"] == n) & (cv["split"] == "test")]
            if len(row):
                got = float(np.sqrt(np.mean((y[te] - preds[n][1]) ** 2)))
                want = float(row["rmse"].iloc[0])
                flag = "OK" if abs(got - want) < 5e-3 else "MISMATCH - wrong seed/split, or code/weights changed since training"
                logger.info("   %-14s test RMSE %.4f vs recorded %.4f  [%s]", n, got, want, flag)

    real = [n for n in names if n != "dummy_mean"]
    if len(real) >= 2:  # same rule as the app's 'Consensus': the mean of the selected models
        preds["ensemble"] = tuple(np.mean([preds[n][i] for n in real], axis=0) for i in (0, 1))

    y_val, y_test = y[va], y[te]
    label_test = (y_test >= cutoff).astype(int)
    metric_rows, cov_rows, cms, curves = [], [], {}, {}
    test_table = pd.DataFrame({"mol_idx": te, "y_true": y_test, "label_permeable": label_test})
    for n, (p_val, p_test) in preds.items():
        cal = Calibrator(cutoff).fit(p_val, y_val)
        call_hard = (p_test >= cutoff).astype(int)
        prob = cal.p_permeable(p_test)

        m = binary_metrics(label_test, p_test, call_hard)
        ci = bootstrap_ci(label_test, p_test, call_hard, n_boot=n_boot, seed=seed)
        pm, curve = probability_metrics(label_test, prob, cal.prevalence_)
        metric_rows.append({"model": n, "seed": seed, "cutoff": cutoff, **m, **ci, **pm})
        cov_rows += coverage_rows(n, cal, y_test, p_test)
        cms[n] = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        curves[n] = curve

        lo, hi = cal.interval(p_test, HEADLINE_ALPHA)
        test_table[f"{n}_pred"], test_table[f"{n}_p_permeable"] = p_test, prob
        test_table[f"{n}_lo90"], test_table[f"{n}_hi90"] = lo, hi
        test_table[f"{n}_call90"] = cal.call(p_test, HEADLINE_ALPHA)

    metrics = pd.DataFrame(metric_rows)
    coverage = pd.DataFrame(cov_rows)

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    fig_dir = config.REPORTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(config.REPORTS_DIR / "classification_metrics.csv", index=False)
    coverage.to_csv(config.REPORTS_DIR / "conformal_coverage.csv", index=False)
    test_table.to_csv(config.REPORTS_DIR / "test_predictions.csv", index=False)
    shown = {n: cms[n] for n in cms if n != "dummy_mean"}
    plot_confusion_matrices(shown, cutoff, fig_dir / "confusion_matrices")
    plot_reliability({n: curves[n] for n in curves if n != "dummy_mean"}, fig_dir / "reliability_diagram")

    cal_data = pd.DataFrame({"mol_idx": va, "y_true": y_val})
    for n in names:
        cal_data[n] = preds[n][0]
    cal_data.to_csv(config.MODELS_DIR / "calibration_data.csv", index=False)
    (config.MODELS_DIR / "calibration_meta.json").write_text(json.dumps({
        "seed": seed, "split": split, "cutoff": cutoff, "n_calibration": int(len(va)), "n_test": int(len(te)),
        "models": names, "alphas": list(ALPHAS), "created": datetime.now(timezone.utc).isoformat(),
        "note": "Calibration set = validation split; test split is never used to fit anything here.",
    }, indent=2))

    show = ["model", "n", "prevalence", "accuracy", "sensitivity", "specificity", "precision", "auroc", "auprc", "mcc", "brier", "ece"]
    logger.info("\nTEST-SET BINARY CLASSIFICATION (cutoff %g)\n%s", cutoff, metrics[show].round(3).to_string(index=False))
    c = coverage[coverage["alpha"] == HEADLINE_ALPHA][["model", "nominal_coverage", "interval_coverage", "half_width_log_pampa",
                                                       "frac_confident", "accuracy_when_confident", "accuracy_when_uncertain"]]
    logger.info("\nCONFORMAL CHECK on test set (nominal 90 %%)\n%s", c.round(3).to_string(index=False))
    logger.info("\nWrote reports/*.csv, reports/figures/*, models/calibration_data.csv, models/calibration_meta.json")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=None, help="models to evaluate (default: every models/*_model.pkl)")
    ap.add_argument("--seed", type=int, default=None, help="seed whose training split produced the saved weights (default: first seed in metadata.json)")
    ap.add_argument("--cutoff", type=float, default=DEFAULT_CUTOFF, help="log PAMPA >= cutoff is 'permeable'")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for the confidence intervals")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(args.models, args.seed, args.cutoff, args.n_boot)


if __name__ == "__main__":
    main()
