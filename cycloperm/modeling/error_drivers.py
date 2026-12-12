"""Which peptides are the models worst on, and which properties go with large errors?

Follow-up to error_by_chemistry.py (run 'make classify' first; needs reports/test_predictions.csv).
Three exploratory analyses on the seed-42 test split. None of them is used to choose a model.

1. Worst cases. The most badly predicted test peptides (by mean absolute error over the models),
   with their source study, measured value, scaffold and similarity to the training set. Reports
   whether they are over-represented at the -10 floor or in particular source studies.
2. Similarity to the training set. For every test peptide: the highest Tanimoto similarity
   (Morgan bits, radius 2, 2048 bits) to any training peptide. Error is summarised by similarity
   quartile and correlated with similarity for each model.
3. Joint model of error. Mean |error| per molecule is regressed on the chemistry properties
   together, so overlapping properties (size, molecular weight, ring size) are separated, and then
   again after adding (B) similarity to the training set and label extremeness, and (C) source
   study. If a property's coefficient shrinks a lot from A to C, it was standing in for those
   other things. Confidence intervals come from a bootstrap that resamples whole scaffold groups,
   because peptides sharing a scaffold are not independent.

These are associations in observational data, not causal effects.

Outputs (reports/):
  worst_errors.csv, error_vs_similarity.csv, error_drivers_regression.csv

Run from the repository root:
    python -m cycloperm.modeling.error_drivers
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from scipy import stats

from cycloperm import config
from cycloperm.modeling.error_by_chemistry import add_features, load_test_table

logger = logging.getLogger(__name__)

N_WORST = 30
MIN_SOURCE = 30  # sources with fewer test peptides are pooled into "other"
CHEMISTRY = ["n_methyl_amides", "largest_ring", "heavy_atoms", "tpsa", "h_bond_donors"]
# mol_weight is left out of the joint model: it is almost a copy of heavy_atoms (see VIF output).


def saved_split():
    """Dataset plus train/test indices taken from the files `make classify` saved.

    The indices are read from reports/test_predictions.csv (test) and models/calibration_data.csv
    (validation); training is everything else. Re-running the scaffold split instead can give a
    different answer on another machine if RDKit's version differs, so we do not rebuild it.
    """
    from cycloperm.dataset import load_dataset

    df = load_dataset()
    test = pd.read_csv(config.REPORTS_DIR / "test_predictions.csv")["mol_idx"].to_numpy()
    cal_path = config.MODELS_DIR / "calibration_data.csv"
    if cal_path.exists():
        val = pd.read_csv(cal_path)["mol_idx"].to_numpy()
    else:
        logger.warning("%s not found; validation peptides will count as training.", cal_path)
        val = np.array([], dtype=int)
    train = np.setdiff1d(np.arange(len(df)), np.concatenate([test, val]))
    logger.info("Saved split: train %d | validation %d | test %d", len(train), len(val), len(test))
    return df, train, test


def source_lookup() -> pd.DataFrame:
    """Source study per canonical SMILES, from the raw CSV (first record per molecule)."""
    from rdkit import Chem

    raw = pd.read_csv(
        config.RAW_DATA_PATH,
        usecols=[config.SMILES_COL, config.TARGET_COL, "Source"],
        low_memory=False,
    )
    raw = raw[pd.to_numeric(raw[config.TARGET_COL], errors="coerce").notna()]

    def canonical(smiles):
        mol = Chem.MolFromSmiles(str(smiles))
        return None if mol is None else Chem.MolToSmiles(mol)

    raw["smiles"] = raw[config.SMILES_COL].map(canonical)
    return (
        raw.dropna(subset=["smiles"])
        .drop_duplicates("smiles")[["smiles", "Source"]]
        .rename(columns={"Source": "source"})
    )


def max_tanimoto(test_smiles, train_smiles) -> np.ndarray:
    """Highest Tanimoto similarity of each test molecule to any training molecule."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def fps(smiles):
        return [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]

    train_fps = fps(train_smiles)
    return np.array(
        [max(DataStructs.BulkTanimotoSimilarity(f, train_fps)) for f in fps(test_smiles)]
    )


def molecule_table(long_table: pd.DataFrame) -> pd.DataFrame:
    """One row per test molecule: mean |error| over models, plus its properties."""
    err = long_table["predicted_pampa"] - long_table["actual_pampa"]
    long_table = long_table.assign(abs_error=err.abs(), signed_error=err)
    keep = ["mol_idx", "smiles", "actual_pampa", *CHEMISTRY, "mol_weight"]
    props = long_table.drop_duplicates("mol_idx").set_index("mol_idx")[keep[1:]]
    agg = long_table.groupby("mol_idx").agg(
        mean_pred=("predicted_pampa", "mean"),
        mean_abs_error=("abs_error", "mean"),
        mean_signed_error=("signed_error", "mean"),
    )
    return props.join(agg).reset_index()


def worst_cases(mol: pd.DataFrame, floor: float) -> pd.DataFrame:
    worst = mol.nlargest(N_WORST, "mean_abs_error").copy()
    worst["at_floor"] = worst["actual_pampa"] <= floor
    return worst


def enrichment_report(mol: pd.DataFrame, worst: pd.DataFrame, floor: float) -> None:
    n_floor_all = int((mol["actual_pampa"] <= floor).sum())
    print(f"\nWorst {len(worst)} peptides (of {len(mol)}) by mean |error| over models:")
    print(
        f"  at the floor value ({floor:g}): {int(worst['at_floor'].sum())} of {len(worst)} "
        f"(vs {n_floor_all} of {len(mol)} in the whole test set)"
    )
    print(
        f"  median nearest-training similarity: worst {worst['nn_similarity'].median():.2f} "
        f"vs all {mol['nn_similarity'].median():.2f}"
    )
    print(
        f"  mean N-methyl count: worst {worst['n_methyl_amides'].mean():.2f} "
        f"vs all {mol['n_methyl_amides'].mean():.2f}"
    )
    both = (
        pd.DataFrame(
            {
                "worst": worst["source"].value_counts(),
                "all_test": mol["source"].value_counts(),
            }
        )
        .fillna(0)
        .astype(int)
    )
    both["worst_share"] = (both["worst"] / len(worst)).round(2)
    both["test_share"] = (both["all_test"] / len(mol)).round(2)
    print("  source study, worst vs whole test set (a large gap = over-represented):")
    print(both.sort_values("all_test", ascending=False).head(8).to_string())


def similarity_summary(long_table: pd.DataFrame, mol: pd.DataFrame) -> pd.DataFrame:
    group_of = pd.Series(
        pd.qcut(mol["nn_similarity"], 4, duplicates="drop").astype(str).to_numpy(),
        index=mol["mol_idx"],
    )
    sim_of = mol.set_index("mol_idx")["nn_similarity"]
    t = long_table.assign(
        abs_error=(long_table["predicted_pampa"] - long_table["actual_pampa"]).abs(),
        nn_similarity=long_table["mol_idx"].map(sim_of),
        similarity_group=long_table["mol_idx"].map(group_of),
    )
    rows = []
    for model, part in t.groupby("model"):
        rho, p = stats.spearmanr(part["nn_similarity"], part["abs_error"])
        for group, g in part.groupby("similarity_group"):
            rows.append(
                {
                    "model": model,
                    "similarity_group": group,
                    "n": len(g),
                    "mae": g["abs_error"].mean(),
                    "spearman_rho_all": rho,
                    "spearman_p_all": p,
                }
            )
    return pd.DataFrame(rows)


def design_matrix(mol: pd.DataFrame, spec: str) -> tuple[np.ndarray, list[str]]:
    """Standardised predictors for specification A, B or C (plus an intercept column)."""
    cols = list(CHEMISTRY)
    data = {c: mol[c].astype(float) for c in cols}
    if spec in ("B", "C"):
        data["nn_similarity"] = mol["nn_similarity"].astype(float)
        data["label_extremeness"] = mol["label_extremeness"].astype(float)
    frame = pd.DataFrame(data)
    frame = (frame - frame.mean()) / frame.std(ddof=0).replace(0, 1)
    if spec == "C":
        counts = mol["source"].value_counts()
        pooled = mol["source"].where(mol["source"].map(counts) >= MIN_SOURCE, "other")
        dummies = pd.get_dummies(pooled, prefix="source", drop_first=True).astype(float)
        frame = pd.concat([frame, dummies], axis=1)
    X = np.column_stack([np.ones(len(frame)), frame.to_numpy()])
    return X, ["intercept", *frame.columns]


def ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


def cluster_bootstrap(X, y, groups, n_boot=1000, seed=0) -> np.ndarray:
    """Coefficients refit on resamples of whole scaffold groups (peptides are not independent)."""
    rng = np.random.default_rng(seed)
    labels = pd.unique(groups)
    index_by_group = {g: np.flatnonzero(groups == g) for g in labels}
    out = np.empty((n_boot, X.shape[1]))
    for b in range(n_boot):
        picked = rng.choice(len(labels), size=len(labels), replace=True)
        rows = np.concatenate([index_by_group[labels[i]] for i in picked])
        out[b] = ols(X[rows], y[rows])
    return out


def vif(X: np.ndarray, names: list[str]) -> dict[str, float]:
    """Variance inflation factor per predictor (above ~5 means heavy overlap with the others)."""
    result = {}
    for j, name in enumerate(names):
        if name == "intercept":
            continue
        others = np.delete(X, j, axis=1)
        resid = X[:, j] - others @ ols(others, X[:, j])
        r2 = 1 - resid.var() / X[:, j].var()
        result[name] = 1.0 / max(1 - r2, 1e-9)
    return result


def regression_table(mol: pd.DataFrame, scaffolds: np.ndarray, n_boot=1000) -> pd.DataFrame:
    y = mol["mean_abs_error"].to_numpy()
    rows = []
    for spec in ("A", "B", "C"):
        X, names = design_matrix(mol, spec)
        beta = ols(X, y)
        r2 = 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        boots = cluster_bootstrap(X, y, scaffolds, n_boot)
        lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
        vifs = vif(X, names)
        for j, name in enumerate(names):
            if name == "intercept":
                continue
            rows.append(
                {
                    "spec": spec,
                    "term": name,
                    "coef_per_SD": beta[j],
                    "ci_low": lo[j],
                    "ci_high": hi[j],
                    "ci_excludes_0": bool(lo[j] > 0 or hi[j] < 0),
                    "vif": vifs[name],
                    "r2": r2,
                }
            )
    return pd.DataFrame(rows)


def run(models: list[str] | None = None, n_boot: int = 1000) -> None:
    long_table, models = load_test_table(models)
    long_table = add_features(long_table)

    df, train, _ = saved_split()
    mol = molecule_table(long_table)

    mol["scaffold"] = df["scaffold"].to_numpy()[mol["mol_idx"].to_numpy()]
    logger.info("Computing similarity to %d training peptides...", len(train))
    mol["nn_similarity"] = max_tanimoto(
        mol["smiles"].tolist(), df["smiles"].to_numpy()[train].tolist()
    )
    mol = mol.merge(source_lookup(), on="smiles", how="left")
    mol["source"] = mol["source"].fillna("unknown")
    train_mean = float(df["y"].to_numpy()[train].mean())
    mol["label_extremeness"] = (mol["actual_pampa"] - train_mean).abs()
    floor = float(df["y"].min())

    worst = worst_cases(mol, floor)
    sim_table = similarity_summary(long_table, mol)
    reg = regression_table(mol, mol["scaffold"].to_numpy(), n_boot)

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cols = [
        "mol_idx",
        "smiles",
        "source",
        "actual_pampa",
        "mean_pred",
        "mean_abs_error",
        "mean_signed_error",
        "at_floor",
        "nn_similarity",
        "scaffold",
        *CHEMISTRY,
    ]
    worst[cols].to_csv(config.REPORTS_DIR / "worst_errors.csv", index=False)
    sim_table.to_csv(config.REPORTS_DIR / "error_vs_similarity.csv", index=False)
    reg.to_csv(config.REPORTS_DIR / "error_drivers_regression.csv", index=False)

    enrichment_report(mol, worst, floor)
    print("\nMAE by similarity-to-training quartile (low to high):")
    print(sim_table.pivot(index="model", columns="similarity_group", values="mae").round(3))
    print("\nJoint model of mean |error| (coefficients are per 1 SD of each property):")
    show = reg[reg["term"].isin([*CHEMISTRY, "nn_similarity", "label_extremeness"])]
    print(show.round(3).to_string(index=False))
    print(
        "\nSaved reports/worst_errors.csv, error_vs_similarity.csv, error_drivers_regression.csv"
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument(
        "--n-boot", type=int, default=1000, help="scaffold-cluster bootstrap resamples"
    )
    args = ap.parse_args()
    run(args.models, args.n_boot)


if __name__ == "__main__":
    main()
