"""Break down test-set errors by peptide chemistry: where do the models go wrong?

Reads reports/test_predictions.csv (written by 'make classify'; seed-42 test split, one row per
test molecule, one '<model>_pred' column per model), looks up each molecule's SMILES, and reports
MAE, number of peptides, mean signed error ("bias" = predicted - actual; positive means the
model over-predicts permeability), the misclassification rate at the permeability cutoff (log PAMPA
-6; a peptide is called permeable if the model's prediction is at or above it) and the share of
peptides the 90% conformal interval leaves "uncertain", within groups of peptides defined by:

  * n_methyl_amides - number of N-methylated amides (0, 1, 2, 3+)
  * largest_ring    - size of the largest ring (quartiles)
  * heavy_atoms, mol_weight, tpsa, h_bond_donors - quartiles
    (quartile ranges are written low-high and mean "greater than low, up to high")
  * monomer_length  - residues per peptide (from the raw dataset, matched by canonical SMILES)

This is an exploratory analysis of test errors. It describes where the models fail; it is not
used to choose between models or settings. Groups with fewer than MIN_GROUP peptides are flagged because their MAE is noisy.

Outputs:
  reports/error_by_chemistry.csv            one row per (feature, group, model)
  reports/error_by_chemistry_tests.csv      trend tests: does |error| change with each property?
  reports/figures/error_by_chemistry.png    bar charts of MAE by group (and a .pdf copy)
  reports/figures/misclassification_by_chemistry.png   the same layout for misclassification rate

Run from the repository root:
    python -m cycloperm.modeling.error_by_chemistry
    python -m cycloperm.modeling.error_by_chemistry --models svm dmpnn dmpnn_desc ensemble
"""

from __future__ import annotations

import argparse
import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from cycloperm import config
from cycloperm.dataset import load_dataset

logger = logging.getLogger(__name__)

MIN_GROUP = 30  # groups with fewer peptides (per model) are flagged as unreliable
N_METHYL_SMARTS = "[CH3][NX3;H0]([#6])[CX3]=O"  # methyl on an amide nitrogen
DEFAULT_CUTOFF = -6.0
DEFAULT_EXCLUDE = {"dummy_mean"}  # a constant predictor says nothing about chemistry

# feature name -> how its values are grouped
FEATURES = {
    "n_methyl_amides": "count",
    "largest_ring": "quartile",
    "heavy_atoms": "quartile",
    "mol_weight": "quartile",
    "tpsa": "quartile",
    "h_bond_donors": "quartile",
    "monomer_length": "category",
}


def molecule_features(smiles: str) -> dict:
    """RDKit features for one molecule (empty dict if the SMILES cannot be parsed)."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    pattern = Chem.MolFromSmarts(N_METHYL_SMARTS)
    ring_sizes = [len(ring) for ring in mol.GetRingInfo().AtomRings()]
    return {
        "n_methyl_amides": len({match[1] for match in mol.GetSubstructMatches(pattern)}),
        "largest_ring": max(ring_sizes, default=0),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "mol_weight": Descriptors.MolWt(mol),
        "tpsa": rdMolDescriptors.CalcTPSA(mol),
        "h_bond_donors": Lipinski.NumHDonors(mol),
    }


def permeability_cutoff() -> float:
    """The cutoff `make classify` used (saved in calibration_meta.json), else -6."""
    path = config.MODELS_DIR / "calibration_meta.json"
    if path.exists():
        return float(json.loads(path.read_text()).get("cutoff", DEFAULT_CUTOFF))
    return DEFAULT_CUTOFF


def load_test_table(models: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Long table (one row per molecule per model) with smiles, actual_pampa, predicted_pampa."""
    path = config.REPORTS_DIR / "test_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `make classify` first.")
    wide = pd.read_csv(path)

    available = [c[: -len("_pred")] for c in wide.columns if c.endswith("_pred")]
    if models is None:
        models = [m for m in available if m not in DEFAULT_EXCLUDE]
    unknown = [m for m in models if m not in available]
    if unknown:
        raise ValueError(f"Unknown model(s) {unknown}. In {path.name}: {available}")

    # mol_idx is a positional index into load_dataset(); check it points at the right molecules.
    dataset = load_dataset()
    if wide["mol_idx"].max() >= len(dataset):
        raise ValueError("mol_idx is out of range: the dataset changed since `make classify` ran.")
    chosen = dataset.iloc[wide["mol_idx"].to_numpy()]
    if not np.allclose(chosen["y"].to_numpy(), wide["y_true"].to_numpy(), atol=1e-6):
        raise ValueError(
            "y_true in test_predictions.csv does not match the dataset rows at mol_idx. "
            "The raw CSV or cleaning code changed since `make classify` ran; re-run it."
        )

    cutoff = permeability_cutoff()
    label = wide["label_permeable"].to_numpy().astype(bool)
    if not np.array_equal(label, wide["y_true"].to_numpy() >= cutoff):
        raise ValueError(f"label_permeable does not match y_true >= {cutoff:g}; re-run classify.")

    frames = []
    for m in models:
        pred = wide[f"{m}_pred"].to_numpy()
        frame = pd.DataFrame(
            {
                "mol_idx": wide["mol_idx"].to_numpy(),
                "smiles": chosen["smiles"].to_numpy(),
                "actual_pampa": wide["y_true"].to_numpy(),
                "predicted_pampa": pred,
                "misclassified": (pred >= cutoff) != label,
                "model": m,
            }
        )
        if f"{m}_call90" in wide.columns:
            frame["uncertain"] = (wide[f"{m}_call90"] == "uncertain").to_numpy()
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), models


def add_features(table: pd.DataFrame, feature_fn=molecule_features) -> pd.DataFrame:
    unique = table["smiles"].drop_duplicates()
    features = pd.DataFrame([feature_fn(s) for s in unique], index=unique.to_numpy())
    features.index.name = "smiles"
    return table.merge(features.reset_index(), on="smiles", how="left")


def add_monomer_length(table: pd.DataFrame) -> pd.DataFrame:
    """Look up Monomer_Length in the raw dataset using canonical SMILES (as dataset.py does)."""
    from rdkit import Chem

    try:
        raw = pd.read_csv(
            config.RAW_DATA_PATH, usecols=[config.SMILES_COL, "Monomer_Length"], low_memory=False
        )
    except ValueError:
        logger.warning("Skipping monomer_length: raw CSV has no 'Monomer_Length' column.")
        return table

    def canonical(smiles):
        mol = Chem.MolFromSmiles(str(smiles))
        return None if mol is None else Chem.MolToSmiles(mol)

    raw["smiles"] = raw[config.SMILES_COL].map(canonical)
    lookup = raw.dropna(subset=["smiles"]).drop_duplicates("smiles")[["smiles", "Monomer_Length"]]
    lookup = lookup.rename(columns={"Monomer_Length": "monomer_length"})
    return table.merge(lookup, on="smiles", how="left")


def make_groups(values: pd.Series, kind: str, min_rows: int) -> pd.Categorical:
    """Turn a feature column into ordered group labels."""
    if kind == "count":
        return pd.cut(values, bins=[-0.5, 0.5, 1.5, 2.5, np.inf], labels=["0", "1", "2", "3+"])
    if kind == "category":
        counts = values.value_counts()
        rare = values.map(counts) < min_rows
        labels = values.astype("Int64").astype(str).where(~rare, "other")
        known = [lab for lab in labels.dropna().unique() if lab not in ("other", "<NA>")]
        order = sorted(known, key=int)
        if (labels == "other").any():
            order.append("other")
        return pd.Categorical(labels.where(values.notna()), categories=order, ordered=True)
    binned = pd.qcut(values, q=4, duplicates="drop")
    intervals = list(binned.cat.categories)
    low = float(values.min())
    # Ranges are (low, high]; the first range starts at the smallest observed value.
    names = [
        f"{(low if i == 0 else iv.left):.0f}-{iv.right:.0f}" for i, iv in enumerate(intervals)
    ]
    if len(set(names)) < len(names):  # rounding made two labels identical
        names = [f"{iv.left:.3g}-{iv.right:.3g}" for iv in intervals]
    if len(set(names)) < len(names):
        names = [str(iv) for iv in intervals]
    return binned.cat.rename_categories(names)


def summarise_feature(table: pd.DataFrame, feature: str, kind: str) -> pd.DataFrame:
    n_models = table["model"].nunique()
    groups = make_groups(table[feature], kind, MIN_GROUP * n_models)
    signed = table["predicted_pampa"] - table["actual_pampa"]
    agg = {
        "n": ("abs_error", "size"),
        "mae": ("abs_error", "mean"),
        "bias": ("signed_error", "mean"),
        "misclass_rate": ("misclassified", "mean"),
    }
    if "uncertain" in table.columns:
        agg["uncertain_rate"] = ("uncertain", "mean")
    out = (
        table.assign(abs_error=signed.abs(), signed_error=signed, group=groups)
        .dropna(subset=["group"])
        .groupby(["model", "group"], observed=True)
        .agg(**agg)
        .reset_index()
    )
    out["group"] = out["group"].astype(str)
    out.insert(0, "feature", feature)
    out["small_group"] = out["n"] < MIN_GROUP
    return out


def bar_figure(
    summary: pd.DataFrame,
    stem,
    metric: str = "mae",
    ylabel: str = "MAE",
    title: str = "Test MAE by peptide chemistry (seed-42 test split)",
) -> None:
    features = list(dict.fromkeys(summary["feature"]))
    models = list(dict.fromkeys(summary["model"]))
    cols = min(3, len(features))
    rows = int(np.ceil(len(features) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.6 * rows), squeeze=False)
    width = 0.8 / len(models)
    for ax, feature in zip(axes.flat, features):
        part = summary[summary["feature"] == feature]
        groups = list(dict.fromkeys(part["group"]))
        x = np.arange(len(groups))
        for i, model in enumerate(models):
            rows_m = part[part["model"] == model].set_index("group").reindex(groups)
            ax.bar(x + i * width - 0.4 + width / 2, rows_m[metric], width, label=model)
        first = part[part["model"] == models[0]].set_index("group").reindex(groups)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{g}\n(n={int(n)})" for g, n in zip(groups, first["n"].fillna(0))], fontsize=7
        )
        ax.set_title(feature, fontsize=10)
        ax.set_ylabel(ylabel)
    for ax in list(axes.flat)[len(features) :]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(models),
        fontsize=9,
        bbox_to_anchor=(0.5, 0.955),
        frameon=False,
    )
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def holm(p: pd.Series) -> pd.Series:
    """Holm-Bonferroni adjusted p-values (controls the chance of any false positive)."""
    order = p.sort_values().index
    m = len(p)
    adj = np.minimum(1.0, (m - np.arange(m)) * p.loc[order].to_numpy())
    adj = np.maximum.accumulate(adj)
    return pd.Series(adj, index=order).reindex(p.index)


def trend_tests(table: pd.DataFrame) -> pd.DataFrame:
    """Does absolute error change with each property? One row per (feature, model).

    spearman_*: rank correlation between the property and |error| (is error trending up or down?)
    kruskal_p:  do the groups used in the figure differ in |error| at all?
    *_holm:     p-values adjusted for the number of tests run (use these, not the raw ones).
    """
    rows = []
    for feature, kind in FEATURES.items():
        if feature not in table.columns or not table[feature].notna().any():
            continue
        for model, part in table.groupby("model"):
            part = part.dropna(subset=[feature])
            abs_err = (part["predicted_pampa"] - part["actual_pampa"]).abs()
            rho, p_rho = stats.spearmanr(part[feature], abs_err)
            groups = make_groups(part[feature], kind, MIN_GROUP)
            samples = [abs_err[groups == g] for g in pd.unique(groups.dropna())]
            samples = [x for x in samples if len(x) > 1]
            p_kw = stats.kruskal(*samples).pvalue if len(samples) > 1 else np.nan
            rows.append(
                {
                    "feature": feature,
                    "model": model,
                    "n": len(part),
                    "spearman_rho": rho,
                    "spearman_p": p_rho,
                    "kruskal_p": p_kw,
                }
            )
    out = pd.DataFrame(rows)
    out["spearman_p_holm"] = holm(out["spearman_p"])
    out["kruskal_p_holm"] = holm(out["kruskal_p"].fillna(1.0))
    return out


def run(models: list[str] | None = None) -> pd.DataFrame:
    table, models = load_test_table(models)
    logger.info("Analysing %d test molecules for models: %s", table["mol_idx"].nunique(), models)

    table = add_features(table)
    table = add_monomer_length(table)
    failed = int(table["largest_ring"].isna().sum())
    if failed:
        logger.warning("%d prediction rows have SMILES RDKit could not parse; skipped.", failed)

    summaries = [
        summarise_feature(table, feature, kind)
        for feature, kind in FEATURES.items()
        if feature in table.columns and table[feature].notna().any()
    ]
    summary = pd.concat(summaries, ignore_index=True)

    fig_dir = config.REPORTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.REPORTS_DIR / "error_by_chemistry.csv", index=False)
    bar_figure(summary, fig_dir / "error_by_chemistry")
    bar_figure(
        summary,
        fig_dir / "misclassification_by_chemistry",
        metric="misclass_rate",
        ylabel="Misclassification rate",
        title=f"Share misclassified at the log-PAMPA {permeability_cutoff():g} cutoff "
        "(seed-42 test split)",
    )

    tests = trend_tests(table)
    tests.to_csv(config.REPORTS_DIR / "error_by_chemistry_tests.csv", index=False)

    print(summary.round(3).to_string(index=False))
    print("\nTrend tests (use the *_holm columns):")
    print(tests.round(4).to_string(index=False))
    print(f"\nGroups with fewer than {MIN_GROUP} peptides are flagged small_group=True.")
    print(
        "Saved error_by_chemistry.csv, error_by_chemistry_tests.csv and both figures in reports/."
    )
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="models to include (default: all in test_predictions.csv except dummy_mean)",
    )
    args = ap.parse_args()
    run(args.models)


if __name__ == "__main__":
    main()
