"""Generate MODEL_CARD.md for the SVM, D-MPNN and D-MPNN + descriptors models.

Every number is read from files your own runs produced (nothing is typed in by hand):
  models/metadata.json, reports/cv_results.csv          (training + multi-seed regression metrics)
  reports/classification_metrics.csv, conformal_coverage.csv, models/calibration_meta.json   (classify.py)
  the dataset itself (counts, ranges)                   (load_dataset / split_indices)
Anything that cannot be read is written as "n/a" rather than guessed. Items marked TODO need a human.

Run (after `python -m cycloperm.modeling.classify`):  python -m cycloperm.modeling.model_card
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import date

import pandas as pd

from cycloperm import config
from cycloperm.modeling.confidence import DEFAULT_CUTOFF

logger = logging.getLogger("cycloperm.model_card")
CARD_MODELS = ("svm", "dmpnn", "dmpnn_desc")
TITLES = {
    "svm": "Support-vector regression (RBF kernel) on fingerprints + descriptors",
    "dmpnn": "Directed message-passing neural network (D-MPNN), graph only",
    "dmpnn_desc": "D-MPNN + normalised RDKit descriptors (graph + physicochemical hybrid)",
}
NOTICE = ("**Course prototype for research and educational purposes only. Not a medical device. "
          "Not for clinical use.**")


def _csv(path):
    return pd.read_csv(path) if path.exists() else None


def _json(path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _f(x, nd=3) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.{nd}f}"


def _with_ci(row, key) -> str:
    lo, hi = row.get(f"{key}_ci_lo"), row.get(f"{key}_ci_hi")
    return f"{_f(row[key])} [{_f(lo)}, {_f(hi)}]"


def dataset_facts(seed: int, split: str, cutoff: float) -> dict:
    """Counts and ranges from the real dataset (needs RDKit; returns {} if unavailable)."""
    try:
        from rdkit import Chem

        from cycloperm.dataset import load_dataset, split_indices

        df = load_dataset()
        tr, va, te = split_indices(df, method=split, seed=seed)
        y = df["y"]
        heavy = pd.Series([Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in df["smiles"]])
        return {
            "n": len(df), "n_train": len(tr), "n_val": len(va), "n_test": len(te),
            "y_min": y.min(), "y_max": y.max(), "y_mean": y.mean(), "y_std": y.std(),
            "prevalence": float((y >= cutoff).mean()),
            "frac_at_min": float((y == y.min()).mean()),
            "heavy_min": int(heavy.min()), "heavy_med": float(heavy.median()), "heavy_max": int(heavy.max()),
            "cleaning": df.attrs.get("cleaning"),
        }
    except Exception as e:  # noqa: BLE001 - a card with n/a is better than no card
        logger.warning("Could not read dataset facts (%s); writing n/a.", e)
        return {}


def gnn_settings(name: str) -> dict:
    try:
        import joblib

        m = joblib.load(config.MODELS_DIR / f"{name}_model.pkl")
        keys = ["arch", "hidden", "depth", "dropout", "lr", "weight_decay", "batch_size", "epochs", "patience", "val_frac"]
        out = {k: getattr(m, k) for k in keys if hasattr(m, k)}
        for k in ("best_epoch_", "best_stop_rmse_"):
            if hasattr(m, k):
                out[k.rstrip("_")] = getattr(m, k)
        return out
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not load %s weights to read settings (%s).", name, e)
        return {}


def regression_line(cv, name) -> str:
    if cv is None:
        return "n/a (reports/cv_results.csv not found)"
    g = cv[(cv["model"] == name) & (cv["split"] == "test")]
    if g.empty:
        return "n/a (model not in cv_results.csv)"
    parts = [f"{lab} {_f(g[k].mean())} ± {_f(g[k].std())}" for k, lab in
             (("rmse", "RMSE"), ("mae", "MAE"), ("r2", "R²"), ("spearman", "Spearman ρ"))]
    return f"{', '.join(parts)} (mean ± SD over {g['seed'].nunique()} seeds; each seed is a different scaffold split)"


def model_section(name, ctx) -> str:
    meta, clf, cov = ctx["meta"], ctx["clf"], ctx["cov"]
    if name == "svm":
        raw = meta.get("best_params_first_seed", {}).get("svm", {}) or {}
        hp = ", ".join(f"{k.split('__')[-1]}={_f(v, 4) if isinstance(v, float) else v}" for k, v in raw.items()) or "n/a"
        body = (
            "- **Inputs:** Morgan *count* fingerprints (radius 2, 2048 bits, rare bits removed) + all RDKit 2D descriptors.\n"
            "- **Model:** scikit-learn epsilon-SVR, RBF kernel; standardised target.\n"
            "- **Preprocessing (fit on training data only):** median imputation, signed-log compression, "
            "constant removal, standardisation, clipping to ±5 SD.\n"
            f"- **Hyperparameters (random search with scaffold-grouped cross-validation inside the training set):** {hp}.\n"
            "- **Weights:** `models/svm_model.pkl` (whole pipeline: preprocessing + model).")
    else:
        s = ctx["gnn"].get(name, {})
        hp = ", ".join(f"{k}={v}" for k, v in s.items() if k not in ("best_epoch", "best_stop_rmse")) or "n/a"
        extra = (" The normalised RDKit descriptors (scaling fit on the model's own training rows) are concatenated "
                 "to the pooled graph vector before the final MLP." if name == "dmpnn_desc" else "")
        body = (
            "- **Inputs:** molecular graph (atom features: element, degree, charge, H count, hybridisation, chirality "
            "tag, CIP R/S, aromatic, ring, macrocycle flag; bond features: type, conjugation, ring, stereo)."
            f"{' Plus RDKit descriptors.' if name == 'dmpnn_desc' else ''}\n"
            "- **Model:** D-MPNN (Yang et al., *J. Chem. Inf. Model.* 2019, 59, 3370) with directed-bond messages; readout = "
            f"mean + scaled-sum pooling over atoms, then an MLP.{extra}\n"
            f"- **Training settings (fixed, not searched):** {hp}. Adam, ReduceLROnPlateau; early stopping on a "
            "scaffold-grouped 10 % slice held out *from the training split* (so validation and test were never used for fitting).\n"
            f"- **Early-stopping result:** best epoch {s.get('best_epoch', 'n/a')}, "
            f"held-out-slice RMSE {_f(s.get('best_stop_rmse'))}.\n"
            f"- **Weights:** `models/{name}_model.pkl` (PyTorch module + target scaling, pickled with joblib).")

    out = [f"### `{name}`: {TITLES[name]}", "", body, "",
           f"**Regression, test split (multi-seed):** {regression_line(ctx['cv'], name)}", ""]

    row = None if clf is None else clf[clf["model"] == name]
    if row is not None and len(row):
        r = row.iloc[0]
        out += [
            f"**Binary call at cutoff {ctx['cutoff']:g}, test split of seed {ctx['seed']} "
            f"(n = {int(r['n'])}, {r['prevalence']:.1%} permeable; 95 % bootstrap CIs):**", "",
            "| Metric | Value |", "|---|---|",
            f"| Sensitivity (recall of permeable) | {_with_ci(r, 'sensitivity')} |",
            f"| Specificity | {_with_ci(r, 'specificity')} |",
            f"| Precision (PPV) | {_with_ci(r, 'precision')} |",
            f"| Accuracy | {_with_ci(r, 'accuracy')} |",
            f"| Matthews corr. coef. | {_with_ci(r, 'mcc')} |",
            f"| AUROC | {_with_ci(r, 'auroc')} |",
            f"| AUPRC (baseline = prevalence {r['prevalence']:.2f}) | {_with_ci(r, 'auprc')} |",
            f"| Confusion matrix (TN / FP / FN / TP) | {int(r['tn'])} / {int(r['fp'])} / {int(r['fn'])} / {int(r['tp'])} |",
            f"| Brier score (calibrated P(permeable)); prevalence-only reference | {_f(r['brier'])}; {_f(r['brier_prevalence_only'])} |",
            f"| Expected calibration error | {_f(r['ece'])} |", ""]
    else:
        out += ["**Binary call:** n/a (run `python -m cycloperm.modeling.classify` first).", ""]

    c = None if cov is None else cov[(cov["model"] == name) & (cov["alpha"] == 0.1)]
    if c is not None and len(c):
        c = c.iloc[0]
        out += [f"**Confidence check (90 % conformal interval, test split):** empirical coverage {_f(c['interval_coverage'])} "
                f"(target 0.90; ±0.03 is ordinary sampling noise at this test size), half-width ±{_f(c['half_width_log_pampa'], 2)} log units; "
                f"{c['frac_confident']:.0%} of molecules received a confident call, with accuracy {_f(c['accuracy_when_confident'])} "
                f"on those versus {_f(c['accuracy_when_uncertain'])} on the rest.", ""]
    return "\n".join(out)


def build_card() -> str:
    meta = _json(config.MODELS_DIR / "metadata.json")
    cmeta = _json(config.MODELS_DIR / "calibration_meta.json")
    seed = int(cmeta.get("seed", (meta.get("seeds") or [config.RANDOM_SEED])[0]))
    split = cmeta.get("split", meta.get("split", "scaffold"))
    cutoff = float(cmeta.get("cutoff", DEFAULT_CUTOFF))
    ds = dataset_facts(seed, split, cutoff)
    ctx = {
        "meta": meta, "seed": seed, "cutoff": cutoff,
        "cv": _csv(config.REPORTS_DIR / "cv_results.csv"),
        "clf": _csv(config.REPORTS_DIR / "classification_metrics.csv"),
        "cov": _csv(config.REPORTS_DIR / "conformal_coverage.csv"),
        "gnn": {n: gnn_settings(n) for n in CARD_MODELS if n != "svm"},
    }
    n = lambda k, nd=0: _f(ds.get(k), nd) if k in ds else "n/a"  # noqa: E731
    vers = meta.get("versions", {})

    parts = [
        "# Model Card: CycloPerm cyclic-peptide permeability models", "",
        f"> {NOTICE}", "",
        f"*Generated {date.today().isoformat()} by `cycloperm/modeling/model_card.py` from the repository's own result files. "
        f"Best model selected on validation RMSE during training: `{meta.get('best_model', 'n/a')}`.*", "",
        "This card covers three models trained on the same data and split: `svm`, `dmpnn` and `dmpnn_desc`.", "",
        "## 1. Intended use", "",
        "- **Task:** predict log10 PAMPA permeability of a cyclic peptide from its structure (SMILES), and report whether it is "
        f"likely *permeable* (log PAMPA ≥ {cutoff:g}) or *not permeable* (< {cutoff:g}), with an uncertainty estimate.",
        "- **Intended users / uses:** students and researchers exploring in-silico prioritisation of cyclic peptides; "
        "teaching about ML evaluation and uncertainty. Predictions are hypotheses to be tested, not measurements.",
        "- **Out of scope:** any clinical or patient-facing decision; dosing, safety, toxicity or bioavailability claims; "
        "regulatory use; replacing an experimental PAMPA assay; predicting cell-based (Caco-2) permeability or in-vivo absorption.", "",
        "## 2. Populations (molecule classes) on which it should NOT be used", "",
        "- Anything that is not a cyclic peptide: linear peptides, proteins/antibodies, ordinary small molecules, "
        "PROTACs, metal complexes, polymers.",
        f"- Peptides outside the training size range ({n('heavy_min')} to {n('heavy_max')} heavy atoms; median {n('heavy_med')}).",
        "- Molecules with elements outside the featuriser's list (C, N, O, S, F, Cl, Br, I, P, B, Si, Se); these map to an 'other' category.",
        "- Chemistry far from the training set. The app shows a nearest-neighbour similarity warning when the reference set is present.",
        "- **No human or patient data were used, and the models make no statements about people.**", "",
        "## 3. Data", "",
        "- **Source:** CycPeptMPDB (database of cyclic-peptide membrane permeability), file `data/raw/REAL_CycPeptMPDB.csv`, "
        "target column `PAMPA`. **TODO:** add the exact citation and licence the database's custodians request.",
        "- **Cleaning (automatic, logged):** rows with a missing/non-numeric target or invalid SMILES dropped; SMILES canonicalised; "
        "replicate measurements of one molecule averaged. "
        f"{'Counts: ' + json.dumps(ds['cleaning']) if ds.get('cleaning') else ''}",
        f"- **Resulting dataset:** {n('n')} unique molecules; log PAMPA range {n('y_min', 2)} to {n('y_max', 2)} "
        f"(mean {n('y_mean', 2)}, SD {n('y_std', 2)}); {_f(ds.get('prevalence', float('nan')) * 100, 1) if ds else 'n/a'} % are ≥ {cutoff:g}.",
        f"- **Training data:** randomised scaffold split (80/10/10), seed {seed}: **{n('n_train')}** training molecules "
        "(the GNNs additionally hold out 10 % of these for early stopping).",
        f"- **Validation data:** {n('n_val')} molecules. Used to select between models and to fit the confidence tools. "
        "No weights were changed using them.",
        f"- **Evaluation (test) data:** {n('n_test')} held-out molecules with scaffolds not seen in training. "
        "Used for reporting only.", "",
        "## 4. How the confidence estimates work", "",
        "Both are fitted on the validation split (no retraining) and evaluated on the test split:", "",
        "1. **Split-conformal prediction interval** (Vovk et al. 2005; Lei et al., *JASA* 2018): prediction ± q, with q the "
        "ceil((n+1)(1−α))/n quantile of absolute validation residuals. Under exchangeability it contains the true value with "
        "probability ≥ 1−α (a marginal guarantee). If the whole interval lies on one side of the cutoff the call is "
        "*confident*; if it straddles the cutoff the call is *uncertain*.",
        "2. **Platt scaling** (Platt 1999): logistic regression of the true binary label on the predicted value gives a "
        "calibrated P(permeable). Checked with Brier score, expected calibration error and a reliability diagram "
        "(`reports/figures/reliability_diagram.png`).",
        "3. **Applicability domain** (app only): nearest-neighbour Tanimoto similarity to the reference set, as a warning for "
        "extrapolation.", "",
        "Limits: the interval has constant width, the guarantee is on average rather than per molecule, and it assumes a new "
        "molecule resembles the held-out-scaffold molecules used to calibrate.", "",
        "## 5. Models", "",
        *[model_section(m, ctx) + "\n" for m in CARD_MODELS],
        "## 6. Known limitations", "",
        "- **PAMPA is an artificial-membrane assay.** It does not capture active transport, efflux, metabolism or cellular uptake.",
        "- **Heterogeneous labels:** the database pools measurements from many publications and labs; assay conditions differ "
        "and replicates were averaged, which adds noise that no model can remove.",
        f"- **Floor effect:** {_f(ds.get('frac_at_min', float('nan')) * 100, 1) if ds else 'n/a'} % of molecules sit exactly at the lowest "
        f"value ({n('y_min', 1)}), consistent with a reporting limit; true values there are probably lower or censored.",
        "- **Scaffold split is less strict than it sounds:** Murcko scaffolds of large macrocycles are nearly unique, so test "
        "molecules can still be chemically close to training molecules. Cluster-based splitting would be harder.",
        "- **Weights were fit on the training split of one seed (about 80 % of the data), not refit on all data.**",
        "- **Calibration set = validation split,** which was also used to choose between models; this makes the selected "
        "model's calibration slightly optimistic. Coverage on the untouched test split is reported separately.",
        f"- **Class balance:** about {_f(ds.get('prevalence', float('nan')) * 100, 0) if ds else 'n/a'} % of molecules are permeable at this cutoff; "
        "compare sensitivity and specificity, not accuracy alone. The cutoff is a convention, not a biological boundary; "
        "molecules near it are inherently hard to call.",
        "- **Stereochemistry and non-natural residues** are encoded only through the feature sets described above and were not "
        "validated separately.",
        "- Models and caches depend on library versions "
        f"(trained with Python {vers.get('python', 'n/a')}, scikit-learn {vers.get('sklearn', 'n/a')}, RDKit {vers.get('rdkit', 'n/a')}, "
        f"torch {vers.get('torch', 'n/a')}).", "",
        "## 7. Ethical considerations", "",
        "No patient data or personal health information were used. The data are published laboratory measurements. "
        "The main risk is over-trust in a numeric output, which is why the tool shows uncertainty, flags extrapolation and "
        "carries the prototype notice above. Do not use it to justify safety, efficacy or clinical decisions.", "",
        "## 8. Reproduce", "",
        "```bash",
        "make train          # tunes + evaluates all models, saves weights",
        "make classify       # binary classification, confusion matrices, confidence calibration (uses saved weights)",
        "make model-card     # regenerates this file",
        "```", "",
        "**TODO (human):** authors/contact, dataset citation + licence, and the URL of the deployed app.",
    ]
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(config.PROJECT_ROOT / "MODEL_CARD.md"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    text = build_card()
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    logger.info("Wrote %s (%d lines). Search it for 'TODO' and 'n/a' before submitting.", args.out, text.count("\n") + 1)


if __name__ == "__main__":
    main()
