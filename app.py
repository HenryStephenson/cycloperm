"""Streamlit UI for the cyclic-peptide PAMPA permeability models."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Draw, rdFingerprintGenerator, rdMolDescriptors

from cycloperm import config
from cycloperm.dataset import load_dataset
from cycloperm.modeling.confidence import (
    DEFAULT_CUTOFF,
    calibrated_models,
    calibrator_for,
    load_calibration_data,
    read_calibration_meta,
)
from cycloperm.modeling.predict import predict_permeability

st.set_page_config(page_title="Cyclic Peptide Permeability Predictor", page_icon="🧬", layout="wide")
RDLogger.DisableLog("rdApp.*")  # invalid user SMILES should not flood the server log

# --------------------------------------------------------------------------- #
# Required notice: shown on every run, before anything that can stop the script,
# as a banner at the top AND a bar fixed to the bottom of the window.
# --------------------------------------------------------------------------- #
NOTICE_SHORT = ("⚠️ Course prototype for research and educational purposes only. "
                "Not a medical device. Not for clinical use.")
NOTICE_LONG = (
    "**Course prototype for research and educational purposes only (EXSU 500, McGill University).** "
    "This tool is **not a medical device** and is **not for clinical use**. Its outputs are statistical "
    "estimates of an artificial-membrane (PAMPA) assay for cyclic peptides; they must not inform any "
    "diagnostic, treatment, dosing or safety decision."
)
st.markdown(
    """
    <style>
      .block-container { padding-bottom: 4.5rem; }
      .proto-footer { position: fixed; left: 0; right: 0; bottom: 0; z-index: 1000; padding: .55rem 1rem;
                      text-align: center; font-size: .85rem; font-weight: 600; background: #fff3cd;
                      color: #664d03; border-top: 1px solid #ffda6a; }
    </style>
    """
    + f'<div class="proto-footer">{NOTICE_SHORT}</div>',
    unsafe_allow_html=True,
)
st.warning(NOTICE_LONG)

MAX_BATCH = 200  # public free hosting is small; keep batches modest
MAX_SMILES_LEN = 1500
MAX_HEAVY_ATOMS = 250
LEVELS = {"80 %": 0.2, "90 %": 0.1, "95 %": 0.05}
EXAMPLES = {
    "Cyclo(Ala)6 (toy example)": "CC1NC(=O)C(C)NC(=O)C(C)NC(=O)C(C)NC(=O)C(C)NC(=O)C(C)NC1=O",
    "Sample N-methylated cyclic peptide": "CC1C(=O)N(C)CC(=O)NC(=O)C(CC2=CC=CC=C2)NC(=O)C(CC(C)C)NC1=O",
}
MODEL_LABELS = {
    "random_forest": "Random Forest",
    "svm": "Support Vector Machine",
    "ridge_regression": "Ridge Regression",
    "hist_gradient_boosting": "Gradient Boosting",
    "gcn": "Graph Convolutional Network",
    "dmpnn": "D-MPNN (graph)",
    "dmpnn_desc": "D-MPNN + descriptors (hybrid)",
}
CALL_LABELS = {
    "permeable": "Permeable (confident)",
    "not permeable": "Not permeable (confident)",
    "uncertain": "Uncertain: interval spans the cutoff",
    "n/a": "n/a",
}


# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #
def available_models() -> list[str]:
    names = sorted(p.name.removesuffix("_model.pkl") for p in config.MODELS_DIR.glob("*_model.pkl"))
    return [n for n in names if n != "dummy_mean"]


def read_metadata() -> dict:
    path = config.MODELS_DIR / "metadata.json"
    return json.loads(path.read_text()) if path.exists() else {}


@st.cache_data(show_spinner=False)
def cal_data():
    return load_calibration_data()


@st.cache_resource(show_spinner=False)
def get_calibrator(models: tuple, cutoff: float):
    return calibrator_for(models, cutoff, cal_data())


@st.cache_data(show_spinner=False)
def read_csv_if_exists(name: str):
    path = config.REPORTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


@st.cache_resource(show_spinner="Loading reference set for applicability checks...")
def load_reference():
    """Fingerprints + MW range of the known molecules (for similarity / out-of-range warnings).
    Needs the dataset; on a public deployment without it the app simply skips these checks."""
    try:
        df = load_dataset()
    except Exception:
        return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols = [Chem.MolFromSmiles(s) for s in df["smiles"]]
    fps = [gen.GetFingerprint(m) for m in mols]
    mw = np.array([Descriptors.MolWt(m) for m in mols])
    return {"fps": fps, "mw_lo": float(np.percentile(mw, 1)), "mw_hi": float(np.percentile(mw, 99)), "gen": gen}


# --------------------------------------------------------------------------- #
# Input validation and prediction (must never crash on bad input)
# --------------------------------------------------------------------------- #
def validate_smiles(smiles) -> tuple[Chem.Mol | None, str]:
    """-> (molecule, "") if usable, else (None, reason)."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None, "empty input"
    smiles = smiles.strip()
    if len(smiles) > MAX_SMILES_LEN:
        return None, f"longer than {MAX_SMILES_LEN} characters"
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        mol = None
    if mol is None:
        return None, "not a valid SMILES"
    n = mol.GetNumHeavyAtoms()
    if n == 0:
        return None, "no atoms"
    if n > MAX_HEAVY_ATOMS:
        return None, f"more than {MAX_HEAVY_ATOMS} heavy atoms"
    return mol, ""


def safe_predict(smiles: list[str], model: str) -> np.ndarray:
    """Score a batch; if it fails, score molecule by molecule so one bad molecule cannot sink the rest."""
    try:
        return np.asarray(predict_permeability(smiles, model_name=model), dtype=float)
    except FileNotFoundError:
        raise
    except Exception:
        out = np.full(len(smiles), np.nan)
        for i, s in enumerate(smiles):
            try:
                out[i] = predict_permeability(s, model_name=model)
            except Exception:
                pass
        return out


@st.cache_data(show_spinner=False)
def predict_table(entries: tuple, models: tuple) -> pd.DataFrame:
    df = pd.DataFrame(list(entries), columns=["Name", "SMILES"])
    checked = [validate_smiles(s) for s in df["SMILES"]]
    mols = [m for m, _ in checked]
    df["Valid"] = [m is not None for m in mols]
    df["Problem"] = [why for _, why in checked]
    valid = df["Valid"].to_numpy()

    for m in models:
        df[m] = np.nan
        if valid.any():
            df.loc[valid, m] = safe_predict(df.loc[valid, "SMILES"].tolist(), m)

    preds = df[list(models)]
    df["Consensus"] = preds.mean(axis=1, skipna=False)  # needs every selected model to have scored the molecule
    df["Model spread"] = preds.std(axis=1, ddof=0, skipna=False) if len(models) > 1 else np.nan
    failed = valid & df["Consensus"].isna().to_numpy()
    df.loc[failed, "Problem"] = "a selected model could not score this molecule"
    df.loc[failed, "Valid"] = False

    notes = []
    for mol, smi in zip(mols, df["SMILES"]):
        n = []
        if mol is not None:
            if "." in smi:
                n.append("multiple fragments")
            if max((len(r) for r in mol.GetRingInfo().AtomRings()), default=0) < 7:
                n.append("no macrocycle ring")
        notes.append("; ".join(n))
    df["Note"] = notes

    ref = load_reference()
    sims = np.full(len(df), np.nan)
    if ref is not None:
        for i, mol in enumerate(mols):
            if mol is not None and df.loc[i, "Valid"]:
                fp = ref["gen"].GetFingerprint(mol)
                sims[i] = max(DataStructs.BulkTanimotoSimilarity(fp, ref["fps"]))
    df["Nearest-neighbour similarity"] = sims
    return df


def add_confidence(df: pd.DataFrame, models: list[str], cutoff: float, alpha: float):
    """Add verdict + calibrated confidence columns. Cheap, so it is recomputed when cutoff/level change."""
    out = df.copy()
    cal = get_calibrator(tuple(models), float(cutoff))
    consensus = out["Consensus"].to_numpy(dtype=float)
    out["Verdict"] = np.where(out["Valid"], np.where(consensus >= cutoff, "Likely permeable", "Likely impermeable"), "invalid")
    for c in ("P(permeable)", "Interval low", "Interval high"):
        out[c] = np.nan
    out["Confidence call"] = "n/a"
    if cal is not None:
        lo, hi = cal.interval(consensus, alpha)
        out["P(permeable)"] = cal.p_permeable(consensus)
        out["Interval low"], out["Interval high"] = lo, hi
        out["Confidence call"] = [CALL_LABELS[c] for c in cal.call(consensus, alpha)]
    out.loc[~out["Valid"], ["P(permeable)", "Interval low", "Interval high"]] = np.nan
    out.loc[~out["Valid"], "Confidence call"] = "n/a"
    return out, cal


# --------------------------------------------------------------------------- #
# Input parsing
# --------------------------------------------------------------------------- #
def parse_text(text: str) -> list[tuple[str, str]]:
    """One molecule per line: `SMILES [optional name]`. Lines starting with # are ignored."""
    entries = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        entries.append((parts[1] if len(parts) > 1 else f"mol_{len(entries) + 1}", parts[0]))
    return entries


def parse_csv(upload) -> list[tuple[str, str]]:
    df = pd.read_csv(upload, nrows=MAX_BATCH + 1)  # never read more than we will use
    cols = {c.lower(): c for c in df.columns}
    if "smiles" not in cols:
        raise ValueError("CSV needs a 'SMILES' column.")
    name_col = next((cols[c] for c in ("name", "id", "compound", "compound_id") if c in cols), None)
    names = df[name_col].astype(str) if name_col else pd.Series([f"mol_{i + 1}" for i in range(len(df))])
    return list(zip(names, df[cols["smiles"]].astype(str).str.strip()))


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def domain_label(sim: float) -> str:
    if np.isnan(sim):
        return "n/a"
    if sim >= 0.5:
        return "Close analogs known"
    if sim >= 0.3:
        return "Moderate"
    return "Far from training data"


def show_detail(row: pd.Series, models: list[str], cutoff: float, cal, level: str) -> None:
    mol = Chem.MolFromSmiles(row["SMILES"])
    left, right = st.columns([1, 1])
    with left:
        st.image(Draw.MolToImage(mol, size=(520, 420)), caption=row["Name"])
    with right:
        st.metric("Predicted log PAMPA (consensus)", f"{row['Consensus']:.2f}", help="Higher = more permeable.")
        st.markdown(f"**{row['Verdict']}** at cutoff {cutoff:g}")
        if cal is not None and not np.isnan(row["P(permeable)"]):
            c1, c2 = st.columns(2)
            c1.metric("P(permeable)", f"{row['P(permeable)']:.0%}",
                      help=f"Calibrated probability that the measured log PAMPA is ≥ {cutoff:g} (Platt scaling fitted on "
                           f"{cal.n_} held-out molecules; reliability checked on a separate test set).")
            c2.metric(f"{level} interval", f"[{row['Interval low']:.2f}, {row['Interval high']:.2f}]",
                      help="Split-conformal prediction interval. For molecules like the held-out calibration set it contains the "
                           "measured value at least this often. It is an average guarantee, not a promise for this molecule.")
            st.markdown(f"**{row['Confidence call']}**")
        else:
            st.info("Statistical confidence is unavailable for this model selection "
                    "(no calibration data). Run `make classify` to create it.")
        if len(models) > 1:
            st.caption(f"Model spread (SD across models): {row['Model spread']:.2f}")
        sim = row["Nearest-neighbour similarity"]
        st.caption("Applicability domain: " + domain_label(sim)
                   + ("" if np.isnan(sim) else f" (nearest known molecule Tanimoto = {sim:.2f})"))
        if row.get("Note"):
            st.warning(f"Note: {row['Note']}.")

        ring_sizes = [len(r) for r in mol.GetRingInfo().AtomRings()]
        mw = Descriptors.MolWt(mol)
        props = pd.DataFrame(
            {
                "Property": ["Mol. weight", "Heavy atoms", "Largest ring", "H-bond donors", "H-bond acceptors",
                             "TPSA (Å²)", "cLogP", "Rotatable bonds"],
                "Value": [f"{mw:.1f}", mol.GetNumHeavyAtoms(), max(ring_sizes, default=0),
                          rdMolDescriptors.CalcNumHBD(mol), rdMolDescriptors.CalcNumHBA(mol),
                          f"{rdMolDescriptors.CalcTPSA(mol):.1f}", f"{Descriptors.MolLogP(mol):.2f}",
                          rdMolDescriptors.CalcNumRotatableBonds(mol)],
            }
        )
        st.dataframe(props, hide_index=True)
        ref = load_reference()
        if ref and not (ref["mw_lo"] <= mw <= ref["mw_hi"]):
            st.warning(f"MW {mw:.0f} is outside the range covering 98% of the training data "
                       f"({ref['mw_lo']:.0f}-{ref['mw_hi']:.0f}); treat the prediction with caution.")

    if len(models) > 1:
        st.bar_chart(pd.Series({MODEL_LABELS.get(m, m): row[m] for m in models}, name="log PAMPA"))


# --------------------------------------------------------------------------- #
# Header + sidebar
# --------------------------------------------------------------------------- #
st.title("🧬 Cyclic Peptide PAMPA Permeability Predictor")
st.caption("Models trained on CycPeptMPDB. Paste SMILES or upload a CSV; compare models; get a calibrated "
           "confidence for the permeable / not-permeable call; download results.")

models_avail = available_models()
meta = read_metadata()
cal_df = cal_data()
cal_meta = read_calibration_meta()
if cal_df is not None:  # offer only models that have calibration data (and therefore a confidence estimate)
    calibrated = [m for m in models_avail if m in calibrated_models(cal_df)]
    models_avail = calibrated or models_avail
if not models_avail:
    st.error("No trained models found in `models/`. Run `make train` first.")
    st.stop()

st.sidebar.header("Settings")
default_models = [meta["best_model"]] if meta.get("best_model") in models_avail else models_avail[:1]
selected_models = st.sidebar.multiselect(
    "Models", options=models_avail, default=default_models, format_func=lambda m: MODEL_LABELS.get(m, m),
    help="Select several to get a consensus (mean) and see how much the models disagree.",
)
cutoff = st.sidebar.number_input(
    "Permeability cutoff (log Papp)", value=DEFAULT_CUTOFF, step=0.1,
    help="At or above this value = 'permeable'. Confidence estimates are recomputed for the cutoff you choose.",
)
level = st.sidebar.selectbox("Interval confidence level", list(LEVELS), index=1,
                             help="A higher level gives a wider interval and fewer confident calls.")
alpha = LEVELS[level]

with st.sidebar.expander("Held-out model performance"):
    perf = meta.get("mean_metrics", {})
    rows = [
        {"Model": MODEL_LABELS.get(m, m), "RMSE": perf[f"{m}/test"]["rmse"],
         "R²": perf[f"{m}/test"]["r2"], "Spearman": perf[f"{m}/test"]["spearman"]}
        for m in models_avail if f"{m}/test" in perf
    ]
    if rows:
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
        st.caption(f"Regression, mean over seeds, {meta.get('split', 'scaffold')} split. "
                   "Predictions for new scaffolds will typically be less accurate than on known ones.")
    else:
        st.caption("No metrics found. Run `make train`.")

with st.sidebar.expander("About this tool"):
    st.markdown(
        "Predictions are statistical estimates, not measurements.\n\n"
        "- **P(permeable):** calibrated probability from logistic (Platt) scaling.\n"
        "- **Interval and confident call:** split-conformal prediction, which has a coverage guarantee on average for "
        "molecules like the held-out calibration set. If the interval straddles the cutoff the call is *uncertain*.\n"
        "- **Applicability domain:** similarity to known molecules; low similarity means extrapolation.\n\n"
        "PAMPA is an artificial-membrane assay, not cell permeability or bioavailability."
    )

# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #
tab_paste, tab_csv = st.tabs(["Paste SMILES", "Upload CSV"])
entries: list[tuple[str, str]] | None = None

with tab_paste:
    cols = st.columns(len(EXAMPLES))
    for col, (label, smi) in zip(cols, EXAMPLES.items()):
        col.button(f"Load: {label}", on_click=lambda s=smi: st.session_state.update(smiles_text=s))
    with st.form("paste_form"):
        text = st.text_area(
            "SMILES (one per line; optional name after a space)", key="smiles_text", height=160,
            placeholder="CC1NC(=O)...  my_peptide_1\nCC1C(=O)N(C)...  my_peptide_2",
        )
        go_paste = st.form_submit_button("Predict", type="primary")
    if go_paste:
        entries = parse_text(text)

with tab_csv:
    with st.form("csv_form"):
        upload = st.file_uploader("CSV with a SMILES column (optional Name/ID column)", type="csv")
        go_csv = st.form_submit_button("Predict from CSV", type="primary")
    if go_csv:
        if upload is None:
            st.error("Please choose a CSV file.")
        else:
            try:
                entries = parse_csv(upload)
            except Exception as e:
                st.error(f"Could not read CSV: {e}")

if entries is not None:
    if not entries:
        st.error("No SMILES found.")
    elif not selected_models:
        st.error("Select at least one model in the sidebar.")
    else:
        if len(entries) > MAX_BATCH:
            st.warning(f"Only the first {MAX_BATCH} molecules are processed.")
            entries = entries[:MAX_BATCH]
        try:
            with st.spinner(f"Predicting {len(entries)} molecule(s)..."):
                st.session_state["results"] = predict_table(tuple(entries), tuple(selected_models))
                st.session_state["results_models"] = list(selected_models)
        except FileNotFoundError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Error during prediction: {e}")

# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
results: pd.DataFrame | None = st.session_state.get("results")
if results is not None:
    used_models: list[str] = st.session_state["results_models"]
    st.divider()
    st.subheader("Results")

    out, cal = add_confidence(results, used_models, cutoff, alpha)
    if cal is None:
        st.info("Calibrated confidence is unavailable for this model selection. Run `make classify` to create calibration data.")
    else:
        st.caption(f"Confidence is calibrated on {cal.n_} held-out validation molecules "
                   f"(seed {cal_meta.get('seed', '?')}); intervals are ±{cal.quantile(alpha):.2f} log units at the {level} level.")

    n_bad = int((~results["Valid"]).sum())
    if n_bad:
        st.warning(f"{n_bad} input(s) could not be processed and were skipped; see the 'Problem' column.")

    out["Applicability domain"] = out["Nearest-neighbour similarity"].map(domain_label)
    show_cols = ["Name", "SMILES", "Valid", "Problem", *used_models, "Consensus", "Model spread", "Verdict",
                 "P(permeable)", "Interval low", "Interval high", "Confidence call",
                 "Nearest-neighbour similarity", "Applicability domain", "Note"]
    out = out[show_cols].rename(columns={m: f"{MODEL_LABELS.get(m, m)} (log PAMPA)" for m in used_models})
    st.dataframe(out.round(3), hide_index=True)
    st.download_button("Download results (CSV)", out.round(4).to_csv(index=False).encode(),
                       file_name="permeability_predictions.csv", mime="text/csv")

    valid_rows = add_confidence(results[results["Valid"]].reset_index(drop=True), used_models, cutoff, alpha)[0]
    if len(valid_rows):
        st.subheader("Molecule details")
        choice = st.selectbox("Molecule", options=range(len(valid_rows)),
                              format_func=lambda i: f"{valid_rows.loc[i, 'Name']}", index=0) \
            if len(valid_rows) > 1 else 0
        show_detail(valid_rows.loc[choice], used_models, cutoff, cal, level)

# --------------------------------------------------------------------------- #
# Held-out evaluation (binary classification at the cutoff + confusion matrices)
# --------------------------------------------------------------------------- #
clf = read_csv_if_exists("classification_metrics.csv")
if clf is not None:
    st.divider()
    with st.expander("How reliable is the permeable / not-permeable call? (held-out test set)", expanded=False):
        shown = clf[clf["model"].isin([*models_avail, "ensemble"])].copy()
        shown["Model"] = shown["model"].map(lambda m: "Ensemble (mean of calibrated models)" if m == "ensemble" else MODEL_LABELS.get(m, m))
        cols_map = {"sensitivity": "Sensitivity", "specificity": "Specificity", "precision": "Precision",
                    "accuracy": "Accuracy", "auroc": "AUROC", "auprc": "AUPRC", "mcc": "MCC"}
        st.dataframe(shown[["Model", "n", *cols_map]].rename(columns=cols_map).round(3), hide_index=True)
        if len(shown):
            r = shown.iloc[0]
            st.caption(f"Cutoff {r['cutoff']:g}; {r['prevalence']:.0%} of test molecules are permeable "
                       f"(AUPRC baseline = {r['prevalence']:.2f}); seed {int(r['seed'])}. "
                       "Test molecules were never used for training, tuning or calibration.")
        for fname, caption in (("confusion_matrices.png", "Confusion matrices (rows: measured; columns: predicted)"),
                               ("reliability_diagram.png", "Reliability of P(permeable): points near the diagonal mean the probability can be trusted")):
            path = config.REPORTS_DIR / "figures" / fname
            if path.exists():
                st.image(str(path), caption=caption)
