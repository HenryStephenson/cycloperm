"""Streamlit UI for the cyclic-peptide PAMPA permeability models."""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import streamlit as st
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Draw, rdFingerprintGenerator, rdMolDescriptors

from cycloperm import config
from cycloperm.dataset import load_dataset
from cycloperm.modeling.predict import predict_permeability

st.set_page_config(page_title="Cyclic Peptide Permeability Predictor", page_icon="🧬", layout="wide")

MAX_BATCH = 500
DEFAULT_CUTOFF = -6.0  # log10 Papp; a commonly used permeable/impermeable threshold
EXAMPLES = {
    "Cyclo(Ala)6 (toy example)": "CC1NC(=O)C(C)NC(=O)C(C)NC(=O)C(C)NC(=O)C(C)NC(=O)C(C)NC1=O",
    "Sample N-methylated cyclic peptide": "CC1C(=O)N(C)CC(=O)NC(=O)C(CC2=CC=CC=C2)NC(=O)C(CC(C)C)NC1=O",
}
MODEL_LABELS = {
    "random_forest": "Random Forest",
    "svm": "Support Vector Machine",
    "ridge_regression": "Ridge Regression",
    "hist_gradient_boosting": "Gradient Boosting",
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


@st.cache_resource(show_spinner="Loading reference set for applicability checks...")
def load_reference():
    """Fingerprints + MW range of the known molecules (for similarity / out-of-range warnings)."""
    try:
        df = load_dataset()
    except Exception:
        return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols = [Chem.MolFromSmiles(s) for s in df["smiles"]]
    fps = [gen.GetFingerprint(m) for m in mols]
    mw = np.array([Descriptors.MolWt(m) for m in mols])
    return {"fps": fps, "mw_lo": float(np.percentile(mw, 1)), "mw_hi": float(np.percentile(mw, 99)), "gen": gen}


@st.cache_data(show_spinner=False)
def predict_table(entries: tuple, models: tuple) -> pd.DataFrame:
    df = pd.DataFrame(list(entries), columns=["Name", "SMILES"])
    mols = [Chem.MolFromSmiles(s) for s in df["SMILES"]]
    valid = np.array([m is not None for m in mols])
    df["Valid"] = valid

    for m in models:
        df[m] = np.nan
        if valid.any():
            df.loc[valid, m] = predict_permeability(df.loc[valid, "SMILES"].tolist(), model_name=m)

    df["Consensus"] = df[list(models)].mean(axis=1)
    df["Model spread"] = df[list(models)].std(axis=1, ddof=0) if len(models) > 1 else np.nan

    ref = load_reference()
    sims = np.full(len(df), np.nan)
    if ref is not None:
        for i, mol in enumerate(mols):
            if mol is not None:
                fp = ref["gen"].GetFingerprint(mol)
                sims[i] = max(DataStructs.BulkTanimotoSimilarity(fp, ref["fps"]))
    df["Nearest-neighbour similarity"] = sims
    return df


# --------------------------------------------------------------------------- #
# Input parsing
# --------------------------------------------------------------------------- #
def parse_text(text: str) -> list[tuple[str, str]]:
    """One molecule per line: `SMILES [optional name]`. Lines starting with # are ignored."""
    entries = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        entries.append((parts[1] if len(parts) > 1 else f"mol_{len(entries) + 1}", parts[0]))
    return entries


def parse_csv(upload) -> list[tuple[str, str]]:
    df = pd.read_csv(upload)
    cols = {c.lower(): c for c in df.columns}
    if "smiles" not in cols:
        raise ValueError("CSV needs a 'SMILES' column.")
    name_col = next((cols[c] for c in ("name", "id", "compound", "compound_id") if c in cols), None)
    names = df[name_col].astype(str) if name_col else pd.Series([f"mol_{i + 1}" for i in range(len(df))])
    return list(zip(names, df[cols["smiles"]].astype(str).str.strip()))


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def confidence_label(sim: float) -> str:
    if np.isnan(sim):
        return "n/a"
    if sim >= 0.5:
        return "Higher (close analogs known)"
    if sim >= 0.3:
        return "Medium"
    return "Low (far from training data)"


def show_detail(row: pd.Series, models: list[str], cutoff: float) -> None:
    mol = Chem.MolFromSmiles(row["SMILES"])
    left, right = st.columns([1, 1])
    with left:
        st.image(Draw.MolToImage(mol, size=(520, 420)), caption=row["Name"])
    with right:
        verdict = "Likely permeable" if row["Consensus"] >= cutoff else "Likely impermeable"
        st.metric("Predicted log PAMPA (consensus)", f"{row['Consensus']:.2f}", help="Higher = more permeable.")
        st.markdown(f"**{verdict}** at cutoff {cutoff:g}")
        if len(models) > 1:
            st.caption(f"Model spread (SD across models): {row['Model spread']:.2f}")
        st.caption(f"Confidence: {confidence_label(row['Nearest-neighbour similarity'])}"
                   + ("" if np.isnan(row["Nearest-neighbour similarity"])
                      else f" - nearest known molecule Tanimoto = {row['Nearest-neighbour similarity']:.2f}"))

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

        if max(ring_sizes, default=0) < 7:
            st.warning("No ring of 7+ atoms: this does not look like a macrocycle.")
        ref = load_reference()
        if ref and not (ref["mw_lo"] <= mw <= ref["mw_hi"]):
            st.warning(f"MW {mw:.0f} is outside the range covering 98% of the training data "
                       f"({ref['mw_lo']:.0f}-{ref['mw_hi']:.0f}); treat the prediction with caution.")

    if len(models) > 1:
        st.bar_chart(pd.Series({MODEL_LABELS.get(m, m): row[m] for m in models}, name="log PAMPA"))


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.title("🧬 Cyclic Peptide PAMPA Permeability Predictor")
st.caption("Models trained on CycPeptMPDB. Paste SMILES or upload a CSV; compare models; download results.")

models_avail = available_models()
meta = read_metadata()
if not models_avail:
    st.error("No trained models found in `models/`. Run `make train` first.")
    st.stop()

st.sidebar.header("Settings")
default_models = [meta["best_model"]] if meta.get("best_model") in models_avail else models_avail[:1]
selected_models = st.sidebar.multiselect(
    "Models", options=models_avail, default=default_models, format_func=lambda m: MODEL_LABELS.get(m, m),
    help="Select several to get a consensus and see how much the models disagree.",
)
cutoff = st.sidebar.number_input(
    "Permeability cutoff (log Papp)", value=DEFAULT_CUTOFF, step=0.1,
    help="Molecules at or above this predicted value are labelled 'likely permeable'.",
)

with st.sidebar.expander("Held-out model performance"):
    perf = meta.get("mean_metrics", {})
    rows = [
        {"Model": MODEL_LABELS.get(m, m), "RMSE": perf[f"{m}/test"]["rmse"],
         "R²": perf[f"{m}/test"]["r2"], "Spearman": perf[f"{m}/test"]["spearman"]}
        for m in models_avail if f"{m}/test" in perf
    ]
    if rows:
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
        st.caption(f"Mean over seeds, {meta.get('split', 'scaffold')} split. "
                   "Predictions for new scaffolds will typically be less accurate than on known ones.")
    else:
        st.caption("No metrics found. Run `make train`.")

with st.sidebar.expander("About this tool"):
    st.markdown(
        "Predictions are statistical estimates, not measurements. Check the *confidence* column: "
        "molecules dissimilar to the training set are extrapolations. GCN/DMPNN models can be added "
        "once their training scripts exist in `cycloperm/modeling/`."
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

    n_bad = int((~results["Valid"]).sum())
    if n_bad:
        st.warning(f"{n_bad} SMILES could not be parsed by RDKit and were skipped (see 'Valid' column).")

    out = results.copy()
    out["Verdict"] = np.where(out["Valid"],
                              np.where(out["Consensus"] >= cutoff, "Likely permeable", "Likely impermeable"), "invalid")
    out["Confidence"] = out["Nearest-neighbour similarity"].map(confidence_label)
    show_cols = ["Name", "SMILES", "Valid", *used_models, "Consensus", "Model spread", "Verdict",
                 "Nearest-neighbour similarity", "Confidence"]
    out = out[show_cols].rename(columns={m: f"{MODEL_LABELS.get(m, m)} (log PAMPA)" for m in used_models})
    st.dataframe(out.round(3), hide_index=True)
    st.download_button("Download results (CSV)", out.round(4).to_csv(index=False).encode(),
                       file_name="permeability_predictions.csv", mime="text/csv")

    valid_rows = results[results["Valid"]].reset_index(drop=True)
    if len(valid_rows):
        st.subheader("Molecule details")
        choice = st.selectbox("Molecule", options=range(len(valid_rows)),
                              format_func=lambda i: f"{valid_rows.loc[i, 'Name']}", index=0) \
            if len(valid_rows) > 1 else 0
        show_detail(valid_rows.loc[choice], used_models, cutoff)
