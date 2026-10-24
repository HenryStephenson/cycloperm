import streamlit as st
import time
from rdkit import Chem
from cycpep_ml.modeling.predict import predict_permeability

st.set_page_config(
    page_title="Macrocyclic Peptide Permeability Predictor",
    page_icon="🧬",
    layout="centered"
)

st.title("🧬 Macrocyclic Peptide PAMPA Permeability Predictor")
st.markdown("""
Predict membrane permeability estimates for arbitrary macrocyclic peptides trained on the **CycPeptMPDB** database. 
Select your model architecture, enter a valid SMILES string, and run inference.
""")

# Sidebar settings or configuration notes
st.sidebar.header("Model Selection & Info")
model_choice = st.sidebar.selectbox(
    "Choose Model Architecture",
    options=["random_forest", "svm", "linear_regression"],
    format_func=lambda x: {
        "random_forest": "Random Forest (Baseline)",
        "svm": "Support Vector Machine (Baseline)",
        "linear_regression": "Linear Regression (Baseline)"
    }[x]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Advanced Graph Models Note:** GCN and DMPNN architectures can be added "
    "here once their PyTorch training scripts are finalized in `cycpep_ml/modeling/`."
)

# Main interaction card
st.subheader("Input Structure")
default_smiles = "CC1C(=O)NC(CSSC2C(=O)N(C(...)C(=O)N1)CC(=O)N2)C" # Generic cyclic placeholder example or user input
smiles_input = st.text_area(
    "Enter Cyclic Peptide SMILES String:",
    value="CC1C(=O)N(C)CC(=O)NC(=O)C(CC2=CC=CC=C2)NC(=O)C(CC(C)C)NC1=O",
    help="Provide a valid canonical or isomeric SMILES string representing the cyclic peptide."
)

if st.button("Predict Permeability", type="primary"):
    if not smiles_input.strip():
        st.error("Please enter a valid SMILES string.")
    else:
        # Validate chemistry via RDKit first
        mol = Chem.MolFromSmiles(smiles_input.strip())
        if mol is None:
            st.error("Invalid SMILES string. RDKit could not parse the structure.")
        else:
            with st.spinner(f"Processing molecular graph features and running inference with {model_choice.upper()}..."):
                # Simulate a brief processing duration for UI polish
                time.sleep(0.8)
                try:
                    pred_value = predict_permeability(smiles_input.strip(), model_name=model_choice)
                    
                    st.success("Inference completed successfully!")
                    
                    # Metric display
                    col1, col2 = st.columns(2)
                    col1.metric(label="Predicted PAMPA Permeability", value=f"{pred_value:.3f}")
                    col2.metric(label="Model Architecture", value=model_choice.replace("_", " ").title())
                    
                except Exception as e:
                    st.error(f"Error during prediction: {e}")
