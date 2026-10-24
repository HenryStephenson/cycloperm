import os
import joblib
from rdkit import Chem
from cycpep_ml.features import extract_baseline_features

def predict_permeability(smiles_str, model_name="random_forest"):
    """
    Runs inference on a single SMILES string using the selected baseline model.
    """
    # Validate SMILES
    mol = Chem.MolFromSmiles(smiles_str)
    if mol is None:
        raise ValueError("Invalid SMILES string provided.")
        
    model_path = os.path.join("models", f"{model_name}_model.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found at {model_path}. Please run train.py first.")
        
    model = joblib.load(model_path)
    
    # Extract features for single sample
    features = extract_baseline_features([smiles_str])
    
    prediction = model.predict(features)[0]
    return float(prediction)
