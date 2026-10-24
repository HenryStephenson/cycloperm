import os
import joblib
from rdkit import Chem
from cycpep_ml.features import extract_baseline_features

def predict_permeability(smiles_str, model_name="random_forest"):
    """
    Runs inference on a single SMILES string using the saved model pipeline.
    """
    mol = Chem.MolFromSmiles(smiles_str)
    if mol is None:
        raise ValueError("Invalid SMILES string provided. RDKit could not parse it.")
        
    model_path = os.path.join("models", f"{model_name}_model.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found at {model_path}. Please run `make train` first.")
        
    # Load the scikit-learn Pipeline (includes scaler + regressor)
    pipeline = joblib.load(model_path)
    
    # Extract features
    features = extract_baseline_features([smiles_str])
    
    # Predict (pipeline automatically scales features if it contains a scaler)
    prediction = pipeline.predict(features)[0]
    return float(prediction)
