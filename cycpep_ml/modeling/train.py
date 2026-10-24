import os
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from cycpep_ml.dataset import load_pampa_data
from cycpep_ml.features import extract_baseline_features

def train_baselines():
    print("Loading and sanitizing data using Murcko scaffold split...")
    data = load_pampa_data()
    
    X_train_smiles = data["X_train"]
    y_train = data["y_train"]  # Already log-scale values (-4.5, -6.0, etc.)
    X_val_smiles = data["X_val"]
    y_val = data["y_val"]
    X_test_smiles = data["X_test"]
    y_test = data["y_test"]

    print("Extracting RDKit features (Morgan fingerprints + Descriptors)...")
    X_train = extract_baseline_features(X_train_smiles)
    X_val = extract_baseline_features(X_val_smiles)
    X_test = extract_baseline_features(X_test_smiles)

    # Define models with Pipeline scaling to prevent data leakage and ensure stable convergence
    models = {
        "linear_regression": Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', LinearRegression())
        ]),
        "svm": Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', SVR(kernel='rbf', C=1.0, epsilon=0.1))
        ]),
        "random_forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    }

    os.makedirs("models", exist_ok=True)

    for name, model in models.items():
        print(f"\n-> Training {name}...")
        model.fit(X_train, y_train)
        
        # Evaluate on Validation set
        val_preds = model.predict(X_val)
        val_mae = mean_absolute_error(y_val, val_preds)
        print(f"   [{name} | Validation] MAE: {val_mae:.4f}")
        
        # Evaluate on Test set (held-out scaffold test)
        test_preds = model.predict(X_test)
        test_mae = mean_absolute_error(y_test, test_preds)
        test_rmse = root_mean_squared_error(y_test, test_preds)
        test_r2 = r2_score(y_test, test_preds)
        
        print(f"   [{name} | Test OOD] MAE: {test_mae:.4f} | RMSE: {test_rmse:.4f} | R2: {test_r2:.4f}")
        
        # Save entire trained pipeline object
        model_path = os.path.join("models", f"{name}_model.pkl")
        joblib.dump(model, model_path)
        print(f"   Saved model pipeline to {model_path}")

if __name__ == "__main__":
    train_baselines()
