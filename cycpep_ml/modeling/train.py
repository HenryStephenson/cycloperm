import os
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge  # Upgraded from OLS to Ridge to fix multicollinearity blowup
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from cycpep_ml.dataset import load_pampa_data
from cycpep_ml.features import extract_baseline_features

def print_diagnostic_header(title):
    print("\n" + "="*60)
    print(f" DIAGNOSTIC: {title}")
    print("="*60)

def train_baselines():
    print_diagnostic_header("DATASET & SPLIT INSPECTION")
    data = load_pampa_data()
    
    X_train_smiles, y_train = data["X_train"], data["y_train"]
    X_val_smiles, y_val = data["X_val"], data["y_val"]
    X_test_smiles, y_test = data["X_test"], data["y_test"]

    print(f"-> Train samples: {len(X_train_smiles)}")
    print(f"-> Validation samples: {len(X_val_smiles)}")
    print(f"-> Test (OOD Scaffold) samples: {len(X_test_smiles)}")
    
    print(f"\n-> Target (PAMPA log-scale) Distributions:")
    print(f"   Train      -> Mean: {np.mean(y_train):.3f} | Std: {np.std(y_train):.3f} | Min: {np.min(y_train):.3f} | Max: {np.max(y_train):.3f}")
    print(f"   Validation -> Mean: {np.mean(y_val):.3f} | Std: {np.std(y_val):.3f} | Min: {np.min(y_val):.3f} | Max: {np.max(y_val):.3f}")
    print(f"   Test       -> Mean: {np.mean(y_test):.3f} | Std: {np.std(y_test):.3f} | Min: {np.min(y_test):.3f} | Max: {np.max(y_test):.3f}")

    print_diagnostic_header("FEATURE EXTRACTION INSPECTION")
    X_train = extract_baseline_features(X_train_smiles)
    X_val = extract_baseline_features(X_val_smiles)
    X_test = extract_baseline_features(X_test_smiles)

    print(f"-> Feature Matrix Shape (Train): {X_train.shape}")
    print(f"-> Total Features: {X_train.shape[1]} (2048 Morgan bits + 7 physicochemical descriptors)")
    sparsity = (1.0 - (np.count_nonzero(X_train) / X_train.size)) * 100
    print(f"-> Feature Matrix Sparsity: {sparsity:.2f}% zeros (typical for binary fingerprints)")
    print(f"-> Feature Values Range (Before Scaling) - Min: {X_train.min():.2f}, Max: {X_train.max():.2f}")

    print_diagnostic_header("MODEL TRAINING & EVALUATION")

    # Note: Upgraded linear_regression to Ridge(alpha=10.0) because unregularized OLS 
    # fails catastrophically on high-dimensional sparse fingerprint spaces.
    models = {
        "ridge_regression": Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', Ridge(alpha=10.0, random_state=42))
        ]),
        "svm": Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', SVR(kernel='rbf', C=1.0, epsilon=0.1))
        ]),
        "random_forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    }

    os.makedirs("models", exist_ok=True)

    for name, model in models.items():
        print(f"\n--- Training [{name}] ---")
        model.fit(X_train, y_train)
        
        # Train metrics (to check for overfitting)
        train_preds = model.predict(X_train)
        train_r2 = r2_score(y_train, train_preds)
        
        # Validation metrics
        val_preds = model.predict(X_val)
        val_mae = mean_absolute_error(y_val, val_preds)
        val_r2 = r2_score(y_val, val_preds)
        
        # Test metrics
        test_preds = model.predict(X_test)
        test_mae = mean_absolute_error(y_test, test_preds)
        test_rmse = root_mean_squared_error(y_test, test_preds)
        test_r2 = r2_score(y_test, test_preds)
        
        print(f"   Train R2      : {train_r2:.4f}")
        print(f"   Val MAE / R2  : {val_mae:.4f} / {val_r2:.4f}")
        print(f"   Test OOD Metrics:")
        print(f"     -> MAE      : {test_mae:.4f}")
        print(f"     -> RMSE     : {test_rmse:.4f}")
        print(f"     -> R2       : {test_r2:.4f}")
        
        # Specific model introspection diagnostics
        if name == "ridge_regression":
            coefs = model.named_steps['regressor'].coef_
            print(f"   [Diagnostic] Ridge Coefs -> Max: {coefs.max():.4f}, Min: {coefs.min():.4f}, Zeroes: {np.sum(coefs == 0)}")
        elif name == "svm":
            n_support = len(model.named_steps['regressor'].support_)
            print(f"   [Diagnostic] SVR Support Vectors: {n_support} out of {len(X_train)} training samples")
        elif name == "random_forest":
            importances = model.feature_importances_
            print(f"   [Diagnostic] RF Top Feature Index: {np.argmax(importances)} (Importance: {importances.max():.4f})")

        # Save checkpoint
        model_path = os.path.join("models", f"{name}_model.pkl")
        joblib.dump(model, model_path)
        print(f"   Saved model pipeline to {model_path}")

if __name__ == "__main__":
    train_baselines()
