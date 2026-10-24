import os
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from cycpep_ml.dataset import load_pampa_data
from cycpep_ml.features import extract_baseline_features

def print_banner(title):
    print("\n" + "="*70)
    print(f" DIAGNOSTIC: {title}")
    print("="*70)

def evaluate_and_print(y_true, y_pred, label="Evaluation"):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"   [{label}] MAE: {mae:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}")
    return mae, rmse, r2

def train_baselines():
    print_banner("1. DATASET & MURCKO SCAFFOLD SPLIT")
    data = load_pampa_data()
    
    X_train_smiles, y_train = data["X_train"], data["y_train"]
    X_val_smiles, y_val = data["X_val"], data["y_val"]
    X_test_smiles, y_test = data["X_test"], data["y_test"]

    print(f"-> Train samples:      {len(X_train_smiles)}")
    print(f"-> Validation samples: {len(X_val_smiles)}")
    print(f"-> Test (OOD) samples: {len(X_test_smiles)}")
    
    print(f"\n-> Target PAMPA (log10) Distributions:")
    print(f"   Train      -> Mean: {np.mean(y_train):.3f} | Std: {np.std(y_train):.3f} | Min: {np.min(y_train):.3f} | Max: {np.max(y_train):.3f}")
    print(f"   Validation -> Mean: {np.mean(y_val):.3f} | Std: {np.std(y_val):.3f} | Min: {np.min(y_val):.3f} | Max: {np.max(y_val):.3f}")
    print(f"   Test       -> Mean: {np.mean(y_test):.3f} | Std: {np.std(y_test):.3f} | Min: {np.min(y_test):.3f} | Max: {np.max(y_test):.3f}")

    print_banner("2. FEATURE EXTRACTION & SCALING VERIFICATION")
    X_train = extract_baseline_features(X_train_smiles)
    X_val = extract_baseline_features(X_val_smiles)
    X_test = extract_baseline_features(X_test_smiles)

    print(f"-> Feature Matrix Shape (Train): {X_train.shape}")
    print(f"-> Total Features: {X_train.shape[1]} (2048 Morgan bits + 7 descriptors)")
    print(f"-> Raw Feature Range (Before Scaler) -> Min: {X_train.min():.2f}, Max: {X_train.max():.2f}")

    print_banner("3. MODEL TRAINING & DIAGNOSTIC INTROSPECTION")

    # Tuned models with robust scaling
    models = {
        "ridge_regression": Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', Ridge(alpha=10.0, random_state=42))
        ]),
        "svm": Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', SVR(kernel='rbf', C=5.0, epsilon=0.05, gamma='scale'))
        ]),
        "random_forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=None,
            random_state=42,
            n_jobs=-1
        )
    }

    os.makedirs("models", exist_ok=True)

    for name, model in models.items():
        print(f"\n--- Training: {name.upper()} ---")
        model.fit(X_train, y_train)
        
        # Evaluate splits
        train_preds = model.predict(X_train)
        evaluate_and_print(y_train, train_preds, label="Train")
        
        val_preds = model.predict(X_val)
        evaluate_and_print(y_val, val_preds, label="Validation")
        
        test_preds = model.predict(X_test)
        evaluate_and_print(y_test, test_preds, label="Test OOD")
        
        # Diagnostic introspection
        if name == "ridge_regression":
            coefs = model.named_steps['regressor'].coef_
            print(f"   [Diagnostic] Ridge Coefs L2 Norm: {np.linalg.norm(coefs):.4f} | Max: {coefs.max():.4f} | Min: {coefs.min():.4f}")
        elif name == "svm":
            svr_obj = model.named_steps['regressor']
            n_support = len(svr_obj.support_)
            print(f"   [Diagnostic] SVR Support Vectors: {n_support} / {len(X_train)} ({n_support/len(X_train)*100:.1f}%)")
        elif name == "random_forest":
            importances = model.feature_importances_
            print(f"   [Diagnostic] RF Max Feature Importance: {importances.max():.4f} (Descriptor count: 7, Fingerprint bits: 2048)")

        # Save checkpoint
        model_path = os.path.join("models", f"{name}_model.pkl")
        joblib.dump(model, model_path)
        print(f"   Saved model pipeline to {model_path}")

    print_banner("TRAINING COMPLETE")
    print("Run `make train` anytime to review these diagnostics, or `make app` to launch the UI.")

if __name__ == "__main__":
    train_baselines()
