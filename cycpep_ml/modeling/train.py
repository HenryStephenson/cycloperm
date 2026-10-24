import os
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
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

    print_diagnostic_header("FEATURE EXTRACTION INSPECTION")
    X_train = extract_baseline_features(X_train_smiles)
    X_val = extract_baseline_features(X_val_smiles)
    X_test = extract_baseline_features(X_test_smiles)

    print(f"-> Feature Matrix Shape (Train): {X_train.shape}")
    print(f"-> Total Features: {X_train.shape[1]} (2048 Morgan bits + ~200 RDKit 2D descriptors)")

    print_diagnostic_header("MODEL TRAINING & TUNING")

    os.makedirs("models", exist_ok=True)

    # 1. Random Forest (Strong baseline out of the box)
    print("\n--- Training [random_forest] ---")
    rf = RandomForestRegressor(n_estimators=150, max_depth=None, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    
    rf_test_preds = rf.predict(X_test)
    print(f"   Test OOD R2 : {r2_score(y_test, rf_test_preds):.4f}")
    joblib.dump(rf, "models/random_forest_model.pkl")

    # 2. Tuned Support Vector Regression (GridSearchCV on validation/train split)
    print("\n--- Training & Tuning [svm] (using GridSearchCV) ---")
    svr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', SVR(kernel='rbf'))
    ])
    
    # Quick hyperparameter grid to control support vector explosion
    param_grid = {
        'regressor__C': [1.0, 10.0],
        'regressor__gamma': ['scale', 0.001]
    }
    
    grid_search = GridSearchCV(svr_pipeline, param_grid, cv=3, scoring='r2', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    best_svm = grid_search.best_estimator_
    print(f"   Best SVM Parameters: {grid_search.best_params_}")
    
    svm_test_preds = best_svm.predict(X_test)
    print(f"   Test OOD R2 : {r2_score(y_test, svm_test_preds):.4f}")
    joblib.dump(best_svm, "models/svm_model.pkl")

    print("\nTraining complete. Run `make app` to test inference.")

if __name__ == "__main__":
    train_baselines()
