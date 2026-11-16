"""Inference with a saved pipeline (preprocessing + model are bundled in one object)."""
from __future__ import annotations

import json
import warnings
from functools import lru_cache
from typing import Sequence

import joblib
import numpy as np
import sklearn

from cycpep_ml import config
from cycpep_ml.features import FEATURE_VERSION, featurize

_METADATA_PATH = config.MODELS_DIR / "metadata.json"


def _load_metadata() -> dict:
    if _METADATA_PATH.exists():
        with open(_METADATA_PATH) as f:
            return json.load(f)
    return {}


@lru_cache(maxsize=8)
def _load_model(model_name: str):
    path = config.MODELS_DIR / f"{model_name}_model.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {path}. Please run `make train` first.")

    meta = _load_metadata()
    if meta:
        if meta.get("feature_version") != FEATURE_VERSION:
            raise RuntimeError(
                f"Feature version mismatch: model trained with v{meta.get('feature_version')}, "
                f"code is v{FEATURE_VERSION}. Retrain."
            )
        trained_sk = meta.get("versions", {}).get("sklearn")
        if trained_sk and trained_sk != sklearn.__version__:
            warnings.warn(f"Model trained with scikit-learn {trained_sk}, running {sklearn.__version__}.")
    return joblib.load(path)


def predict_permeability(smiles: str | Sequence[str], model_name: str | None = None):
    """Predict log PAMPA permeability. Accepts one SMILES (-> float) or a list (-> ndarray).

    If `model_name` is None, the model selected on validation data during training is used.
    """
    single = isinstance(smiles, str)
    smiles_list = [smiles] if single else list(smiles)
    if model_name is None:
        model_name = _load_metadata().get("best_model", "random_forest")

    pipeline = _load_model(model_name)
    X = featurize(smiles_list)  # raises ValueError listing any invalid SMILES
    preds = pipeline.predict(X)  # preprocessing + target inverse-transform happen inside
    return float(preds[0]) if single else np.asarray(preds)
