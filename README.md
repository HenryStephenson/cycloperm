# CycPep Permeability ML

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Leveraging physicochemical descriptors and fingerprints of macrocyclic peptides to build machine learning models that predict peptide permeability through lipid membranes (PAMPA assay, log scale), with a Streamlit app for interactive predictions.

## Quick Start

Requires Python 3.13 and [conda](https://docs.conda.io/) (optional but recommended; RDKit installs cleanly with pip on 3.13 as well).

```bash
git clone git@github.com:HenryStephenson/exsu500-project.git
cd exsu500-project

# 1. Create and activate an environment
make create_environment
conda activate cycpep-permeability

# 2. Install the package and all dependencies (including ruff for linting)
make requirements

# 3. Get the data (not included in the repo, see "Data" below)
#    -> place it at data/raw/REAL_CycPeptMPDB.csv

# 4. Check that everything works (about a minute after the first featurisation)
make train-quick

# 5. Train and evaluate all models (saves models/, metrics and reports)
make train

# 6. Use the models
make app                                   # Streamlit UI
make predict SMILES="<your smiles here>"   # one-off command-line prediction
```

The first run computes all RDKit descriptors for every molecule, which takes several minutes. The result is cached in `data/processed/`, so later runs are much faster.

## Data

The dataset is not distributed with this repository. Download the cyclic peptide data from the CycPeptMPDB website and save it as `data/raw/REAL_CycPeptMPDB.csv`. The loader requires two columns:

| Column | Meaning |
|---|---|
| `SMILES` | Molecule structure |
| `PAMPA` | PAMPA permeability on a log scale (higher = more permeable) |

To use different column names or a different path, edit `cycpep_ml/config.py`.

Cleaning performed automatically (and logged at startup): rows with a missing or non-numeric target and invalid SMILES are dropped, SMILES are canonicalised, and replicate measurements of the same molecule are averaged into one row.

## Method

**Features** (`cycpep_ml/features.py`): Morgan *count* fingerprints (radius 2, 2048 bits) plus all RDKit 2D descriptors. Featurisation is stateless and cached. Everything data-dependent (median imputation, log-compression of heavy-tailed descriptors, standardisation, clipping to ±5 SD, removal of rare fingerprint bits) happens inside the scikit-learn pipeline and is fit on training data only, so nothing leaks from validation or test sets.

**Splitting** (`cycpep_ml/dataset.py`): randomised scaffold split (80/10/10) on Murcko scaffolds, so test molecules have scaffolds never seen in training. A random split is available for comparison (`make train-random`).

**Models** (`cycpep_ml/modeling/train.py`): mean-predictor baseline, Ridge regression, RBF support vector regression, random forest and histogram gradient boosting. All use the same preprocessing and a standardised target.

**Evaluation protocol**, repeated for several random seeds:
1. Hyperparameters are tuned by random search with scaffold-grouped cross-validation inside the training set only.
2. Models are compared and selected on the validation set.
3. The test set is never used for any decision. Results are reported as mean ± std across seeds for MAE, RMSE, R², Pearson and Spearman.

R² is computed on held-out data, so it can be negative (a model worse than predicting the test mean). Always compare against the `dummy_mean` baseline row.

## Make commands

Run `make help` for the full list. The main ones:

| Command | What it does |
|---|---|
| `make create_environment` | Create the conda environment |
| `make requirements` | Install the package (editable) plus dev tools |
| `make train` | Tune, evaluate and save all models. Override with e.g. `make train SEEDS="1 2 3" N_ITER=30` |
| `make train-quick` | One-seed, fast smoke test; saves nothing |
| `make train-random` | Same as `train` with a random split, for comparison; saves nothing |
| `make predict SMILES="..."` | Predict permeability for one molecule |
| `make app` | Launch the Streamlit app |
| `make clean` | Delete compiled files, trained models, metadata and result tables |
| `make clean-features` | Delete the cached feature matrices (do this after editing `features.py`) |
| `make lint` / `make format` | Check / auto-format code with ruff |

## Outputs

| Path | Contents |
|---|---|
| `models/<name>_model.pkl` | Saved pipelines (preprocessing + model) from the first seed's training split |
| `models/metadata.json` | Selected best model, library versions, tuned parameters, mean metrics |
| `reports/cv_results.csv` | Per-seed, per-model, per-split metrics |
| `data/processed/features_*.npy` | Cached feature matrices |

## Using the models from Python

```python
from cycpep_ml.modeling.predict import predict_permeability

predict_permeability("CC1NC(=O)C(C)NC(=O)C(C)NC(=O)C(C)NC(=O)C(C)NC(=O)C(C)NC1=O")   # float, best model
predict_permeability(["<smiles 1>", "<smiles 2>"], model_name="svm")                  # numpy array
```

Invalid SMILES raise a `ValueError` that lists the offending positions.

## Streamlit app

`make app` serves a UI that:
- accepts pasted SMILES (one per line, optional name) or a CSV upload with a `SMILES` column;
- runs one or several models and shows a consensus value and the spread between models;
- draws each structure with key properties (MW, TPSA, cLogP, H-bond donors/acceptors, ring size);
- flags low-confidence predictions (low similarity to known molecules, molecular weight outside the training range, no macrocycle ring);
- labels molecules permeable/impermeable at an adjustable cutoff (default −6.0) and downloads results as CSV.

## Limitations

- Predictions are statistical estimates, and accuracy on new scaffolds is lower than on familiar chemistry. Check the held-out metrics in the app sidebar or `reports/cv_results.csv`.
- Murcko scaffolds of large macrocycles can be nearly unique per molecule, so a scaffold split may be less strict than it sounds. Cluster-based splitting would be a more demanding test.
- Saved models are trained on the training split of the first seed only; for deployment, refit the selected model on all data.
- Models and caches depend on library versions (`models/metadata.json` records them). After upgrading scikit-learn or RDKit, rerun `make clean clean-features train`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Dataset not found at ...` | Put the CSV at `data/raw/REAL_CycPeptMPDB.csv` |
| `Model checkpoint not found` | Run `make train` |
| `Feature version mismatch` | Retrain with `make train` |
| Warning about scikit-learn version mismatch | Retrain in the current environment |
| `ModuleNotFoundError: cycpep_ml` | Run `make requirements` (editable install) and run commands from the repo root |
| Stale results after editing `features.py` | `make clean-features` |

## Project Organization

```
├── LICENSE            <- Open-source license
├── Makefile           <- Convenience commands (`make train`, `make app`, `make predict`, ...)
├── README.md          <- The top-level README
├── app.py             <- Streamlit user interface
├── data
│   ├── external       <- Data from third party sources
│   ├── interim        <- Intermediate data that has been transformed
│   ├── processed      <- Cached feature matrices
│   └── raw            <- The original, immutable data dump (REAL_CycPeptMPDB.csv)
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained pipelines (*.pkl) and metadata.json
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Package metadata, dependencies, and ruff configuration
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis (cv_results.csv, HTML, PDF, ...)
│   └── figures        <- Generated graphics and figures to be used in reporting
│
└── cycpep_ml          <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes cycpep_ml a Python module
    ├── config.py               <- Paths and constants (resolved from the repo root)
    ├── dataset.py              <- Loading, cleaning, de-duplication, scaffold/random splits
    ├── features.py             <- Fingerprints, descriptors, and the preprocessing pipeline
    │
    ├── modeling
    │   ├── __init__.py
    │   ├── predict.py          <- Inference with trained models
    │   └── train.py            <- Tuning, evaluation, and saving of models
    │
    └── plots.py                <- Code to create visualizations
```

--------
