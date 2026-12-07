#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = cycloperm
PYTHON_VERSION = 3.13
PYTHON_INTERPRETER = python

# Overridable on the command line, e.g.  make train SEEDS="1 2 3" N_ITER=30
SEEDS ?= 42 43 44
SPLIT ?= scaffold
N_ITER ?= 20
CV_FOLDS ?= 5

TRAIN_MODULE = cycloperm.modeling.train
# Models evaluated by `make classify` and offered (with confidence) in the app
CLASSIFY_MODELS ?= dummy_mean ridge_regression random_forest svm gcn dmpnn dmpnn_desc
# Packages pinned into requirements.txt for free hosting (see `make deploy-requirements`)
DEPLOY_PACKAGES ?= torch scikit-learn numpy pandas scipy joblib rdkit streamlit

#################################################################################
# COMMANDS                                                                      #
#################################################################################

## Install Python dependencies and package in editable mode
.PHONY: requirements
requirements:
	$(PYTHON_INTERPRETER) -m pip install --upgrade pip
	$(PYTHON_INTERPRETER) -m pip install -e ".[dev]"

## Train and evaluate all baselines (tuned, multi-seed; override SEEDS, SPLIT, N_ITER, CV_FOLDS)
.PHONY: train
train:
	$(PYTHON_INTERPRETER) -m $(TRAIN_MODULE) --seeds $(SEEDS) --split $(SPLIT) --n-iter $(N_ITER) --cv-folds $(CV_FOLDS)

## Quick smoke test of the training pipeline (1 seed, 5 search candidates, nothing saved)
.PHONY: train-quick
train-quick:
	$(PYTHON_INTERPRETER) -m $(TRAIN_MODULE) --seeds 42 --n-iter 5 --epochs 2 --no-save

## Same as train but with a random split, for comparison with the scaffold split (nothing saved)
.PHONY: train-random
train-random:
	$(PYTHON_INTERPRETER) -m $(TRAIN_MODULE) --seeds $(SEEDS) --split random --n-iter $(N_ITER) --cv-folds $(CV_FOLDS) --no-save

## Predict permeability for one molecule: make predict SMILES="<smiles>"
.PHONY: predict
predict:
	@test -n "$$SMILES" || { echo "Usage: make predict SMILES=\"<smiles>\""; exit 1; }
	@$(PYTHON_INTERPRETER) -c "import os; from cycloperm.modeling.predict import predict_permeability as p; print(p(os.environ['SMILES']))"

## Launch the interactive Streamlit web UI
.PHONY: app
app:
	streamlit run app.py

## Binary classification (permeable if log PAMPA >= -6), confusion matrices and confidence calibration, from the SAVED weights (no retraining)
.PHONY: classify
classify:
	$(PYTHON_INTERPRETER) -m cycloperm.modeling.classify --models $(CLASSIFY_MODELS)

## Write MODEL_CARD.md from the saved results (run `make classify` first)
.PHONY: model-card
model-card:
	$(PYTHON_INTERPRETER) -m cycloperm.modeling.model_card

## Write requirements.txt for free hosting: CPU-only PyTorch, versions pinned to THIS environment (the one that trained the weights)
.PHONY: deploy-requirements
deploy-requirements:
	@$(PYTHON_INTERPRETER) -c "import sys; from importlib.metadata import version as v; open('requirements.txt','w').write('--extra-index-url https://download.pytorch.org/whl/cpu\n'+''.join(f'{p}=={v(p).split(chr(43))[0]}\n' for p in sys.argv[1:]))" $(DEPLOY_PACKAGES)
	@echo "Wrote requirements.txt:" && cat requirements.txt

## Delete compiled Python files, trained models, metadata and result tables (WARNING: deletes your trained weights)
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -f models/*.pkl models/metadata.json reports/cv_results.csv

## Delete the cached feature matrices (slow to recompute; also needed after changing features.py)
.PHONY: clean-features
clean-features:
	rm -f data/processed/features_*.npy

## Lint using ruff (use `make format` to do formatting)
.PHONY: lint
lint:
	ruff format --check
	ruff check

## Format source code with ruff
.PHONY: format
format:
	ruff check --fix
	ruff format

## Set up Python interpreter environment (Conda)
.PHONY: create_environment
create_environment:
	conda create --name $(PROJECT_NAME) python=$(PYTHON_VERSION) pip -y
	@echo ">>> conda env created with pip. Activate with:\nconda activate $(PROJECT_NAME)"

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

## Show this help
.PHONY: help
help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
