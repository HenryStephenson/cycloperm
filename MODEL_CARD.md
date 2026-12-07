# Model Card: CycloPerm cyclic-peptide permeability models

> **Course prototype for research and educational purposes only. Not a medical device. Not for clinical use.**

*Generated 2026-12-07 by `cycloperm/modeling/model_card.py` from the repository's own result files. Best model selected on validation RMSE during training: `hist_gradient_boosting`.*

This card covers three models trained on the same data and split: `svm`, `dmpnn` and `dmpnn_desc`.

## 1. Intended use

- **Task:** predict log10 PAMPA permeability of a cyclic peptide from its structure (SMILES), and report whether it is likely *permeable* (log PAMPA ≥ -6) or *not permeable* (< -6), with an uncertainty estimate.
- **Intended users / uses:** students and researchers exploring in-silico prioritisation of cyclic peptides; teaching about ML evaluation and uncertainty. Predictions are hypotheses to be tested, not measurements.
- **Out of scope:** any clinical or patient-facing decision; dosing, safety, toxicity or bioavailability claims; regulatory use; replacing an experimental PAMPA assay; predicting cell-based (Caco-2) permeability or in-vivo absorption.

## 2. Populations (molecule classes) on which it should NOT be used

- Anything that is not a cyclic peptide: linear peptides, proteins/antibodies, ordinary small molecules, PROTACs, metal complexes, polymers.
- Peptides outside the training size range (24 to 127 heavy atoms; median 61).
- Molecules with elements outside the featuriser's list (C, N, O, S, F, Cl, Br, I, P, B, Si, Se); these map to an 'other' category.
- Chemistry far from the training set. The app shows a nearest-neighbour similarity warning when the reference set is present.
- **No human or patient data were used, and the models make no statements about people.**

## 3. Data

- **Source:** CycPeptMPDB (database of cyclic-peptide membrane permeability), file `data/raw/REAL_CycPeptMPDB.csv`, target column `PAMPA`. **TODO:** add the exact citation and licence the database's custodians request.
- **Cleaning (automatic, logged):** rows with a missing/non-numeric target or invalid SMILES dropped; SMILES canonicalised; replicate measurements of one molecule averaged. 
- **Resulting dataset:** 7227 unique molecules; log PAMPA range -10.00 to -3.90 (mean -5.91, SD 1.12); 66.5 % are ≥ -6.
- **Training data:** randomised scaffold split (80/10/10), seed 42: **5782** training molecules (the GNNs additionally hold out 10 % of these for early stopping).
- **Validation data:** 723 molecules. Used to select between models and to fit the confidence tools. No weights were changed using them.
- **Evaluation (test) data:** 722 held-out molecules with scaffolds not seen in training. Used for reporting only.

## 4. How the confidence estimates work

Both are fitted on the validation split (no retraining) and evaluated on the test split:

1. **Split-conformal prediction interval** (Vovk et al. 2005; Lei et al., *JASA* 2018): prediction ± q, with q the ceil((n+1)(1−α))/n quantile of absolute validation residuals. Under exchangeability it contains the true value with probability ≥ 1−α (a marginal guarantee). If the whole interval lies on one side of the cutoff the call is *confident*; if it straddles the cutoff the call is *uncertain*.
2. **Platt scaling** (Platt 1999): logistic regression of the true binary label on the predicted value gives a calibrated P(permeable). Checked with Brier score, expected calibration error and a reliability diagram (`reports/figures/reliability_diagram.png`).
3. **Applicability domain** (app only): nearest-neighbour Tanimoto similarity to the reference set, as a warning for extrapolation.

Limits: the interval has constant width, the guarantee is on average rather than per molecule, and it assumes a new molecule resembles the held-out-scaffold molecules used to calibrate.

## 5. Models

### `svm`: Support-vector regression (RBF kernel) on fingerprints + descriptors

- **Inputs:** Morgan *count* fingerprints (radius 2, 2048 bits, rare bits removed) + all RDKit 2D descriptors.
- **Model:** scikit-learn epsilon-SVR, RBF kernel; standardised target.
- **Preprocessing (fit on training data only):** median imputation, signed-log compression, constant removal, standardisation, clipping to ±5 SD.
- **Hyperparameters (random search with scaffold-grouped cross-validation inside the training set):** C=3.7521, epsilon=0.2000, gamma=scale.
- **Weights:** `models/svm_model.pkl` (whole pipeline: preprocessing + model).

**Regression, test split (multi-seed):** RMSE 0.762 ± 0.078, MAE 0.410 ± 0.028, R² 0.460 ± 0.053, Spearman ρ 0.795 ± 0.027 (mean ± SD over 3 seeds; each seed is a different scaffold split)

**Binary call at cutoff -6, test split of seed 42 (n = 722, 66.9% permeable; 95 % bootstrap CIs):**

| Metric | Value |
|---|---|
| Sensitivity (recall of permeable) | 0.894 [0.866, 0.920] |
| Specificity | 0.690 [0.640, 0.746] |
| Precision (PPV) | 0.854 [0.824, 0.883] |
| Accuracy | 0.827 [0.801, 0.852] |
| Matthews corr. coef. | 0.601 [0.543, 0.658] |
| AUROC | 0.897 [0.874, 0.919] |
| AUPRC (baseline = prevalence 0.67) | 0.945 [0.930, 0.959] |
| Confusion matrix (TN / FP / FN / TP) | 165 / 74 / 51 / 432 |
| Brier score (calibrated P(permeable)); prevalence-only reference | 0.121; 0.222 |
| Expected calibration error | 0.035 |

**Confidence check (90 % conformal interval, test split):** empirical coverage 0.921 (target 0.90; ±0.03 is ordinary sampling noise at this test size), half-width ±0.88 log units; 21% of molecules received a confident call, with accuracy 0.987 on those versus 0.784 on the rest.


### `dmpnn`: Directed message-passing neural network (D-MPNN), graph only

- **Inputs:** molecular graph (atom features: element, degree, charge, H count, hybridisation, chirality tag, CIP R/S, aromatic, ring, macrocycle flag; bond features: type, conjugation, ring, stereo).
- **Model:** D-MPNN (Yang et al., *J. Chem. Inf. Model.* 2019, 59, 3370) with directed-bond messages; readout = mean + scaled-sum pooling over atoms, then an MLP.
- **Training settings (fixed, not searched):** arch=dmpnn, hidden=256, depth=3, dropout=0.1, lr=0.001, weight_decay=1e-05, batch_size=64, epochs=60, patience=12, val_frac=0.1. Adam, ReduceLROnPlateau; early stopping on a scaffold-grouped 10 % slice held out *from the training split* (so validation and test were never used for fitting).
- **Early-stopping result:** best epoch 36, held-out-slice RMSE 0.742.
- **Weights:** `models/dmpnn_model.pkl` (PyTorch module + target scaling, pickled with joblib).

**Regression, test split (multi-seed):** RMSE 0.766 ± 0.061, MAE 0.463 ± 0.030, R² 0.454 ± 0.027, Spearman ρ 0.768 ± 0.009 (mean ± SD over 3 seeds; each seed is a different scaffold split)

**Binary call at cutoff -6, test split of seed 42 (n = 722, 66.9% permeable; 95 % bootstrap CIs):**

| Metric | Value |
|---|---|
| Sensitivity (recall of permeable) | 0.851 [0.821, 0.880] |
| Specificity | 0.749 [0.697, 0.805] |
| Precision (PPV) | 0.873 [0.843, 0.902] |
| Accuracy | 0.817 [0.788, 0.845] |
| Matthews corr. coef. | 0.593 [0.530, 0.656] |
| AUROC | 0.875 [0.848, 0.899] |
| AUPRC (baseline = prevalence 0.67) | 0.935 [0.916, 0.951] |
| Confusion matrix (TN / FP / FN / TP) | 179 / 60 / 72 / 411 |
| Brier score (calibrated P(permeable)); prevalence-only reference | 0.136; 0.222 |
| Expected calibration error | 0.045 |

**Confidence check (90 % conformal interval, test split):** empirical coverage 0.929 (target 0.90; ±0.03 is ordinary sampling noise at this test size), half-width ±1.02 log units; 17% of molecules received a confident call, with accuracy 0.959 on those versus 0.788 on the rest.


### `dmpnn_desc`: D-MPNN + normalised RDKit descriptors (graph + physicochemical hybrid)

- **Inputs:** molecular graph (atom features: element, degree, charge, H count, hybridisation, chirality tag, CIP R/S, aromatic, ring, macrocycle flag; bond features: type, conjugation, ring, stereo). Plus RDKit descriptors.
- **Model:** D-MPNN (Yang et al., *J. Chem. Inf. Model.* 2019, 59, 3370) with directed-bond messages; readout = mean + scaled-sum pooling over atoms, then an MLP. The normalised RDKit descriptors (scaling fit on the model's own training rows) are concatenated to the pooled graph vector before the final MLP.
- **Training settings (fixed, not searched):** arch=dmpnn, hidden=256, depth=3, dropout=0.1, lr=0.001, weight_decay=1e-05, batch_size=64, epochs=60, patience=12, val_frac=0.1. Adam, ReduceLROnPlateau; early stopping on a scaffold-grouped 10 % slice held out *from the training split* (so validation and test were never used for fitting).
- **Early-stopping result:** best epoch 55, held-out-slice RMSE 0.769.
- **Weights:** `models/dmpnn_desc_model.pkl` (PyTorch module + target scaling, pickled with joblib).

**Regression, test split (multi-seed):** RMSE 0.766 ± 0.070, MAE 0.458 ± 0.031, R² 0.454 ± 0.041, Spearman ρ 0.766 ± 0.024 (mean ± SD over 3 seeds; each seed is a different scaffold split)

**Binary call at cutoff -6, test split of seed 42 (n = 722, 66.9% permeable; 95 % bootstrap CIs):**

| Metric | Value |
|---|---|
| Sensitivity (recall of permeable) | 0.828 [0.796, 0.861] |
| Specificity | 0.787 [0.735, 0.837] |
| Precision (PPV) | 0.887 [0.857, 0.914] |
| Accuracy | 0.814 [0.787, 0.839] |
| Matthews corr. coef. | 0.597 [0.536, 0.653] |
| AUROC | 0.883 [0.858, 0.907] |
| AUPRC (baseline = prevalence 0.67) | 0.938 [0.920, 0.952] |
| Confusion matrix (TN / FP / FN / TP) | 188 / 51 / 83 / 400 |
| Brier score (calibrated P(permeable)); prevalence-only reference | 0.130; 0.222 |
| Expected calibration error | 0.042 |

**Confidence check (90 % conformal interval, test split):** empirical coverage 0.925 (target 0.90; ±0.03 is ordinary sampling noise at this test size), half-width ±0.95 log units; 21% of molecules received a confident call, with accuracy 0.967 on those versus 0.774 on the rest.


## 6. Known limitations

- **PAMPA is an artificial-membrane assay.** It does not capture active transport, efflux, metabolism or cellular uptake.
- **Heterogeneous labels:** the database pools measurements from many publications and labs; assay conditions differ and replicates were averaged, which adds noise that no model can remove.
- **Floor effect:** 3.7 % of molecules sit exactly at the lowest value (-10.0), consistent with a reporting limit; true values there are probably lower or censored.
- **Scaffold split is less strict than it sounds:** Murcko scaffolds of large macrocycles are nearly unique, so test molecules can still be chemically close to training molecules. Cluster-based splitting would be harder.
- **Weights were fit on the training split of one seed (about 80 % of the data), not refit on all data.**
- **Calibration set = validation split,** which was also used to choose between models; this makes the selected model's calibration slightly optimistic. Coverage on the untouched test split is reported separately.
- **Class balance:** about 67 % of molecules are permeable at this cutoff; compare sensitivity and specificity, not accuracy alone. The cutoff is a convention, not a biological boundary; molecules near it are inherently hard to call.
- **Stereochemistry and non-natural residues** are encoded only through the feature sets described above and were not validated separately.
- Models and caches depend on library versions (trained with Python 3.13.18, scikit-learn 1.9.1, RDKit 2026.09.3, torch 2.15.0).

## 7. Ethical considerations

No patient data or personal health information were used. The data are published laboratory measurements. The main risk is over-trust in a numeric output, which is why the tool shows uncertainty, flags extrapolation and carries the prototype notice above. Do not use it to justify safety, efficacy or clinical decisions.

## 8. Reproduce

```bash
make train          # tunes + evaluates all models, saves weights
make classify       # binary classification, confusion matrices, confidence calibration (uses saved weights)
make model-card     # regenerates this file
```

**TODO (human):** authors/contact, dataset citation + licence, and the URL of the deployed app.
