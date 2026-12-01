# Reproduction report: Abbasi et al. (2024), Heliyon 10(3):e25369

**Verdict in one paragraph.** The paper's headline numbers are roughly in
the right ballpark for most models, but the paper does not do what it says
it does. It does not predict leukaemia — every one of the 1,267 donors
already has it, and there are no healthy controls. Its models predict
`tumour_confirmed`, a specimen field the paper never names. Its "10,095
samples" is the three input files' rows added together (and the sum is
10,094, not 10,095). Its "100% accuracy" claims are false: no honest run
of the same models on the same data reaches 100%. Its Naive Bayes result
(73%) contradicts its own confusion matrix (230/254 = 90.6%) and every
honest rerun (95–96%). Its SMOTE sizes (1,690 total, 1,436 train) cannot
be reproduced from the data. And the published code cannot run as-is: one
file has a syntax error, the other trains and evaluates on the same data
and would crash on the RNN sections. The high accuracies are real, but
they come from a single near-proxy feature (`specimen_donor_treatment_type`,
r = 0.916 with the target), not from multi-omics insight.

All numbers below are measured by the code in `src/` on held-out test
sets. The paper's numbers are quoted only as *claims*, clearly labelled.

## 1. What was reproduced

- **Data:** `merged.csv` from the authors' repo (ICGC ALL-US), 1,267 rows
  x 31 columns. Every donor is ICD-10 C91.0 acute lymphoblastic
  leukaemia (verified in `donor.tsv`: `donor_diagnosis_icd10` = `C91.0`
  for all 1,267 donors). Zero healthy controls.
- **Target:** column 18 (0-indexed) = `tumour_confirmed`: 729 ones,
  538 zeros. The paper never names it; the code uses `data[:, 18]`.
- **Features:** columns 0:17 (17 features), as in the original code
  (`x = data[:, 0:17]`). Column 17 (`specimen_storage_other`) is a
  constant (1 for all rows) and was dropped by the original code.
- **Environment:** Python 3.12, scikit-learn 1.9.1, imbalanced-learn
  0.14.2, tensorflow-cpu 2.22.0. Seeds fixed at 42. See `requirements.txt`.
- **Protocols** (`src/train_ml.py`):
  - **P1 "paper-stated":** SMOTE the whole dataset, then split 85/15 —
    the order Section 3.2 describes. Deliberately leaky (see §4.3).
  - **P2 "code-order":** split 80/20 first (`random_state=42`, no
    stratify, exactly as `ML.py`), SMOTE the training set only. Run
    with the correlation selection and with all 17 features (P2b).
  - **P3 "clean":** stratified 80/20 split, no SMOTE,
    `class_weight='balanced'` (balanced sample weights for GB / NB,
    which have no `class_weight` parameter). Run with the selection
    and with all 17 features (P3b).
- **Deep learning** (`src/train_dl.py`): 633 / 317 / 317 train / val /
  test split, no SMOTE, MinMaxScaler fit on train only. Clean FNN
  (12-8-1, sigmoid output, BCE, early stopping) and clean RNN (4x50,
  dropout 0.2, sigmoid output, BCE, early stopping), plus the paper's
  literal output/loss combinations, plus one deliberately invalid
  leakage demo (fit and evaluated on the full data, as `deep.py` does).

## 2. ML results: claimed vs measured (accuracy, %)

Paper Table 5, "balanced" column, vs this reproduction (test n = 254
for P2/P3, n = 219 for P1). Full precision/recall/F1/ROC-AUC and
confusion matrices: `results/ml_metrics.json`.

| Model | Paper Table 5 (balanced) | P1 paper-stated (leaky) | P2 code-order | P3 clean |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 96 | 96.4 | 97.2 | 97.6 |
| Random Forest | 96 | 95.9 | 95.7 | 98.0 |
| Decision Tree | 97 | 95.4 | 95.7 | 96.5 |
| Gradient Boosting | 97 | 96.4 | 97.2 | 97.2 |
| Naive Bayes | 73 | 95.9 | 96.1 | 95.3 |

With all 17 features instead of the 9 selected (P3b, clean): LR 98.0,
DT 99.2, GB 98.4, RF 98.4, NB 95.7. Majority-class baseline (always
predict 1): 57.5% on the full data.

Reading it:

- **Four of the five models land within ~2 points of the paper's
  balanced numbers in every honest protocol.** The paper's ML numbers
  are roughly right for LR / RF / DT / GB. That is the boring part.
- **Naive Bayes does not reproduce at all.** The paper says 73%
  accuracy (precision 68, recall 62, F1 65). Every honest run here
  gives NB 95–96%. And the paper's own NB confusion matrix (Fig. 10B)
  shows 230/254 correct = 90.6%, not 73% (73% of 254 would be ~185
  correct). Three different numbers for the same model.
- **The "100% accuracy on imbalanced data" column is false.** Table 5
  claims 100% for LR, RF, DT and GB on the imbalanced data. The best
  honest accuracy anywhere in this reproduction is a single decision
  tree at 99.2% (252/254, P3b). Nothing reaches 100%.
- **Table 5's own F1 values are arithmetically impossible** (imbalanced
  column): RF precision 100 / recall 100 would give F1 100, not 95;
  NB precision 98 / recall 100 would give F1 ~99, not 73; GB precision
  100 / recall 98 would give F1 ~99, not 100.

## 3. DL results: claimed vs measured (accuracy, %)

Paper Table 6 vs this reproduction (test n = 317). Full metrics:
`results/dl_metrics.json`.

| Model (as labelled in the paper) | Paper Table 6 | Measured here |
| --- | ---: | ---: |
| FNN, relu, MSE | 97 | 97.8 (relu output, MSE) |
| FNN, relu, BCE | 97 | 97.2 (relu output, BCE) |
| FNN, softmax, MSE | 57 | 57.4 (softmax output, MSE) |
| FNN, softmax, BCE | 59 | 57.4 (softmax output, BCE) |
| RNN, relu, MSE | 95 | 97.8 (linear output, MSE, 100 epochs) |
| RNN, relu, BCE | 96 | 95.6 (linear output, BCE, 200 epochs) |
| RNN, softmax, MSE | 96 | no such model in the code (see §4.5) |
| RNN, softmax, BCE | 98 | no such model in the code (see §4.5) |

Clean versions (sigmoid output, BCE, early stopping): **FNN 97.5%
(ROC-AUC 0.998), RNN 97.5% (ROC-AUC 0.998)** — tied. The paper's
"RNN outperforms FNN" (98% vs 97%) does not hold up when both are run
cleanly.

Reading it:

- **The FNN numbers reproduce, including the bug.** `Dense(1,
  activation='softmax')` always outputs 1.0 (softmax over a single
  logit), so it predicts class 1 for every sample: accuracy exactly
  the majority rate, 57.4% on this test split, ROC-AUC 0.50, recall 1.0
  for class 1 and 0.0 for class 0. The paper's own Table 6 reports 57%
  and 59% for those two cells — the paper's numbers are consistent
  with its own bug, not with learning. Keras itself warns about this
  when the code runs.
- **The RNN numbers cannot have come from the published code.** The
  RNN sections feed 2D input `(633, 17)` to a `SimpleRNN` layer that
  requires 3D input; the code never reshapes it, so it raises a
  `ValueError` at the first `fit`. The closest literal runs (linear
  output, as written) give 97.8% (MSE) and 95.6% (BCE) — the same
  ballpark as the paper, but not its numbers, and the headline "RNN
  98%" (softmax BCE) has no corresponding model in the code at all:
  the RNN output layer is `Dense(1)` with no activation in every
  variant.
- **Leakage demo (INVALID, shown only to demonstrate the mechanism):**
  the clean FNN fit and evaluated on the full data scores 98.0%,
  vs 97.5% on the held-out test. The inflation from
  train-on-test leakage is real but small here, because the task is
  nearly trivially solvable (see §5). The paper's high numbers do not
  need leakage to be explained; they need the proxy feature.

## 4. What the paper got wrong

### 4.1 It does not predict leukaemia
All 1,267 donors have acute lymphoblastic leukaemia (ICD-10 C91.0).
There is not one healthy control in the data, so a leukaemia yes/no
classifier cannot be trained or evaluated from it. The models predict
`tumour_confirmed` — whether a specimen's tumour status was confirmed
— a field the paper never names anywhere in its text. The abstract,
title and conclusions all say "leukemia prediction".

### 4.2 "10,095 samples"
Section 3.3 and the comparison table claim 10,095 samples "after
selecting the most relevant features". The three input files have
1,267 + 5,983 + 2,844 = **10,094** rows — and rows are not samples:
the same 1,267 donors appear across the three files. The real number
of patients is 1,267. The count is wrong by one and wrong in kind.

### 4.3 SMOTE sizes that do not reproduce
Section 3.2: SMOTE "balanced the dataset sized to 1690 out of which
1436 samples (85%) were assigned to training and 254 samples (15%)
were assigned to testing". Measured: standard SMOTE balancing the full
dataset gives 729 + 729 = **1,458** rows; SMOTE on the 80/20 training
split (as the code does) gives **1,146** training rows. No standard
application of SMOTE to this data gives 1,690 or 1,436. Also, the
paper's stated order — SMOTE first, split second — is leakage:
synthetic test points are interpolations of training points. The code
does the opposite order (split, then SMOTE on train only), so the paper
and its code disagree with each other as well as with the numbers.

### 4.4 The "100%" and Naive Bayes numbers
See §2. Four models at 100% accuracy on imbalanced data; no honest run
reaches 100%. NB at 73% in Table 5, 90.6% in its own confusion matrix,
95–96% in every honest rerun. Table 5's F1 values contradict its own
precision/recall values. The ROC paragraph disagrees with Table 5 too:
DT 98% vs 97%, LR 97% vs 96%, NB 71% vs 73%.

### 4.5 Deep learning: numbers without a runnable model
See §3. The RNN code cannot run (2D input to a 3D layer). The "softmax"
RNN variants do not exist in the code (linear output layer throughout).
The paper claims "early halting criteria" were used; `deep.py` contains
no early stopping. The FNN "softmax" 57%/59% cells are the majority
baseline produced by a single-unit softmax that always outputs 1.0.

### 4.6 "3-omics"
The three inputs (donor, specimen, simple somatic mutation) are three
tables from a single ICGC genomics project. There is no proteomics,
transcriptomics or metabolomics data anywhere in it. The literature
review leans on breast-cancer multi-omics work (SALMON, TCGA Breast)
as motivation.

### 4.7 Preprocessing claims that do not match the data
Section 3.2 says features with a missing score "more than 50% and less
than 20% were excluded" and only features "more than 20% and less than
50%" missing were included — a self-contradictory sentence. In fact
`merged.csv` has **zero** missing values in any column, so the KNN
imputation the paper describes is a no-op. Table 3 says the Donor file
has 10 features; `merged.csv` carries 11 donor columns.

### 4.8 Feature selection that selects nothing
The paper says the best features were chosen by correlation
coefficient. `feature_selection.py` only plots heatmaps; it never drops
a feature, so the models use all 17. The stated rule ("consider the
positive values") is also unstable: it keeps 9 features on the full
data but 12 on the stratified training split, because several features
have correlations near zero that flip sign between splits. And the rule
drops `specimen_type` (r = −0.555, the second-strongest signal) while
keeping near-zero features, purely because its correlation is negative.

## 5. Why the accuracy is high anyway: one near-proxy feature

`specimen_donor_treatment_type` correlates **r = 0.916** with the
target. It nearly determines `tumour_confirmed` on its own. That is
why every model, honest or not, scores 95–99%: the task is nearly
trivially solvable from one field. Clinically this is unsurprising —
whether a tumour was confirmed tracks whether the patient received
tumour treatment. It says nothing about leukaemia prediction and
nothing about multi-omics. Any model trained on this data is mostly
rediscovering that one field. (Full per-feature correlations are in
`src/train_ml.py` output; the two strongest are
`specimen_donor_treatment_type` +0.916 and `specimen_type` −0.555;
everything else is |r| < 0.08, and two features are constant.)

## 6. What the code got wrong

### ML.py
- **Syntax error:** `def fun(y_pred)` is missing its colon, so the file
  cannot run as-is.
- **Scales the target:** `StandardScaler().fit_transform(data)` is
  applied to the whole dataframe *including* the target column — then
  the scaled data is never used for the models (`x` comes from the raw
  `data`), so the scaling is pure theatre.
- **No stratification** in `train_test_split` (`stratify=None`).
- **ROC-AUC computed on hard predictions**
  (`roc_auc_score(y_test, model.predict(X_test))`) — AUC on binary
  predictions is just balanced accuracy, not a ROC curve.
- **`fun()` regex hack:** predictions are parsed back out of their
  string form with a regular expression instead of being used directly.
- Dead code: `StratifiedKFold(n_splits=10)` created but never used;
  `LinearSVC` and `LinearRegression` imported but never used.

### deep.py
- **Absolute Windows path:** `pd.read_csv('C:/python39/Multi-omic/ML
  Technique/merged.csv')` — cannot run on any other machine.
- **Trains and evaluates on the same data:** every variant starts with
  `model.fit(X, Y, ...)` then `model.evaluate(X, Y)` on the full data,
  and only afterwards fits on the training split — so the reported test
  accuracy comes from a model that has already seen the test data.
- **The model is fit three times in a row** on the same object (full
  data, then train, then train again with validation), and the
  confusion matrix uses predictions from the second fit while the
  reported accuracy comes after the third.
- **`Dense(1, activation='relu')` as a classifier output** is
  regression, not classification; **`Dense(1, activation='softmax')`
  always outputs 1.0.**
- **The RNN would crash:** 2D input to `SimpleRNN` layers that require
  3D input; the code never reshapes. The RNN output layer is `Dense(1)`
  with no activation in all four variants, so the "softmax RNN" cells
  in Table 6 have no corresponding model.
- **No early stopping** despite the paper claiming "early halting
  criteria"; batch size 10 in two FNN variants vs 32 claimed.

### pre-processing.py
- Absolute Windows paths (`C:/python39/...`); reads files that do not
  exist in the repo (`donor1_encoded.csv`, `complied_donor.csv`, ...);
  references columns that do not exist in the files
  (`verification_status`, `consequence_type`, `cds_mutation`);
  lists an `exp_array` file that does not exist; one-hot encodes
  columns and then concatenates the one-hots *with the original
  columns*; `LabelEncoder` instantiated but unused. This script cannot
  produce `merged.csv` as written — the merged file's provenance is
  undocumented.

## 7. Limitations of this reproduction

- One seed (42) throughout; no multi-seed averaging. The headline
  accuracies move by ~1 point across protocols, so treat the second
  decimal as noise.
- Default model hyperparameters, as in the original code. No tuning
  was attempted — the point is to check the paper's claims, not to
  maximise accuracy.
- The paper's exact split for ML is unrecoverable (its SMOTE sizes do
  not reproduce), so P1 reproduces its *stated procedure*, not its
  exact data. P2 reproduces the code's split exactly
  (`random_state=42`, 80/20, unstratified).
- The DL split in the paper has no `random_state`, so the exact
  633/317/317 partition is unrecoverable; the sizes match.
- `tumour_confirmed` is taken as given from `merged.csv`. How the
  authors merged the three ICGC files (donor 1,267 rows, specimen
  2,844 rows, mutation 5,983 rows) into 1,267 rows is not documented
  in the repo, and the merged file's per-row provenance cannot be
  checked from the repo alone.

## 8. How to reproduce

```bash
git clone https://github.com/EZubedi/Mutli-omics-integration-for-Leukemia-Prediction /tmp/abbasi
python3 -m venv venv && venv/bin/pip install -r requirements.txt
venv/bin/python -m src.train_ml --data /tmp/abbasi/merged.csv
venv/bin/python -m src.train_dl --data /tmp/abbasi/merged.csv
```

Outputs land in `results/ml_metrics.json` and
`results/dl_metrics.json`. The authors' data file is not in this repo
and is never copied into it; the scripts read it from wherever you
point `--data`.
