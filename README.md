# A clean reproduction of Abbasi et al. (2024)
## A machine learning and deep learning-based integrated multi-omits technique for Leukemia prediction.

NOTE: THIS IS NOT a leukemia predictor


## Before anything: What is termed as omics and multi-omics??

**Omics** is the study of the individual biological molecular
phenotypes - one layer of the body's molecules at a time: the genome
(DNA), the transcriptome (RNA), the proteome (proteins), and so on.

**Multi-omics** is the study of the entire molecular phenotypes as a
whole - all the layers together, instead of one layer on its own.

One analogy I use the most is this:
Think of a farmer. To grow a crop, to plant a seed, he considers
several factors: the sun, water, oxygen, whether the seed is viable,
and others. Now instead of the farmer considering all the factors, he
only pays attention to the sun, which in the long run would not
suffice. That is the reason for the entire multi-omics approach: look
at all the factors together, not just one.

Cancer is what happens when cells stop working together. In a healthy
body, cells work as one system: a cell divides only when it is told
to, stops when it is told to, and dies when it is damaged. A cancer
cell breaks those rules: it grows on its own signals, ignores the
signals that would stop it, and refuses to die when it should. It works
independently, while the process it came from depends on every cell
playing its part.

This paper claims to do exactly that for leukaemia: an integrated
multi-omics technique for leukaemia prediction. The rest of this README
checks that claim against the data the paper actually used.

**Read this first: this repository does not predict leukaemia, and neither
does the paper it reproduces.** Every one of the 1,267 donors in the data
already has acute lymphoblastic leukaemia (ICD-10 C91.0). There are no
healthy controls anywhere in the data, so a leukaemia yes/no classifier
cannot be trained or evaluated from it. What the models in this repo
actually predict - and what the paper's models actually predicted - is
**`tumour_confirmed`**, a specimen field (729 yes / 538 no) that the paper
never names anywhere in its text. It is a flag on the specimen saying
whether it is a confirmed tumour specimen - it is not a diagnosis of
whether the patient has a tumour, because every donor here already has
leukaemia. And the flag is almost decided by two neighbouring specimen
fields that the models also get as inputs (see the Data section), which
is a large part of why the accuracy looks so high. This repo states all
of that up front because the paper does not.

What this repo is: a from-scratch, clean rerun of the machine learning
and deep learning experiments in Abbasi et al. (2024), reporting the real
numbers on held-out test sets, and documenting everything the paper and
its code got wrong. See [REPORT.md](REPORT.md) for the full comparison.

## The paper

Abbasi, E.Y., Deng, Z., Ali, Q., Khan, A., Shaikh, A., Al Reshan, M.S.,
Sulaiman, A., Alshahrani, H. (2024). *A machine learning and deep
learning-based integrated multi-omics technique for leukemia prediction.*
Heliyon 10(3):e25369.

- Full text (free): https://pmc.ncbi.nlm.nih.gov/articles/PMC10862685/
- DOI: https://doi.org/10.1016/j.heliyon.2024.e25369
- Authors' code and data:
  https://github.com/EZubedi/Mutli-omics-integration-for-Leukemia-Prediction
  (note the typo "Mutli" - it is theirs)

Citation (BibTeX):

```bibtex
@article{abbasi2024multiomics,
  title   = {A machine learning and deep learning-based integrated
             multi-omics technique for leukemia prediction},
  author  = {Abbasi, Erum Yousef and Deng, Zhongliang and Ali, Qasim
             and Khan, Adil and Shaikh, Asadullah and Al Reshan,
             Mana Saleh and Sulaiman, Adel and Alshahrani, Hani},
  journal = {Heliyon},
  volume  = {10},
  number  = {3},
  pages   = {e25369},
  year    = {2024},
  doi     = {10.1016/j.heliyon.2024.e25369}
}
```

The paper itself is open access (CC BY 4.0). Its GitHub repository
contains **no licence file**, so the authors' code and data are not
redistributed here. The code in this repo is new, written from scratch;
the data is not included - see "Getting the data" below.

## Data

ICGC ALL-US, as published in the authors' repo: `merged.csv`, 1,267 rows
x 31 columns. Target: column 18 = `tumour_confirmed` (729 ones, 538
zeros). Features: columns 0-17 (17 features). Zero missing values.
Three columns are constant (`donor_diagnosis_icd10` - every donor is
C91.0; `specimen_storage_other`; `chromosome_strand`).

The target sits in the specimen block of the file (columns 11-19), and
it is almost decided by two fields that are themselves features. Every
row with `specimen_donor_treatment_type` = 1 (674 rows) is confirmed,
and every row with `specimen_type` = 1 (235 rows) is not confirmed.
So the models are largely recovering a curation flag from its
neighbouring columns - not learning leukaemia biology.

## Results (measured here, held-out test sets)

Full numbers - accuracy, precision, recall, F1 per class, ROC-AUC,
confusion matrices - in `results/ml_metrics.json` and
`results/dl_metrics.json`.

**Machine learning, clean protocol** (stratified 80/20 split, no SMOTE,
class weights balanced, test n = 254):

| Model | Accuracy | ROC-AUC |
| --- | ---: | ---: |
| Logistic Regression | 97.6% | 0.996 |
| Random Forest | 98.0% | 0.995 |
| Decision Tree | 96.5% | 0.964 |
| Gradient Boosting | 97.2% | 0.996 |
| Naive Bayes | 95.3% | 0.948 |

With all 17 features instead of the 9 selected: LR 98.0%, DT 99.2%,
GB 98.4%, RF 98.4%, NB 95.7%. Majority-class baseline (always predict
"confirmed"): 57.5%.

**Deep learning, clean protocol** (633 / 317 / 317 train / val / test,
test n = 317):

| Model | Accuracy | ROC-AUC |
| --- | ---: | ---: |
| FNN 12-8-1, sigmoid, BCE | 97.5% | 0.998 |
| RNN 4x50 + dropout 0.2, sigmoid, BCE | 97.5% | 0.998 |

The paper's headline claims were GB 97% and RNN 98%. The honest
numbers land in the same ballpark for most models - but the 100%
claims, the Naive Bayes 73%, and the RNN 98% do not reproduce, and the
headline comparison is beside the point: the task is not leukaemia
prediction, and the accuracy comes mostly from one near-proxy feature
(`specimen_donor_treatment_type`, r = 0.916 with the target).

## What the paper got wrong (short version)

Full evidence in [REPORT.md](REPORT.md).

1. **It does not predict leukaemia.** No healthy controls exist in the
   data. The target is `tumour_confirmed`, never named in the paper.
2. **"10,095 samples" is wrong twice.** The three files' rows add up to
   10,094, not 10,095 - and rows are not samples. Real patients: 1,267.
3. **"3-omics" is one genomics project.** Donor + specimen + somatic
   mutation tables from ICGC. No proteomics, transcriptomics or
   metabolomics.
4. **"100% accuracy" is false.** No honest run reaches 100%; the best
   is a single decision tree at 99.2%.
5. **Naive Bayes 73% contradicts the paper itself.** Its own confusion
   matrix says 230/254 = 90.6%; honest reruns give 95-96%. Table 5's
   F1 values also contradict its own precision/recall values, and the
   ROC paragraph disagrees with Table 5 (DT 98% vs 97%, LR 97% vs 96%,
   NB 71% vs 73%).
6. **SMOTE sizes do not reproduce.** The paper claims SMOTE to 1,690
   (1,436 train / 254 test). Honest SMOTE gives 1,458 total, or 1,146
   training rows when applied after the split as the code does. The
   paper's stated order (SMOTE, then split) is also leakage.
7. **The code cannot run as-is.** `ML.py` has a syntax error
   (`def fun(y_pred)` missing its colon) and scales the target in with
   the features. `deep.py` has absolute Windows paths, trains and
   evaluates on the same full data, and its RNN sections would crash
   (2D input to a layer that needs 3D). The single-unit softmax output
   always returns 1.0 - which is exactly what the paper's FNN-softmax
   57%/59% cells show.

## Getting the data

```bash
git clone https://github.com/EZubedi/Mutli-omics-integration-for-Leukemia-Prediction /tmp/abbasi
```

The data file is `merged.csv` in that repo. It stays there - this repo
never copies it in (see the licence note above), and `.gitignore`
excludes `*.csv` / `*.tsv` / `data/`.

## Running the reproduction

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/python -m src.train_ml --data /tmp/abbasi/merged.csv
venv/bin/python -m src.train_dl --data /tmp/abbasi/merged.csv
```

Outputs: `results/ml_metrics.json`, `results/dl_metrics.json`.
`--data` defaults to a local clone at
`~/workspace/github/ezubedi-leukemia-source/merged.csv`.

Tip: TensorFlow's wheel is ~300 MB and pip unpacks wheels in `/tmp`,
which is a 512 MB tmpfs on some machines. If the install fails with
"no space left on device", set `TMPDIR` to a directory with room
first, e.g. `TMPDIR=~/tmp venv/bin/pip install -r requirements.txt`.

## What is in this repo

```
src/
  data.py       load merged.csv; target = col 18, features = cols 0:17
  features.py   correlation-based feature selection (positive r, train only)
  metrics.py    accuracy / precision / recall / F1 / ROC-AUC / confusion matrix
  train_ml.py   ML reproduction: 3 protocols x 5 models (LR, DT, GB, RF, NB)
  train_dl.py   DL reproduction: clean + paper-literal FNN/RNN, leakage demo
results/
  ml_metrics.json
  dl_metrics.json
REPORT.md       full comparison: claimed vs measured, everything wrong
requirements.txt
LICENSE         MIT, for the new code in this repo only
```

## License

The code in this repository is available under the MIT License (see LICENSE). The original Abbasi et al. (2024) data and code are not covered by this license and remain under their original authors' terms.
 The Abbasi et al. (2024) paper itself is published under CC BY 4.0.
