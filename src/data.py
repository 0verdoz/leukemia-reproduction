"""Load and describe the Abbasi et al. (2024) merged.csv (ICGC ALL-US).

The data file is NOT in this repo. Get it from the authors' repository:

    git clone https://github.com/EZubedi/Mutli-omics-integration-for-Leukemia-Prediction

then pass --data <path>/merged.csv. The default --data points at a local
clone of the authors' repo.

What the file is (verified against the file itself, 2026-12-01):
- 1,267 rows x 31 columns. One row per donor.
- Every donor is ICD-10 C91.0 acute lymphoblastic leukaemia
  (donor_diagnosis_icd10 has a single value). There are NO healthy controls.
- Target: column 18 (0-indexed) = tumour_confirmed, 729 ones / 538 zeros.
  The paper never names its target; the code uses data[:, 18].
- Features: columns 0:17 in the original code's slicing (x = data[:, 0:17]),
  i.e. the first 17 columns. Column 17 (specimen_storage_other) is a
  constant (1 for all 1,267 rows) and was dropped by the original code.
- ZERO missing values in any column, so the paper's KNN imputation is a
  no-op on this file (it is still run, to show that it changes nothing).
"""

import argparse

import pandas as pd

DEFAULT_DATA = "/home/hatch/workspace/github/ezubedi-leukemia-source/merged.csv"

N_ROWS = 1267
N_COLS = 31
FEATURE_COLS = list(range(17))  # cols 0..16, as in the original code
TARGET_COL = 18  # tumour_confirmed


def load(path=DEFAULT_DATA):
    """Return (X, y, feature_names, df) with X = first 17 cols, y = col 18."""
    df = pd.read_csv(path)
    assert df.shape == (N_ROWS, N_COLS), f"unexpected shape {df.shape}"
    X = df.iloc[:, FEATURE_COLS].to_numpy(dtype=float)
    y = df.iloc[:, TARGET_COL].to_numpy(dtype=int)
    assert set(y.tolist()) <= {0, 1}, "target is not binary 0/1"
    return X, y, list(df.columns[FEATURE_COLS]), df


def describe(df):
    """Print the facts about the data that the reproduction relies on."""
    print(f"rows: {len(df)}  columns: {len(df.columns)}")
    print(f"target tumour_confirmed: 1s = {int((df['tumour_confirmed'] == 1).sum())}, "
          f"0s = {int((df['tumour_confirmed'] == 0).sum())}")
    print(f"donor_diagnosis_icd10 unique values: "
          f"{df['donor_diagnosis_icd10'].unique().tolist()} (all C91.0 ALL)")
    print(f"missing values, total: {int(df.isna().sum().sum())}")
    consts = [c for c in df.columns if df[c].nunique() == 1]
    print(f"constant columns (no information): {consts}")
    print(f"majority-class baseline accuracy (always predict 1): "
          f"{(df['tumour_confirmed'] == 1).mean():.4f}")


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=DEFAULT_DATA,
                   help="path to the authors' merged.csv")
    p.add_argument("--out", default="results",
                   help="directory to write metrics JSON into")
    return p
