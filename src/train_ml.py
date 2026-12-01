"""Clean ML reproduction of Abbasi et al. (2024), Table 5.

Target: tumour_confirmed (column 18), 729 ones / 538 zeros.
Features: columns 0:17 (17 features), as in the original ML.py
(x = data[:, 0:17], y = data[:, 18]).

Three protocols are run, because the paper and its code disagree with
each other and the clean version differs from both:

P1 "paper-stated": SMOTE the WHOLE dataset first, then split 85/15.
    This is the order the paper's Section 3.2 describes ("balanced the
    dataset sized to 1690 out of which 1436 samples (85%) were assigned
    to training and 254 samples (15%) were assigned to testing").
    It leaks: synthetic test points are interpolations of training
    points, and the feature selector is fit on the full data.
    Honest SMOTE on this data gives 1,458 rows, not 1,690 -- the
    paper's 1,690 / 1,436 figures cannot be reproduced (see REPORT.md).
    Included to show what the paper's stated procedure actually yields.

P2 "code-order": split 80/20 first (random_state=42, no stratify, exactly
    as ML.py does), then SMOTE the TRAINING set only. This is what the
    code actually does once its syntax error is fixed. Run twice: with
    the correlation feature selection and with all 17 features (the
    code never actually applied any selection -- feature_selection.py
    only plots heatmaps).

P3 "clean": stratified 80/20 split, NO SMOTE, class_weight='balanced'
    (or balanced sample weights for GB / NB, which have no class_weight
    parameter). Run twice: with selection and with all 17 features.

Preprocessing is done RIGHT in all three protocols:
- KNN imputation (a no-op here: merged.csv has zero missing values),
- correlation-based feature selection (paper's rule: keep features with
  positive Pearson correlation to the target), fit on TRAINING data
  only -- except in P1, where it is deliberately fit on the full data
  to reproduce the paper's leaky order,
- scaling of FEATURES ONLY (StandardScaler; MinMaxScaler for
  MultinomialNB, which needs non-negative inputs). The target is never
  scaled. (ML.py StandardScales the whole dataframe INCLUDING the
  target, then never even uses the scaled data for the models.)

The original ML.py cannot run as-is: `def fun(y_pred)` is missing its
colon (SyntaxError). This script is new code written from scratch.

Outputs: results/ml_metrics.json
"""

import json
import os
import sys

import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import describe, get_parser, load
from src.features import PositiveCorrelationSelector
from src.metrics import majority_baseline_accuracy, summarize

SEED = 42


def make_models(balanced=False):
    """The five ML models from the paper, with sklearn defaults."""
    cw = "balanced" if balanced else None
    return {
        "logistic_regression": LogisticRegression(max_iter=1000,
                                                  class_weight=cw,
                                                  random_state=SEED),
        "decision_tree": DecisionTreeClassifier(class_weight=cw,
                                                random_state=SEED),
        "gradient_boosting": GradientBoostingClassifier(random_state=SEED),
        "random_forest": RandomForestClassifier(class_weight=cw,
                                                random_state=SEED,
                                                n_jobs=-1),
        "naive_bayes": MultinomialNB(),
    }


def make_preprocessor(use_selection, for_nb=False):
    steps = [("imputer", KNNImputer(n_neighbors=5))]
    if use_selection:
        steps.append(("select", PositiveCorrelationSelector()))
    steps.append(("scaler", MinMaxScaler() if for_nb else StandardScaler()))
    return Pipeline(steps)


def fit_and_score(models, X_train, y_train, X_test, y_test, balanced=False):
    """Fit each model on (X_train, y_train), score on the held-out test."""
    out = {}
    for name, model in models.items():
        if balanced and isinstance(model, (GradientBoostingClassifier,
                                           MultinomialNB)):
            # No class_weight parameter: balanced sample weights instead.
            sw = compute_sample_weight(class_weight="balanced", y=y_train)
            model.fit(X_train, y_train, sample_weight=sw)
        else:
            model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        out[name] = summarize(y_test, proba)
        print(f"    {name:22s} acc={out[name]['accuracy']:.4f} "
              f"roc_auc={out[name]['roc_auc']:.4f} "
              f"recall_1={out[name]['recall_1']:.4f} "
              f"recall_0={out[name]['recall_0']:.4f}")
    return out


def run_config(tag, description, X_train_raw, y_train, X_test_raw, y_test,
               use_smote, balanced, use_selection):
    """One protocol variant: preprocess (fit on train), optional SMOTE on
    train only, fit the five models, score on the untouched test set."""
    print(f"\n[{tag}] {description}")
    print(f"    train {X_train_raw.shape} (1s={int(y_train.sum())}, "
          f"0s={int((y_train == 0).sum())}) | test {X_test_raw.shape} "
          f"(1s={int(y_test.sum())}, 0s={int((y_test == 0).sum())})")
    models_out = {}
    selected = None
    for name, model in make_models(balanced=balanced).items():
        pre = make_preprocessor(use_selection,
                                for_nb=isinstance(model, MultinomialNB))
        X_train = pre.fit_transform(X_train_raw, y_train)
        X_test = pre.transform(X_test_raw)
        if use_selection and selected is None:
            selected = pre.named_steps["select"].selected_names(
                FEATURE_NAMES)
            print(f"    selected features ({len(selected)}): {selected}")
        if use_smote:
            X_train, y_train_s = SMOTE(random_state=SEED).fit_resample(
                X_train, y_train)
            if name == "logistic_regression":
                print(f"    SMOTE train: {len(y_train)} -> {len(y_train_s)}")
        else:
            y_train_s = y_train
        if balanced and isinstance(model, (GradientBoostingClassifier,
                                           MultinomialNB)):
            sw = compute_sample_weight(class_weight="balanced", y=y_train_s)
            model.fit(X_train, y_train_s, sample_weight=sw)
        else:
            model.fit(X_train, y_train_s)
        proba = model.predict_proba(X_test)[:, 1]
        models_out[name] = summarize(y_test, proba)
        print(f"    {name:22s} acc={models_out[name]['accuracy']:.4f} "
              f"roc_auc={models_out[name]['roc_auc']:.4f} "
              f"recall_1={models_out[name]['recall_1']:.4f} "
              f"recall_0={models_out[name]['recall_0']:.4f}")
    return {
        "description": description,
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "train_ones": int(y_train.sum()),
        "train_zeros": int((y_train == 0).sum()),
        "test_ones": int(y_test.sum()),
        "test_zeros": int((y_test == 0).sum()),
        "smote_on_train": bool(use_smote),
        "feature_selection": bool(use_selection),
        "selected_features": selected,
        "majority_baseline_test_accuracy": majority_baseline_accuracy(y_test),
        "models": models_out,
    }


def main():
    args = get_parser().parse_args()
    X, y, feature_names, df = load(args.data)
    global FEATURE_NAMES
    FEATURE_NAMES = feature_names
    describe(df)
    print(f"features (17): {feature_names}")

    results = {
        "data": {
            "file": "merged.csv (ICGC ALL-US, via the authors' repo)",
            "rows": int(len(df)),
            "target": "tumour_confirmed (column 18)",
            "target_ones": int((y == 1).sum()),
            "target_zeros": int((y == 0).sum()),
            "missing_values": int(df.isna().sum().sum()),
        },
        "protocols": {},
    }

    # ---- P1: paper-stated order: SMOTE whole data, then 85/15 split.
    # The preprocessor is fit on the FULL data here, as the paper's order
    # implies. That is leakage, documented in the description.
    # MultinomialNB needs non-negative inputs, so it runs on a MinMax
    # variant of the same protocol; the other four models use
    # StandardScaler. Same sizes, same split seed either way.
    print("\n[P1] paper-stated: SMOTE full data, then 85/15 split (LEAKY)")

    def p1_flow(preprocessor):
        Xp = preprocessor.fit_transform(X, y)
        sel = preprocessor.named_steps["select"].selected_names(feature_names)
        Xb, yb = SMOTE(random_state=SEED).fit_resample(Xp, y)
        X_tr, X_te, y_tr, y_te = train_test_split(
            Xb, yb, test_size=0.15, random_state=SEED)
        return X_tr, y_tr, X_te, y_te, sel, len(yb)

    X_tr, y_tr, X_te, y_te, selected, n_smote = p1_flow(
        make_preprocessor(use_selection=True))
    print(f"    selected features ({len(selected)}): {selected}")
    print(f"    SMOTE full data: {len(y)} -> {n_smote} rows "
          f"(paper claims 1690; honest SMOTE gives {n_smote})")
    print(f"    split 85/15: train {X_tr.shape}, test {X_te.shape} "
          f"(paper claims 1436 / 254)")
    p1_models = fit_and_score(
        {k: v for k, v in make_models().items() if k != "naive_bayes"},
        X_tr, y_tr, X_te, y_te)
    X_tr_nb, y_tr_nb, X_te_nb, y_te_nb, selected_nb, _ = p1_flow(
        make_preprocessor(use_selection=True, for_nb=True))
    assert selected_nb == selected
    nb = MultinomialNB().fit(X_tr_nb, y_tr_nb)
    p1_models["naive_bayes"] = summarize(
        y_te_nb, nb.predict_proba(X_te_nb)[:, 1])
    print(f"    {'naive_bayes':22s} "
          f"acc={p1_models['naive_bayes']['accuracy']:.4f} "
          f"roc_auc={p1_models['naive_bayes']['roc_auc']:.4f} "
          f"recall_1={p1_models['naive_bayes']['recall_1']:.4f} "
          f"recall_0={p1_models['naive_bayes']['recall_0']:.4f}")
    results["protocols"]["P1_paper_stated_smote_then_split"] = {
        "description": ("SMOTE applied to the FULL dataset, then an 85/15 "
                        "split -- the order Section 3.2 of the paper "
                        "describes. LEAKY: synthetic test points are "
                        "interpolations of training points, and feature "
                        "selection was fit on the full data. The paper's "
                        "claimed sizes (1690 total, 1436 train) do not "
                        "reproduce: honest SMOTE gives 1458 total. "
                        "Naive Bayes ran on a MinMax-scaled variant of "
                        "the same protocol (it needs non-negative "
                        "inputs)."),
        "train_size": int(len(y_tr)),
        "test_size": int(len(y_te)),
        "smote_on_train": False,
        "smote_before_split": True,
        "feature_selection": True,
        "selected_features": selected,
        "majority_baseline_test_accuracy": majority_baseline_accuracy(y_te),
        "models": p1_models,
    }

    # ---- P2: code order: split 80/20 first, SMOTE train only.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, train_size=0.8, random_state=SEED,
        shuffle=True, stratify=None)  # exactly as ML.py does
    print(f"\nML 80/20 split (random_state=42, no stratify): "
          f"train {X_train.shape}, test {X_test.shape}")
    results["protocols"]["P2_code_order_split_then_smote"] = run_config(
        "P2", "split 80/20 first, SMOTE on TRAIN only (what ML.py does)",
        X_train, y_train, X_test, y_test,
        use_smote=True, balanced=False, use_selection=True)
    results["protocols"]["P2b_code_order_all_features"] = run_config(
        "P2b", "split 80/20, SMOTE on TRAIN only, all 17 features "
               "(no selection -- what the code effectively used)",
        X_train, y_train, X_test, y_test,
        use_smote=True, balanced=False, use_selection=False)

    # ---- P3: clean: stratified 80/20, no SMOTE, balanced weights.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    results["protocols"]["P3_clean_stratified_no_smote"] = run_config(
        "P3", "CLEAN: stratified 80/20, no SMOTE, class_weight balanced",
        X_train, y_train, X_test, y_test,
        use_smote=False, balanced=True, use_selection=True)
    results["protocols"]["P3b_clean_all_features"] = run_config(
        "P3b", "CLEAN: stratified 80/20, no SMOTE, balanced weights, "
               "all 17 features",
        X_train, y_train, X_test, y_test,
        use_smote=False, balanced=True, use_selection=False)

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "ml_metrics.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
