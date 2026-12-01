"""Clean DL reproduction of Abbasi et al. (2024), Table 6.

Architectures as in deep.py:
- FNN: Dense(12, relu) -> Dense(8, relu) -> Dense(1). 17 inputs.
- RNN: 4 x SimpleRNN(50, relu, return_sequences=True) + Dropout(0.2),
  final SimpleRNN(50) + Dropout(0.2) -> Dense(1). Input reshaped to
  (17 timesteps, 1 feature), as the code's input_shape=(17, 1) implies.
- Split 633 / 317 / 317 (train / val / test), no SMOTE, as in the paper.

What is done RIGHT here (and wrong in deep.py):
- Scaling (MinMaxScaler) is fit on TRAIN only. deep.py fits it on the
  full data, and then fits the first model on the UNSCALED full data
  anyway -- the scaled data is only used for the later fits.
- The model is trained on TRAIN and evaluated on the held-out TEST only.
  deep.py fits every model on the FULL data first
  (model.fit(X, Y, ...) then model.evaluate(X, Y)) and only afterwards
  fits on the training split -- so the reported test accuracy comes
  from a model that has already seen the test data.
- The clean FNN/RNN use a sigmoid output with binary cross-entropy,
  the correct setup for binary classification. The paper's code uses
  relu (or softmax) on a single output unit:
    * Dense(1, activation='relu') is a regression output, not a
      classifier.
    * Dense(1, activation='softmax') ALWAYS outputs 1.0 (softmax over
      one logit), so it predicts class 1 for every sample -- accuracy
      exactly the majority rate, 57.5%. Table 6's FNN-softmax 57%
      is consistent with that bug, not with learning.
  The "paper-literal" runs below reproduce those output/loss choices
  so the effect is measured, not asserted.
- The RNN sections of deep.py would crash as written: X_train is 2D
  (633, 17) but SimpleRNN with input_shape=(17, 1) needs 3D input.
  The code never reshapes it. So the paper's RNN numbers (95-98%)
  cannot have come from this code. The RNN here is fed correctly
  reshaped 3D input.
- The paper claims "early halting criteria" were used; deep.py has no
  early stopping anywhere. The clean runs here DO use early stopping
  (patience 20, restore best weights) on the validation set.

One run is deliberately INVALID and labelled as such: the leakage demo
fits the clean FNN on the FULL data and evaluates on the FULL data,
exactly as deep.py does first. It shows the inflation mechanism behind
the paper's high numbers. Its numbers must never be quoted as results.

Outputs: results/dl_metrics.json
"""

import json
import os
import random
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from src.data import describe, get_parser, load
from src.metrics import majority_baseline_accuracy, summarize

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

tf.random.set_seed(SEED)


def build_fnn(output_activation):
    return keras.Sequential([
        layers.Dense(12, activation="relu", input_shape=(17,)),
        layers.Dense(8, activation="relu"),
        layers.Dense(1, activation=output_activation),
    ])


def build_rnn_clean():
    """RNN as described: 4 x SimpleRNN(50, relu) + Dropout(0.2), sigmoid out."""
    model = keras.Sequential()
    model.add(layers.SimpleRNN(50, activation="relu", return_sequences=True,
                                input_shape=(17, 1)))
    model.add(layers.Dropout(0.2))
    model.add(layers.SimpleRNN(50, activation="relu", return_sequences=True))
    model.add(layers.Dropout(0.2))
    model.add(layers.SimpleRNN(50, activation="relu", return_sequences=True))
    model.add(layers.Dropout(0.2))
    model.add(layers.SimpleRNN(50, activation="relu"))
    model.add(layers.Dropout(0.2))
    model.add(layers.Dense(1, activation="sigmoid"))
    return model


def build_rnn_literal():
    """RNN exactly as written in deep.py: first three layers relu, fourth
    layer default activation (tanh), output Dense(1) with NO activation
    (linear) -- so the 'softmax' RNN variants in the paper do not exist
    as written; the output layer is linear in all four."""
    model = keras.Sequential()
    model.add(layers.SimpleRNN(50, activation="relu", return_sequences=True,
                                input_shape=(17, 1)))
    model.add(layers.Dropout(0.2))
    model.add(layers.SimpleRNN(50, activation="relu", return_sequences=True))
    model.add(layers.Dropout(0.2))
    model.add(layers.SimpleRNN(50, activation="relu", return_sequences=True))
    model.add(layers.Dropout(0.2))
    model.add(layers.SimpleRNN(50))  # default activation: tanh
    model.add(layers.Dropout(0.2))
    model.add(layers.Dense(1))  # no activation: linear
    return model


def run(tag, description, build_fn, loss, X_train, y_train, X_val, y_val,
        X_test, y_test, epochs, early_stopping, valid=True):
    print(f"\n[{tag}] {description}")
    model = build_fn()
    model.compile(optimizer="adam", loss=loss, metrics=["accuracy"])
    callbacks = []
    if early_stopping:
        callbacks = [keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=20, restore_best_weights=True)]
    history = model.fit(X_train, y_train, epochs=epochs, batch_size=32,
                        verbose=0, validation_data=(X_val, y_val),
                        callbacks=callbacks)
    scores = model.predict(X_test, verbose=0).ravel()
    res = summarize(y_test, scores)
    res["description"] = description
    res["loss"] = loss
    res["epochs_run"] = len(history.history["loss"])
    res["valid"] = valid
    print(f"    epochs run: {res['epochs_run']}  acc={res['accuracy']:.4f} "
          f"roc_auc={res['roc_auc']:.4f} recall_1={res['recall_1']:.4f} "
          f"recall_0={res['recall_0']:.4f}")
    return res


def main():
    args = get_parser().parse_args()
    X, y, feature_names, df = load(args.data)
    describe(df)

    # 50/25/25 split: 633 train / 317 val / 317 test, as in the paper.
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.5, random_state=SEED, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=SEED, stratify=y_rest)
    print(f"\nsplit: train {X_train.shape} (1s={int(y_train.sum())}), "
          f"val {X_val.shape} (1s={int(y_val.sum())}), "
          f"test {X_test.shape} (1s={int(y_test.sum())})")

    # MinMaxScaler fit on TRAIN only (deep.py fits it on the full data).
    scaler = MinMaxScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # RNN input: 17 timesteps, 1 feature per step.
    X_train_r = X_train_s.reshape(-1, 17, 1)
    X_val_r = X_val_s.reshape(-1, 17, 1)
    X_test_r = X_test_s.reshape(-1, 17, 1)

    results = {
        "data": {
            "file": "merged.csv (ICGC ALL-US, via the authors' repo)",
            "rows": int(len(df)),
            "target": "tumour_confirmed (column 18)",
            "target_ones": int((y == 1).sum()),
            "target_zeros": int((y == 0).sum()),
        },
        "split": {"train": int(len(y_train)), "val": int(len(y_val)),
                  "test": int(len(y_test))},
        "majority_baseline_test_accuracy": majority_baseline_accuracy(y_test),
        "runs": {},
    }

    # ---- clean runs: sigmoid output, BCE, early stopping on val ----
    results["runs"]["fnn_clean"] = run(
        "FNN-clean", "FNN 12-8-1, sigmoid output, BCE, early stopping",
        lambda: build_fnn("sigmoid"), "binary_crossentropy",
        X_train_s, y_train, X_val_s, y_val, X_test_s, y_test,
        epochs=200, early_stopping=True)
    results["runs"]["rnn_clean"] = run(
        "RNN-clean", "RNN 4x50 + dropout 0.2, sigmoid output, BCE, "
        "early stopping",
        build_rnn_clean, "binary_crossentropy",
        X_train_r, y_train, X_val_r, y_val, X_test_r, y_test,
        epochs=200, early_stopping=True)

    # ---- paper-literal FNN runs: relu / softmax output, MSE / BCE ----
    for act, loss in [("relu", "mean_squared_error"),
                      ("relu", "binary_crossentropy"),
                      ("softmax", "mean_squared_error"),
                      ("softmax", "binary_crossentropy")]:
        tag = f"fnn_literal_{act}_{loss.split('_')[0]}"
        results["runs"][tag] = run(
            tag, f"FNN as written: {act} output, {loss}, no early stopping",
            lambda act=act: build_fnn(act), loss,
            X_train_s, y_train, X_val_s, y_val, X_test_s, y_test,
            epochs=200, early_stopping=False)

    # ---- paper-literal RNN runs: linear output (as written), MSE / BCE ----
    for loss, epochs in [("mean_squared_error", 100),
                         ("binary_crossentropy", 200)]:
        tag = f"rnn_literal_{loss.split('_')[0]}"
        results["runs"][tag] = run(
            tag, f"RNN as written: linear output, {loss}, {epochs} epochs",
            build_rnn_literal, loss,
            X_train_r, y_train, X_val_r, y_val, X_test_r, y_test,
            epochs=epochs, early_stopping=False)

    # ---- leakage demo: fit on FULL data, evaluate on FULL data (INVALID) ----
    print("\n[LEAKAGE-DEMO] FNN fit AND evaluated on the full data, as "
          "deep.py does first. INVALID -- shown only to demonstrate the "
          "inflation mechanism.")
    scaler_full = MinMaxScaler().fit(X)
    X_full = scaler_full.transform(X)
    demo = run("LEAKAGE-DEMO", "INVALID: trained and evaluated on the "
               "same full data (deep.py's first fit/evaluate)",
               lambda: build_fnn("sigmoid"), "binary_crossentropy",
               X_full, y, X_full, y, X_full, y,
               epochs=200, early_stopping=False, valid=False)
    results["runs"]["fnn_leakage_demo_INVALID"] = demo

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "dl_metrics.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
