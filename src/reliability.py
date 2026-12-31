import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from common import (
    MODEL_DIR,
    RESULT_DIR,
    SEED,
    CellDataset,
    eval_transform,
    load_split,
)
from evaluate import predict
from models import MODEL_NAMES, build_model

BOOTSTRAPS = 2000
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def scores(y, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
    }


def module_samples(frame):
    rng = np.random.default_rng(SEED)
    cells = list(frame.groupby("module").indices.values())
    for _ in range(BOOTSTRAPS):
        picks = rng.integers(0, len(cells), len(cells))
        yield np.concatenate([cells[i] for i in picks])


def confidence_intervals(frame):
    y = frame["label"].to_numpy()
    samples = [i for i in module_samples(frame) if 0 < y[i].sum() < len(i)]
    draws, rows = {}, []
    for name in MODEL_NAMES:
        proba = frame["proba_" + name].to_numpy()
        point = scores(y, proba)
        draws[name] = pd.DataFrame([scores(y[i], proba[i]) for i in samples])
        low, high = draws[name].quantile(0.025), draws[name].quantile(0.975)
        row = {"model": name}
        for key, value in point.items():
            row[key] = "%.3f (%.3f-%.3f)" % (value, low[key], high[key])
        rows.append(row)
    table = pd.DataFrame(rows).set_index("model").T
    return table.rename_axis("metric").reset_index(), draws


def differences(draws):
    rows = []
    for first, second in [
        ("resnet50", "mobilenet_v2"),
        ("resnet50", "custom_cnn"),
        ("mobilenet_v2", "custom_cnn"),
    ]:
        gap = draws[first] - draws[second]
        row = {"models": first + " - " + second}
        for key in ("accuracy", "recall", "f1"):
            row[key] = "%+.3f (%+.3f to %+.3f)" % (
                gap[key].median(),
                gap[key].quantile(0.025),
                gap[key].quantile(0.975),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def pooled_predictions():
    frame = None
    for name in MODEL_NAMES:
        paths = (RESULT_DIR / "cross_validation").glob(name + "_fold*.csv")
        part = pd.concat(pd.read_csv(path) for path in sorted(paths))
        part = part.rename(columns={"defect_proba": "proba_" + name})
        if frame is None:
            frame = part.drop(columns="model")
        else:
            columns = ["path", "proba_" + name]
            frame = frame.merge(part[columns], on="path", validate="1:1")
    return frame.reset_index(drop=True)


def mistakes(frame):
    y = frame["label"].to_numpy()
    rows = []
    for name in MODEL_NAMES:
        reject = frame["proba_" + name].to_numpy() >= 0.5
        rows.append(
            {
                "model": name,
                "cells": len(y),
                "defective": int(y.sum()),
                "missed defects": int(((y == 1) & ~reject).sum()),
                "false alarms": int(((y == 0) & reject).sum()),
            }
        )
    return pd.DataFrame(rows)


def tune_threshold(test):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = load_split("val")
    loader = DataLoader(CellDataset(val, eval_transform()), batch_size=64)
    y_val, y_test = val["label"].to_numpy(), test["label"].to_numpy()
    rows = []
    for name in MODEL_NAMES:
        model = build_model(name, pretrained=False)
        model.load_state_dict(
            torch.load(MODEL_DIR / (name + ".pt"), map_location="cpu")
        )
        proba_val = predict(model.eval().to(device), loader, device)
        val_f1 = [f1_score(y_val, proba_val >= t) for t in THRESHOLDS]
        best = float(THRESHOLDS[int(np.argmax(val_f1))])
        for label, t in [("default", 0.5), ("tuned", best)]:
            proba = test["proba_" + name].to_numpy()
            s = scores(y_test, proba, t)
            _, fp, fn, _ = confusion_matrix(y_test, proba >= t).ravel()
            rows.append(
                {
                    "model": name,
                    "setting": label,
                    "threshold": t,
                    "val f1": round(f1_score(y_val, proba_val >= t), 4),
                    "accuracy": round(s["accuracy"], 4),
                    "precision": round(s["precision"], 4),
                    "recall": round(s["recall"], 4),
                    "f1": round(s["f1"], 4),
                    "missed": fn,
                    "false alarms": fp,
                }
            )
    return pd.DataFrame(rows)


def cross_validation():
    rows = []
    for name in MODEL_NAMES:
        paths = (RESULT_DIR / "cross_validation").glob(name + "_fold*.csv")
        for path in sorted(paths):
            fold = pd.read_csv(path)
            row = scores(fold["label"], fold["defect_proba"])
            rows.append({"model": name, "fold": int(path.stem[-1]) + 1, **row})
    folds = pd.DataFrame(rows)
    groups = folds.drop(columns="fold").groupby("model", sort=False)
    mean, std = groups.mean(), groups.std()
    summary = mean.copy().astype(object)
    for column in mean:
        summary[column] = [
            "%.3f +/- %.3f" % (m, s) for m, s in zip(mean[column], std[column])
        ]
    return folds.round(4), summary.reset_index()


def main():
    test = pd.read_csv(RESULT_DIR / "test_predictions.csv")
    folds, summary = cross_validation()
    pooled = pooled_predictions()
    test_table, _ = confidence_intervals(test)
    pooled_table, draws = confidence_intervals(pooled)
    parts = [
        "Test set metrics with 95% confidence intervals (modules resampled)",
        test_table,
        "Decision threshold tuned on the validation set, test set results",
        tune_threshold(test),
        "5-fold cross-validation, mean +/- standard deviation",
        summary,
        "5-fold cross-validation, each fold",
        folds,
        "All folds together with 95% confidence intervals (modules resampled)",
        pooled_table,
        "Difference between two models, all folds together",
        differences(draws),
        "Mistakes, all folds together",
        mistakes(pooled),
    ]
    text = "\n\n".join(
        p if isinstance(p, str) else p.to_string(index=False) for p in parts
    )
    (RESULT_DIR / "reliability.txt").write_text(text + "\n")
    folds.to_csv(RESULT_DIR / "cross_validation.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()
