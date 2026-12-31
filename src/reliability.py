import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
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


def confidence_intervals(test):
    rng = np.random.default_rng(SEED)
    y = test["label"].to_numpy()
    samples = [rng.integers(0, len(y), len(y)) for _ in range(BOOTSTRAPS)]
    rows = []
    for name in MODEL_NAMES:
        proba = test["proba_" + name].to_numpy()
        point = scores(y, proba)
        draws = pd.DataFrame([scores(y[i], proba[i]) for i in samples])
        low, high = draws.quantile(0.025), draws.quantile(0.975)
        row = {"model": name}
        for key, value in point.items():
            row[key] = "%.3f (%.3f-%.3f)" % (value, low[key], high[key])
        rows.append(row)
    table = pd.DataFrame(rows).set_index("model").T
    return table.rename_axis("metric").reset_index()


def mcnemar(test):
    y = test["label"].to_numpy()
    right = {
        n: (test["proba_" + n].to_numpy() >= 0.5) == (y == 1)
        for n in MODEL_NAMES
    }
    rows = []
    for a, b in [(2, 1), (2, 0), (1, 0)]:
        first, second = MODEL_NAMES[a], MODEL_NAMES[b]
        only_first = int((right[first] & ~right[second]).sum())
        only_second = int((~right[first] & right[second]).sum())
        p = binomtest(only_first, only_first + only_second).pvalue
        rows.append(
            {
                "model A": first,
                "model B": second,
                "only A correct": only_first,
                "only B correct": only_second,
                "p value": "%.2g" % p,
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
    parts = [
        "Test set metrics with 95% bootstrap confidence intervals",
        confidence_intervals(test),
        "McNemar exact test on the test set predictions",
        mcnemar(test),
        "Decision threshold tuned on the validation set, test set results",
        tune_threshold(test),
        "5-fold cross-validation, mean +/- standard deviation",
        summary,
        "5-fold cross-validation, each fold",
        folds,
    ]
    text = "\n\n".join(
        p if isinstance(p, str) else p.to_string(index=False) for p in parts
    )
    (RESULT_DIR / "reliability.txt").write_text(text + "\n")
    folds.to_csv(RESULT_DIR / "cross_validation.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()
