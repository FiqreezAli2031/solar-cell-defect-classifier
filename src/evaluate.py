import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from common import (
    CLASS_NAMES,
    MODEL_DIR,
    RESULT_DIR,
    CellDataset,
    eval_transform,
    load_split,
)
from models import MODEL_NAMES, build_model


def predict(model, loader, device):
    probs = []
    with torch.no_grad():
        for x, _ in loader:
            probs.append(torch.softmax(model(x.to(device)), 1)[:, 1].cpu())
    return torch.cat(probs).numpy()


def time_per_image(model, device, runs=50):
    x = torch.randn(1, 3, 224, 224, device=device)
    with torch.no_grad():
        for _ in range(10):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - start) / runs * 1000


def main():
    gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu = torch.device("cpu")
    test_df = load_split("test")
    loader = DataLoader(CellDataset(test_df, eval_transform()), batch_size=64)
    y_true = test_df["label"].to_numpy()

    rows, report_lines, curves = [], [], {}
    for name in MODEL_NAMES:
        model = build_model(name, pretrained=False)
        model.load_state_dict(
            torch.load(MODEL_DIR / (name + ".pt"), map_location="cpu")
        )
        model.eval().to(gpu)
        proba = predict(model, loader, gpu)
        y_pred = (proba >= 0.5).astype(int)
        summary = json.loads(
            (RESULT_DIR / ("train_summary_" + name + ".json")).read_text()
        )
        gpu_ms = time_per_image(model, gpu)
        model.to(cpu)
        cpu_ms = time_per_image(model, cpu)
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_true, y_pred),
                "precision": precision_score(y_true, y_pred),
                "recall": recall_score(y_true, y_pred),
                "f1": f1_score(y_true, y_pred),
                "macro_f1": f1_score(y_true, y_pred, average="macro"),
                "roc_auc": roc_auc_score(y_true, proba),
                "params_m": sum(p.numel() for p in model.parameters()) / 1e6,
                "size_mb": (MODEL_DIR / (name + ".pt")).stat().st_size / 1e6,
                "gpu_ms": gpu_ms,
                "cpu_ms": cpu_ms,
                "best_epoch": summary["best_epoch"],
                "epochs_run": summary["epochs_run"],
                "train_time_s": summary["train_time_s"],
            }
        )
        cm = confusion_matrix(y_true, y_pred)
        report_lines += [
            "=" * 60,
            name,
            "=" * 60,
            classification_report(
                y_true, y_pred, target_names=CLASS_NAMES, digits=4
            ),
            "Confusion matrix (rows = true, columns = predicted)",
            pd.DataFrame(
                cm, index=CLASS_NAMES, columns=CLASS_NAMES
            ).to_string(),
            "",
        ]
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
            ax=ax, cmap="Blues", colorbar=False
        )
        ax.set_title(name)
        fig.tight_layout()
        fig.savefig(RESULT_DIR / ("confusion_" + name + ".png"), dpi=150)
        plt.close(fig)
        curves[name] = roc_curve(y_true, proba)
        test_df["proba_" + name] = proba

    table = pd.DataFrame(rows)
    table.to_csv(RESULT_DIR / "test_metrics.csv", index=False)
    quality = ["model", "accuracy", "precision", "recall", "f1"]
    quality += ["macro_f1", "roc_auc"]
    cost = ["model", "params_m", "size_mb", "gpu_ms", "cpu_ms"]
    cost += ["best_epoch", "epochs_run", "train_time_s"]
    text = "\n\n".join(
        [
            "Test set metrics (positive class = defective)",
            table[quality].round(4).to_string(index=False),
            "Model size, speed and training cost",
            table[cost].round(2).to_string(index=False),
        ]
    )
    (RESULT_DIR / "test_metrics.txt").write_text(text + "\n")
    (RESULT_DIR / "classification_reports.txt").write_text(
        "\n".join(report_lines)
    )
    test_df.to_csv(RESULT_DIR / "test_predictions.csv", index=False)
    print(text)
    print("\n".join(report_lines))

    fig, ax = plt.subplots(figsize=(5, 4.2))
    for name, (fpr, tpr, _) in curves.items():
        auc = table.loc[table["model"] == name, "roc_auc"].item()
        ax.plot(fpr, tpr, label="%s (AUC %.3f)" % (name, auc))
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the test set")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "roc_curves.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    width = 0.25
    for i, name in enumerate(MODEL_NAMES):
        values = table.loc[table["model"] == name, metrics].to_numpy().ravel()
        ax.bar(
            np.arange(len(metrics)) + (i - 1) * width, values, width, label=name
        )
    ax.set_xticks(np.arange(len(metrics)), metrics)
    ax.set_ylim(0.5, 1.12)
    ax.set_title("Test set metrics")
    ax.legend(loc="upper left", ncol=3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "metric_comparison.png", dpi=150)


if __name__ == "__main__":
    main()
