import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from common import CLASS_NAMES, DATA_DIR, RESULT_DIR, SEED
from models import MODEL_NAMES
from reliability import scores

SHOWN = "resnet50"
NEW_DESIGN = 37


def sample_predictions(frame):
    proba = frame["proba_" + SHOWN]
    frame["predicted"] = (proba >= 0.5).astype(int)
    frame["confidence"] = proba.where(proba >= 0.5, 1 - proba)
    correct = frame["predicted"] == frame["label"]
    fig, axes = plt.subplots(2, 5, figsize=(11, 5.6))
    for row, group, title in [
        (axes[0], frame[correct], "Correct"),
        (axes[1], frame[~correct], "Wrong"),
    ]:
        picks = group.sample(5, random_state=SEED).sort_values("path")
        for ax, (_, cell) in zip(row, picks.iterrows()):
            ax.imshow(Image.open(DATA_DIR / cell["path"]), cmap="gray")
            ax.set_title(
                "%s\nlabel %s\nmodel %s, %.1f%%"
                % (
                    title,
                    cell["class_name"],
                    CLASS_NAMES[cell["predicted"]],
                    100 * cell["confidence"],
                ),
                fontsize=9,
            )
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "sample_predictions.png", dpi=150)


def by_module(frame):
    groups = frame.groupby("module")
    table = groups.agg(
        type=("cell_type", "first"),
        cells=("path", "size"),
        defective=("label", "sum"),
    )
    for name in MODEL_NAMES:
        correct = (frame["proba_" + name] >= 0.5) == frame["label"]
        table[name] = correct.groupby(frame["module"]).mean().round(4)
    reject = frame["proba_" + SHOWN] >= 0.5
    missed = ((frame["label"] == 1) & ~reject).groupby(frame["module"])
    false = ((frame["label"] == 0) & reject).groupby(frame["module"])
    table["missed"], table["false alarms"] = missed.sum(), false.sum()

    fig, axes = plt.subplots(1, len(table), figsize=(12, 2.4))
    for ax, (module, row) in zip(axes, table.iterrows()):
        cells = frame[(frame["module"] == module) & (frame["label"] == 0)]
        path = cells["path"].iloc[len(cells) // 2]
        ax.imshow(Image.open(DATA_DIR / path), cmap="gray")
        ax.set_title(
            "Module %d (%s)\n%.0f%% correct"
            % (module, row["type"], 100 * row[SHOWN]),
            fontsize=9,
        )
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "test_modules.png", dpi=150)
    return table.reset_index()


def without_module(frame, module):
    rest = frame[frame["module"] != module]
    rows = []
    for name in MODEL_NAMES:
        row = scores(rest["label"], rest["proba_" + name])
        rows.append({"model": name, "cells": len(rest), **row})
    return pd.DataFrame(rows).round(4)


def main():
    frame = pd.read_csv(RESULT_DIR / "test_predictions.csv")
    lines = []
    for name in MODEL_NAMES:
        frame["correct"] = (frame["proba_" + name] >= 0.5) == frame["label"]
        lines.append("=" * 60)
        lines.append(name)
        lines.append("=" * 60)
        lines.append("Accuracy by module type")
        lines.append(
            frame.groupby("cell_type")["correct"]
            .agg(["count", "sum", "mean"])
            .rename(columns={"sum": "correct", "mean": "accuracy"})
            .round(4)
            .to_string()
        )
        lines.append("")
        lines.append("Accuracy by original defect probability")
        lines.append(
            frame.groupby("proba")["correct"]
            .agg(["count", "sum", "mean"])
            .rename(columns={"sum": "correct", "mean": "accuracy"})
            .round(4)
            .to_string()
        )
        lines.append("")
    lines.append("=" * 60)
    lines.append(
        "Accuracy by test module (missed and false alarms: %s)" % SHOWN
    )
    lines.append("=" * 60)
    lines.append(by_module(frame).to_string(index=False))
    lines.append("")
    lines.append("Test results without module %d" % NEW_DESIGN)
    lines.append(without_module(frame, NEW_DESIGN).to_string(index=False))
    text = "\n".join(lines)
    (RESULT_DIR / "error_analysis.txt").write_text(text + "\n")
    print(text)
    sample_predictions(frame)


if __name__ == "__main__":
    main()
