import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from common import CLASS_NAMES, DATA_DIR, RESULT_DIR, SEED, SPLIT_FILE

PARTS = 7
FOLDS = 5


def module_parts(frame, strata, count):
    splitter = StratifiedGroupKFold(count, shuffle=True, random_state=SEED)
    return [i for _, i in splitter.split(frame, strata, frame["module"])]


def assign_sets(frame):
    if SPLIT_FILE.exists():
        saved = pd.read_csv(SPLIT_FILE)[["path", "split", "fold"]]
        splits = frame.merge(saved, on="path", validate="1:1")
        assert len(splits) == len(frame)
        return splits.sort_values("path").reset_index(drop=True)
    strata = frame["label"].astype(str) + "_" + frame["cell_type"]
    parts = module_parts(frame, strata, PARTS)
    frame = frame.assign(split="train")
    frame.loc[parts[0], "split"] = "test"
    frame.loc[parts[1], "split"] = "val"
    splits = frame.sort_values("path").reset_index(drop=True)
    splits["fold"] = -1
    for fold, rows in enumerate(module_parts(splits, splits["label"], FOLDS)):
        splits.loc[rows, "fold"] = fold
    return splits


def main():
    RESULT_DIR.mkdir(exist_ok=True)
    frame = pd.read_csv(
        DATA_DIR / "labels.csv",
        sep=r"\s+",
        header=None,
        names=["path", "proba", "cell_type", "module"],
    )
    frame["proba"] = frame["proba"].round(2)
    frame["label"] = (frame["proba"] >= 0.5).astype(int)
    frame["class_name"] = frame["label"].map(dict(enumerate(CLASS_NAMES)))

    splits = assign_sets(frame)
    splits.to_csv(SPLIT_FILE, index=False)

    lines = ["Total images: %d" % len(frame), ""]
    lines.append("Defect probability by cell type")
    lines.append(
        pd.crosstab(
            frame["proba"], frame["cell_type"], margins=True
        ).to_string()
    )
    lines.append("")
    lines.append("Binary class by cell type")
    lines.append(
        pd.crosstab(
            frame["class_name"], frame["cell_type"], margins=True
        ).to_string()
    )
    lines.append("")
    lines.append("Images per split and class")
    lines.append(
        pd.crosstab(
            splits["split"], splits["class_name"], margins=True
        ).to_string()
    )
    lines.append("")
    lines.append("Solar modules per split")
    lines.append(
        splits.groupby("split")["module"]
        .agg(modules="nunique", images="size")
        .to_string()
    )
    text = "\n".join(lines)
    (RESULT_DIR / "dataset_summary.txt").write_text(text + "\n")
    print(text)

    fig, axes = plt.subplots(2, 4, figsize=(10, 6.2))
    picks = [
        (0.0, "mono"),
        (0.33, "mono"),
        (0.67, "mono"),
        (1.0, "mono"),
        (0.0, "poly"),
        (0.33, "poly"),
        (0.67, "poly"),
        (1.0, "poly"),
    ]
    for ax, (proba, cell_type) in zip(axes.ravel(), picks):
        row = frame[
            (frame["proba"] == proba) & (frame["cell_type"] == cell_type)
        ].iloc[3]
        ax.imshow(Image.open(DATA_DIR / row["path"]), cmap="gray")
        ax.set_title(
            "%s, p=%.2f\n%s" % (cell_type, proba, row["class_name"]), fontsize=9
        )
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "sample_images.png", dpi=150)

    counts = frame["class_name"].value_counts().reindex(CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    bars = ax.bar(counts.index, counts.values, color=["#4C72B0", "#C44E52"])
    ax.bar_label(bars)
    ax.set_ylabel("Number of images")
    ax.set_ylim(0, 2000)
    ax.set_title("Class distribution after labelling")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "class_distribution.png", dpi=150)


if __name__ == "__main__":
    main()
