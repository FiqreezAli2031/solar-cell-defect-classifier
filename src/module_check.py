import pandas as pd

from common import RESULT_DIR, SPLIT_FILE
from cross_validate import FOLDS, make_folds
from models import MODEL_NAMES
from reliability import scores

COMMIT = "538405842901c8ab933e76aca7bd5c2892cadc60"
URL = (
    "https://raw.githubusercontent.com/zae-bayern/elpv-dataset/"
    + COMMIT
    + "/src/elpv_dataset/data/labels.csv"
)


def main():
    modules = pd.read_csv(
        URL,
        sep=r"\s+",
        header=None,
        names=["path", "new_proba", "new_type", "module"],
    )
    split = pd.read_csv(SPLIT_FILE).merge(modules, on="path")
    train = split[split["split"] == "train"]
    test = split[split["split"] == "test"]
    shared = test["module"].isin(train["module"]).sum()
    changed = split["cell_type"] != split["new_type"]
    lines = [
        "Modules in the dataset: %d" % split["module"].nunique(),
        "Cells with a changed module type: %d" % changed.sum(),
        "",
        "Test cells whose module is also in the training set",
        "First split: %d of %d" % (shared, len(test)),
    ]
    folds = make_folds().merge(modules, on="path")
    total, unseen = 0, []
    for fold in range(FOLDS):
        held_out = folds["fold"].isin([fold, (fold + 1) % FOLDS])
        test = folds[folds["fold"] == fold]
        shared = test["module"].isin(folds.loc[~held_out, "module"]).sum()
        total += shared
        used = folds.loc[folds["fold"] != fold, "module"]
        unseen += test.loc[~test["module"].isin(used), "path"].tolist()
        lines.append("Fold %d: %d of %d" % (fold + 1, shared, len(test)))
    lines.append("All folds: %d of %d" % (total, len(folds)))
    rows = []
    for name in MODEL_NAMES:
        paths = (RESULT_DIR / "cross_validation").glob(name + "_fold*.csv")
        cells = pd.concat(pd.read_csv(path) for path in sorted(paths))
        cells = cells[cells["path"].isin(unseen)]
        row = scores(cells["label"], cells["defect_proba"])
        rows.append({"model": name, "cells": len(cells), **row})
    lines += [
        "",
        "Cross-validation results on cells from modules that were not used",
        "for training or early stopping, all folds together",
        pd.DataFrame(rows).round(4).to_string(index=False),
    ]
    text = "\n".join(lines)
    (RESULT_DIR / "module_check.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
