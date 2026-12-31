import pandas as pd

from common import RESULT_DIR, SPLIT_FILE
from cross_validate import FOLDS, make_folds


def shared(test, train):
    count = test["module"].isin(train["module"]).sum()
    return "%d of %d" % (count, len(test))


def main():
    frame = pd.read_csv(SPLIT_FILE)
    modules = frame[["path", "module"]]
    old = pd.read_csv(RESULT_DIR / "random_split" / "splits.csv")
    old = old.merge(modules, on="path")
    lines = ["Test cells whose module is also in the training set"]
    for title, table in [("Random split", old), ("Module split", frame)]:
        parts = [table[table["split"] == n] for n in ("test", "train")]
        lines.append("%s: %s" % (title, shared(*parts)))
    folds = make_folds()
    for fold in range(FOLDS):
        test = folds[folds["fold"] == fold]
        lines.append(
            "Cross-validation fold %d: %s, %d modules"
            % (
                fold + 1,
                shared(test, folds[folds["fold"] != fold]),
                test["module"].nunique(),
            )
        )
    text = "\n".join(lines)
    (RESULT_DIR / "split_check.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
