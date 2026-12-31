import pandas as pd

from common import RESULT_DIR
from models import MODEL_NAMES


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
    text = "\n".join(lines)
    (RESULT_DIR / "error_analysis.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
