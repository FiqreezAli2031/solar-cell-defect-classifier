import cv2
import pandas as pd

from common import DATA_DIR, ROOT, SEED, load_split

EXAMPLE_DIR = ROOT / "examples"
VIDEO = "inspection_line.mp4"
VIDEO_CELLS = 20
FPS = 5


def main():
    EXAMPLE_DIR.mkdir(exist_ok=True)
    for old in EXAMPLE_DIR.glob("*.png"):
        old.unlink()
    test = load_split("test")
    rows, used = [], []
    groups = test.groupby(["class_name", "cell_type"])
    for (class_name, cell_type), group in groups:
        picks = group.sample(2, random_state=SEED)
        for number, (index, row) in enumerate(picks.iterrows(), 1):
            name = "%s_%s_%d.png" % (class_name, cell_type, number)
            image = (DATA_DIR / row["path"]).read_bytes()
            (EXAMPLE_DIR / name).write_bytes(image)
            rows.append({"file": name, "position": "", **row})
            used.append(index)
    cells = test.drop(index=used).sample(VIDEO_CELLS, random_state=SEED)
    writer = cv2.VideoWriter(
        str(EXAMPLE_DIR / VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (300, 300),
    )
    for position, (_, row) in enumerate(cells.iterrows(), 1):
        image = cv2.imread(str(DATA_DIR / row["path"]))
        for _ in range(FPS):
            writer.write(image)
        rows.append({"file": VIDEO, "position": position, **row})
    writer.release()
    columns = ["file", "position", "path", "module", "class_name", "proba"]
    table = pd.DataFrame(rows)[columns]
    table.to_csv(EXAMPLE_DIR / "labels.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
