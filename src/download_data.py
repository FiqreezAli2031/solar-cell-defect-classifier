import io
import shutil
import urllib.request
import zipfile

from common import DATA_DIR

COMMIT = "9fbc5dab1232d19c65aa2d541eefd08b7683157d"
URL = "https://github.com/zae-bayern/elpv-dataset/archive/" + COMMIT + ".zip"
PREFIX = "elpv-dataset-" + COMMIT + "/src/elpv_dataset/data/"


def main():
    if (DATA_DIR / "labels.csv").exists():
        print("Dataset already present in", DATA_DIR)
        return
    print("Downloading", URL)
    data = urllib.request.urlopen(URL).read()
    (DATA_DIR / "images").mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for item in archive.namelist():
            if not item.startswith(PREFIX) or item.endswith("/"):
                continue
            target = DATA_DIR / item[len(PREFIX) :]
            if target.suffix not in (".png", ".csv"):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    print("Extracted %d files to %s" % (count, DATA_DIR))


if __name__ == "__main__":
    main()
