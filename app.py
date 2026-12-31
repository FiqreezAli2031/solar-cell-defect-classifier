import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from common import CLASS_NAMES, eval_transform
from gradcam import grad_cam, overlay
from models import build_model

DEFAULT_MODEL = "resnet50"
LABELS = {
    "custom_cnn": "Custom CNN",
    "mobilenet_v2": "MobileNetV2",
    "resnet50": "ResNet50",
}
TRANSFORM = eval_transform()
EXAMPLES = sorted((ROOT / "examples").glob("*.png"))
SAMPLE_VIDEO = ROOT / "examples" / "inspection_line.mp4"
MAX_FRAMES = 300
CELL_FRAMES = 5
EXPERT = pd.read_csv(ROOT / "examples" / "labels.csv")


@st.cache_resource
def get_model(name):
    model = build_model(name, pretrained=False)
    state = torch.load(ROOT / "models" / (name + ".pt"), map_location="cpu")
    model.load_state_dict(state)
    return model.eval()


def predict(model, image):
    x = TRANSFORM(image).unsqueeze(0)
    start = time.perf_counter()
    with torch.no_grad():
        proba = torch.softmax(model(x), 1)[0].numpy()
    return x, proba, (time.perf_counter() - start) * 1000


def read_image(source):
    try:
        image = Image.open(source)
        image.load()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return None
    return image


def input_problem(image):
    width, height = image.size
    if min(width, height) < 64:
        return "This image is too small. Use at least 64 x 64 pixels."
    if max(width, height) > 1.2 * min(width, height):
        return "This image is not square, so it may not be a single cell."
    pixels = np.asarray(image.convert("RGB"), np.int16)
    if (pixels.max(axis=2) - pixels.min(axis=2)).mean() > 10:
        return "This is a colour image and EL images are grayscale."
    if pixels.std() < 3:
        return "This image is almost blank, so there is no cell to check."
    return None


def centre_square(image):
    side = min(image.size)
    left = (image.width - side) // 2
    top = (image.height - side) // 2
    return image.crop((left, top, left + side, top + side)).convert("L")


def guide():
    with st.expander("How to read an EL image and the result"):
        st.markdown(
            "- Bright areas of the cell work. Dark areas give little or no "
            "power.\n"
            "- The straight, evenly spaced lines are the metal contacts. "
            "They are on every cell and are normal.\n"
            "- A crack looks like a thin dark line that crosses the cell. A "
            "dead area looks like a dark patch.\n"
            "- Polycrystalline cells have a cloudy, stained texture. That is "
            "normal too.\n"
            "- **REJECT** means the defect probability is at or above the "
            "threshold in the sidebar. **PASS** means it is below.\n"
            "- In the heat map, red areas raised the defect score the most. "
            "It is scaled for each image, so check the probability first."
        )


def choose_image():
    source = st.radio(
        "Image source",
        ["Test set example", "Upload a file", "Camera"],
        horizontal=True,
    )
    if source == "Upload a file":
        upload = st.file_uploader(
            "Upload an EL image of one solar cell", type=["png", "jpg", "jpeg"]
        )
        if upload is None:
            st.info("Upload a PNG or JPG image to start.")
            return None
        name, image = upload.name, read_image(upload)
        if image is None:
            st.error("%s could not be opened as an image." % name)
            return None
        problem = input_problem(image)
        if problem:
            st.warning(
                problem + " The model only learned from EL images of single "
                "cells, so no prediction is made."
            )
            if not st.checkbox("Show the prediction anyway"):
                return None
        return name, image
    if source == "Camera":
        st.info(
            "A normal camera cannot see EL light. Point it at an EL image on "
            "a screen or a print and fill the frame with one cell. The photo "
            "is cropped to a square and turned to grayscale."
        )
        photo = st.camera_input("Take a photo of an EL image")
        if photo is None:
            return None
        return "camera photo", centre_square(Image.open(photo))
    choice = st.selectbox(
        "Pick a cell that was not used in training",
        [p.name for p in EXAMPLES],
        index=2,
    )
    return choice, read_image(ROOT / "examples" / choice)


def single_tab(name, threshold):
    chosen = choose_image()
    if chosen is None:
        return
    source, image = chosen
    model = get_model(name)
    x, proba, elapsed = predict(model, image)
    cam = grad_cam(model, name, x)
    defective = proba[1] >= threshold
    left, middle, right = st.columns(3)
    left.image(image.convert("L"), caption=source, width="stretch")
    middle.image(
        overlay(image, cam),
        caption="Grad-CAM heat map (red areas drove the defect score)",
        width="stretch",
    )
    known = EXPERT.loc[EXPERT["file"] == source, "class_name"]
    with right:
        if defective:
            st.error("REJECT: defective cell")
        else:
            st.success("PASS: functional cell")
        st.metric("Predicted class", CLASS_NAMES[int(defective)])
        first, second = st.columns(2)
        first.metric("Confidence", "%.1f%%" % (proba[int(defective)] * 100))
        second.metric("Inference time", "%.0f ms" % elapsed)
        st.metric("Defect probability", "%.1f%%" % (proba[1] * 100))
        if len(known):
            st.write("Expert label: %s" % known.iloc[0])
        st.bar_chart(
            pd.DataFrame({"probability": proba}, index=CLASS_NAMES),
            horizontal=True,
            height=150,
        )


def sampled_frames(path, step):
    video = cv2.VideoCapture(str(path))
    index = 0
    while True:
        found, frame = video.read()
        if not found:
            break
        if index % step == step // 2:
            seconds = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            yield seconds, Image.fromarray(frame[..., ::-1])
        index += 1
    video.release()


def video_tab(name, threshold):
    st.write(
        "This tab acts like a camera above a production line. The video is "
        "read frame by frame and every checked frame gets a new prediction."
    )
    upload = st.file_uploader(
        "Upload a video of EL cells (leave empty to use the sample video)",
        type=["mp4", "avi", "mov"],
    )
    step = st.slider("Check one frame in every", 1, 30, 5)
    if not st.button("Start inspection", type="primary"):
        return
    path = SAMPLE_VIDEO
    if upload is not None:
        folder = tempfile.TemporaryDirectory()
        path = Path(folder.name) / "upload"
        path.write_bytes(upload.getvalue())
    model = get_model(name)
    left, right = st.columns([1, 2])
    picture, verdict = left.empty(), right.empty()
    numbers, progress = right.empty(), right.empty()
    rows = []
    for seconds, frame in sampled_frames(path, step):
        image = centre_square(frame)
        _, proba, elapsed = predict(model, image)
        reject = proba[1] >= threshold
        rows.append(
            {
                "check": len(rows) + 1,
                "video time (s)": round(seconds, 1),
                "predicted class": CLASS_NAMES[int(reject)],
                "confidence": round(float(proba[int(reject)]), 4),
                "time (ms)": round(elapsed, 1),
            }
        )
        table = pd.DataFrame(rows)
        rejected = int((table["predicted class"] == "defective").sum())
        picture.image(image, width=300)
        text = "check %d, confidence %.1f%%" % (
            len(rows),
            100 * proba[int(reject)],
        )
        if reject:
            verdict.error("REJECT: defective cell (%s)" % text)
        else:
            verdict.success("PASS: functional cell (%s)" % text)
        with numbers.container():
            for column, (label, value) in zip(
                st.columns(3),
                [
                    ("Frames checked", len(rows)),
                    ("Rejected", rejected),
                    (
                        "Model speed",
                        "%.1f FPS" % (1000 / table["time (ms)"].mean()),
                    ),
                ],
            ):
                column.metric(label, value)
        if len(rows) == MAX_FRAMES:
            progress.info("Stopped after %d frames." % MAX_FRAMES)
            break
    if upload is not None:
        folder.cleanup()
    if not rows:
        st.error("No frames could be read from this video.")
        return
    if upload is None and step == CELL_FRAMES:
        cells = EXPERT[EXPERT["file"] == SAMPLE_VIDEO.name]
        labels = cells.sort_values("position")["class_name"].tolist()
        table["expert label"] = labels
        right_count = int((table["predicted class"] == labels).sum())
        st.write(
            "%d of %d cells match the expert label." % (right_count, len(table))
        )
    st.dataframe(table, hide_index=True, width="stretch")


def batch_tab(name, threshold):
    files = st.file_uploader(
        "Upload several EL cell images",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )
    if not files:
        st.info("Upload two or more images to inspect them in one go.")
        return
    model = get_model(name)
    rows = []
    for f in files:
        image = read_image(f)
        if image is None:
            st.error("%s could not be opened as an image." % f.name)
            continue
        problem = input_problem(image)
        if problem:
            st.warning("%s was skipped. %s" % (f.name, problem))
            continue
        _, proba, elapsed = predict(model, image)
        reject = proba[1] >= threshold
        rows.append(
            {
                "file": f.name,
                "decision": "REJECT" if reject else "PASS",
                "predicted class": CLASS_NAMES[int(reject)],
                "confidence": round(float(proba[int(reject)]), 4),
                "defect probability": round(float(proba[1]), 4),
                "time (ms)": round(elapsed, 1),
            }
        )
    if not rows:
        return
    table = pd.DataFrame(rows)
    rejected = int((table["decision"] == "REJECT").sum())
    st.write(
        "%d cells checked, %d rejected (%.1f%%)."
        % (len(table), rejected, 100 * rejected / len(table))
    )
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button(
        "Download results as CSV",
        table.to_csv(index=False),
        "inspection_results.csv",
        "text/csv",
    )


def performance_tab():
    path = ROOT / "results" / "test_metrics.csv"
    if not path.exists():
        st.warning("results/test_metrics.csv not found.")
        return
    table = pd.read_csv(path)
    table["model"] = table["model"].map(LABELS)
    cols = ["model", "accuracy", "precision", "recall", "f1", "roc_auc"]
    cols += ["params_m", "size_mb", "cpu_ms"]
    st.write(
        "Results of the three models on 416 test cells from 7 solar modules "
        "that were not used in training."
    )
    st.dataframe(table[cols].round(4), hide_index=True, width="stretch")
    left, right = st.columns(2)
    left.image(str(ROOT / "results" / "metric_comparison.png"))
    right.image(str(ROOT / "results" / "roc_curves.png"))
    path = ROOT / "results" / "cross_validation.csv"
    if path.exists():
        folds = pd.read_csv(path).drop(columns="fold")
        folds["model"] = folds["model"].map(LABELS)
        st.write(
            "Average over 5-fold cross-validation. Every fold is tested on "
            "solar modules that were not used in training."
        )
        st.dataframe(
            folds.groupby("model", sort=False).mean().round(3), width="stretch"
        )


def main():
    st.set_page_config(page_title="Solar Cell Defect Classifier", layout="wide")
    st.title("Solar Cell Defect Classifier")
    st.write(
        "Upload an electroluminescence (EL) image of a single photovoltaic "
        "cell. The deep learning model predicts whether the cell is "
        "functional or defective and shows a Grad-CAM heat map of the region "
        "behind the decision. Trained on the ELPV dataset "
        "(Buerhop-Lutz et al., 2018)."
    )
    with st.sidebar:
        st.header("Settings")
        label = st.selectbox(
            "Model",
            list(LABELS.values()),
            index=list(LABELS).index(DEFAULT_MODEL),
        )
        threshold = st.slider(
            "Defect decision threshold", 0.05, 0.95, 0.5, 0.05
        )
        st.caption(
            "A cell is rejected when its defect probability is at or above "
            "the threshold. Lower it to catch more defects."
        )
    name = {v: k for k, v in LABELS.items()}[label]
    single, batch, video, perf = st.tabs(
        [
            "Single cell",
            "Batch inspection",
            "Video inspection",
            "Model performance",
        ]
    )
    with single:
        guide()
        single_tab(name, threshold)
    with batch:
        batch_tab(name, threshold)
    with video:
        video_tab(name, threshold)
    with perf:
        performance_tab()


main()
