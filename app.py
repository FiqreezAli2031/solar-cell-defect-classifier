import sys
import time
from pathlib import Path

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
    except (OSError, SyntaxError, ValueError):
        return None
    return image


def input_warning(image):
    width, height = image.size
    if max(width, height) > 1.2 * min(width, height):
        return "This image is not square, so it may not be a single cell."
    pixels = np.asarray(image.convert("RGB"), np.int16)
    if (pixels.max(axis=2) - pixels.min(axis=2)).mean() > 10:
        return "This is a colour image and EL images are grayscale."
    return None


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


def single_tab(name, threshold):
    upload = st.file_uploader(
        "Upload an EL image of one solar cell", type=["png", "jpg", "jpeg"]
    )
    choice = st.selectbox(
        "Or pick a test set example",
        ["None"] + [p.name for p in EXAMPLES],
        index=1 if EXAMPLES else 0,
    )
    if upload is not None:
        image, source = read_image(upload), upload.name
    elif choice != "None":
        image, source = read_image(ROOT / "examples" / choice), choice
    else:
        st.info("Upload an image or pick an example to start.")
        return
    if image is None:
        st.error("%s could not be opened as an image." % source)
        return
    warning = input_warning(image)
    if warning:
        st.warning(
            warning + " The model only learned from single cell EL images, "
            "so do not trust this result."
        )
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
    with right:
        if defective:
            st.error("REJECT: defective cell")
        else:
            st.success("PASS: functional cell")
        st.metric("Defect probability", "%.1f%%" % (proba[1] * 100))
        st.metric("Decision threshold", "%.0f%%" % (threshold * 100))
        st.metric("Inference time (CPU)", "%.1f ms" % elapsed)
        st.bar_chart(
            pd.DataFrame({"probability": proba}, index=CLASS_NAMES),
            horizontal=True,
            height=150,
        )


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
        _, proba, elapsed = predict(model, image)
        rows.append(
            {
                "file": f.name,
                "defect probability": round(float(proba[1]), 4),
                "decision": "REJECT" if proba[1] >= threshold else "PASS",
                "time (ms)": round(elapsed, 1),
                "note": input_warning(image) or "",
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
    st.write("Results of the three models on the held out test set.")
    st.dataframe(table[cols].round(4), hide_index=True, width="stretch")
    left, right = st.columns(2)
    left.image(str(ROOT / "results" / "metric_comparison.png"))
    right.image(str(ROOT / "results" / "roc_curves.png"))
    path = ROOT / "results" / "cross_validation.csv"
    if path.exists():
        folds = pd.read_csv(path).drop(columns="fold")
        folds["model"] = folds["model"].map(LABELS)
        st.write(
            "Average over 5-fold cross-validation, where neighbouring cells "
            "of the dataset stay in the same fold."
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
    single, batch, perf = st.tabs(
        ["Single cell", "Batch inspection", "Model performance"]
    )
    with single:
        guide()
        single_tab(name, threshold)
    with batch:
        batch_tab(name, threshold)
    with perf:
        performance_tab()


main()
