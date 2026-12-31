import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import CLASS_NAMES, SPLIT_FILE, eval_transform
from cross_validate import make_folds
from models import MODEL_NAMES, build_model
from prepare_data import FOLDS, assign_sets


@pytest.fixture(scope="module")
def app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()


def test_split_has_no_shared_images():
    frame = pd.read_csv(SPLIT_FILE)
    assert len(frame) == 2624
    assert frame["path"].is_unique
    assert frame["split"].value_counts().to_dict() == {
        "train": 1908,
        "val": 300,
        "test": 416,
    }


def test_split_has_no_shared_modules():
    frame = pd.read_csv(SPLIT_FILE)
    assert frame["module"].nunique() == 44
    assert frame.groupby("module")["split"].nunique().max() == 1


def test_examples_come_from_the_test_set():
    frame = pd.read_csv(ROOT / "examples" / "labels.csv")
    splits = pd.read_csv(SPLIT_FILE).set_index("path")["split"]
    assert set(splits[frame["path"]]) == {"test"}


def test_saved_split_is_reused():
    saved = pd.read_csv(SPLIT_FILE)
    frame = saved.drop(columns=["split", "fold"]).sample(frac=1, random_state=1)
    pd.testing.assert_frame_equal(assign_sets(frame), saved)


def test_modules_stay_in_one_fold():
    frame = make_folds()
    assert set(frame["fold"]) == set(range(FOLDS))
    assert frame.groupby("module")["fold"].nunique().max() == 1


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_gives_two_outputs(name):
    model = build_model(name, pretrained=False).eval()
    image = Image.fromarray(np.zeros((300, 300), np.uint8))
    with torch.no_grad():
        out = model(eval_transform()(image).unsqueeze(0))
    assert out.shape == (1, 2)


def metric(app, label):
    return next(m.value for m in app.metric if m.label == label)


def verdict(app):
    return [e.value for e in app.error] + [s.value for s in app.success]


def test_app_shows_class_confidence_and_time(app):
    assert not app.exception
    assert len(verdict(app)) == 1
    assert metric(app, "Predicted class") in CLASS_NAMES
    assert metric(app, "Confidence").endswith("%")
    assert metric(app, "Inference time").endswith("ms")


def test_threshold_changes_the_verdict(app):
    picker = next(b for b in app.selectbox if "not used" in b.label)
    slider = next(s for s in app.slider if "threshold" in s.label)
    probabilities = {}
    for name in picker.options:
        picker.select(name).run()
        probabilities[name] = float(
            metric(app, "Defect probability").rstrip("%")
        )
    name = min(probabilities, key=lambda n: abs(probabilities[n] - 50))
    assert 5 < probabilities[name] < 95
    picker.select(name).run()
    slider.set_value(0.05).run()
    assert verdict(app) == ["REJECT: defective cell"]
    slider.set_value(0.95).run()
    assert verdict(app) == ["PASS: functional cell"]
    slider.set_value(0.5).run()
    assert not app.exception


def test_video_inspection_checks_every_cell(app):
    app.button[0].click().run()
    assert not app.exception
    assert metric(app, "Frames checked") == "20"


def helpers():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    scope = {"np": np, "Image": Image}
    start = source.index("def read_image")
    exec(source[start : source.index("def guide")], scope)
    return scope


def test_invalid_inputs_are_found():
    check = helpers()["input_problem"]
    colour = np.zeros((300, 300, 3), np.uint8)
    colour[..., 0] = 200
    assert "colour" in check(Image.fromarray(colour))
    assert "square" in check(Image.new("L", (600, 300)))
    assert "small" in check(Image.new("L", (32, 32)))
    assert "blank" in check(Image.new("L", (300, 300)))


def test_broken_file_is_refused():
    read = helpers()["read_image"]
    assert read(io.BytesIO(b"this is not an image")) is None


def test_example_cells_are_accepted():
    check = helpers()["input_problem"]
    for path in (ROOT / "examples").glob("*.png"):
        assert check(Image.open(path)) is None
