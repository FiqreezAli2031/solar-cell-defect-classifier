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

from common import SPLIT_FILE, eval_transform
from cross_validate import FOLDS, make_folds
from models import MODEL_NAMES, build_model


@pytest.fixture(scope="module")
def app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()


def test_split_has_no_shared_images():
    frame = pd.read_csv(SPLIT_FILE)
    assert len(frame) == 2624
    assert frame["path"].is_unique
    assert frame["split"].value_counts().to_dict() == {
        "train": 1836,
        "val": 394,
        "test": 394,
    }


def test_blocks_stay_in_one_fold():
    frame = make_folds()
    assert set(frame["fold"]) == set(range(FOLDS))
    assert frame.groupby("block")["fold"].nunique().max() == 1


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_gives_two_outputs(name):
    model = build_model(name, pretrained=False).eval()
    image = Image.fromarray(np.zeros((300, 300), np.uint8))
    with torch.no_grad():
        out = model(eval_transform()(image).unsqueeze(0))
    assert out.shape == (1, 2)


def test_app_opens_with_a_result(app):
    assert not app.exception
    assert [e.value for e in app.error] == ["REJECT: defective cell"]


def test_threshold_changes_the_verdict(app):
    names = [p.name for p in sorted((ROOT / "examples").glob("*.png"))]
    choice = next(n for n in names if n.startswith("functional_mono_1"))
    picker = next(b for b in app.selectbox if "example" in b.label)
    picker.select(choice).run()
    assert [e.value for e in app.error] == ["REJECT: defective cell"]
    app.slider[0].set_value(0.6).run()
    assert [s.value for s in app.success] == ["PASS: functional cell"]
    assert not app.exception


def test_input_warning():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    scope = {"np": np}
    start = source.index("def input_warning")
    exec(source[start : source.index("def guide")], scope)
    check = scope["input_warning"]
    colour = np.zeros((300, 300, 3), np.uint8)
    colour[..., 0] = 200
    assert "colour" in check(Image.fromarray(colour))
    assert "square" in check(Image.new("L", (600, 300)))
    for path in (ROOT / "examples").glob("*.png"):
        assert check(Image.open(path)) is None
