import matplotlib
import numpy as np
import torch
from PIL import Image

from common import DATA_DIR, MODEL_DIR, RESULT_DIR, eval_transform
from models import build_model, cam_layer

COLORMAP = matplotlib.colormaps["jet"]


def grad_cam(model, name, x, target=1):
    store = {}
    layer = cam_layer(model, name)
    handle = layer.register_forward_hook(lambda m, i, o: store.update(act=o))
    with torch.enable_grad():
        logits = model(x)
        grads = torch.autograd.grad(logits[0, target], store["act"])[0]
    handle.remove()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * store["act"]).sum(1)).squeeze(0).detach()
    return (cam / (cam.max() + 1e-8)).numpy()


def overlay(image, cam):
    base = np.asarray(image.convert("L").resize((300, 300)), np.float32) / 255
    heat = Image.fromarray(np.uint8(cam * 255)).resize(
        (300, 300), Image.BILINEAR
    )
    colour = COLORMAP(np.asarray(heat) / 255.0)[..., :3]
    mixed = 0.55 * np.stack([base] * 3, -1) + 0.45 * colour
    return Image.fromarray(np.uint8(np.clip(mixed, 0, 1) * 255))


def main():
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    name = "resnet50"
    model = build_model(name, pretrained=False)
    model.load_state_dict(
        torch.load(MODEL_DIR / (name + ".pt"), map_location="cpu")
    )
    model.eval()
    test = pd.read_csv(RESULT_DIR / "test_predictions.csv")
    proba = test["proba_" + name]
    reject = proba >= 0.5
    defective = test["label"] == 1
    picks = [
        ("Found defect", proba[defective & reject].idxmax()),
        ("Correct pass", proba[~defective & ~reject].idxmin()),
        ("Missed defect", proba[defective & ~reject].idxmin()),
        ("False alarm", proba[~defective & reject].idxmax()),
    ]
    fig, axes = plt.subplots(2, len(picks), figsize=(11, 6))
    for column, (title, index) in zip(axes.T, picks):
        path = test.loc[index, "path"]
        image = Image.open(DATA_DIR / path)
        cam = grad_cam(model, name, eval_transform()(image).unsqueeze(0))
        column[0].imshow(image, cmap="gray", vmin=0, vmax=255)
        column[0].set_title(
            "%s\n%s, model %.1f%%"
            % (title, path.split("/")[-1], 100 * proba[index])
        )
        column[1].imshow(overlay(image, cam))
        print(title, path, test.loc[index, "proba"], round(proba[index], 4))
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "gradcam_cases.png", dpi=150)


if __name__ == "__main__":
    main()
