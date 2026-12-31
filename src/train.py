import argparse
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from common import (
    MODEL_DIR,
    RESULT_DIR,
    CellDataset,
    eval_transform,
    load_split,
    set_seed,
    train_transform,
)
from models import MODEL_NAMES, build_model

SETTINGS = {
    "custom_cnn": {"lr": 1e-3, "epochs": 60, "patience": 20},
    "mobilenet_v2": {"lr": 3e-4, "epochs": 30, "patience": 12},
    "resnet50": {"lr": 1e-4, "epochs": 30, "patience": 12},
}
BATCH_SIZE = 32
WORKERS = min(4, os.cpu_count() or 1)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, labels, preds = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(training), torch.autocast(
            device.type, enabled=device.type == "cuda"
        ):
            logits = model(x)
            loss = criterion(logits, y)
        if training:
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_loss += loss.item() * len(y)
        labels += y.tolist()
        preds += logits.argmax(1).tolist()
    labels, preds = np.array(labels), np.array(preds)
    return (
        total_loss / len(labels),
        (labels == preds).mean(),
        f1_score(labels, preds),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    args = parser.parse_args()
    cfg = SETTINGS[args.model]
    set_seed()
    MODEL_DIR.mkdir(exist_ok=True)
    RESULT_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df, val_df = load_split("train"), load_split("val")
    train_loader = DataLoader(
        CellDataset(train_df, train_transform()),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=WORKERS,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        CellDataset(val_df, eval_transform()), batch_size=BATCH_SIZE
    )

    counts = np.bincount(train_df["label"], minlength=2)
    class_weights = torch.tensor(
        len(train_df) / (2 * counts), dtype=torch.float32, device=device
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = build_model(args.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"]
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    history, best_f1, best_epoch, wait = [], -1.0, 0, 0
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        tr_loss, tr_acc, tr_f1 = run_epoch(
            model, train_loader, criterion, device, optimizer, scaler
        )
        va_loss, va_acc, va_f1 = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "train_f1": tr_f1,
                "val_loss": va_loss,
                "val_acc": va_acc,
                "val_f1": va_f1,
            }
        )
        print(
            "%s epoch %02d  train loss %.4f acc %.4f  val loss %.4f acc %.4f f1 %.4f"
            % (args.model, epoch, tr_loss, tr_acc, va_loss, va_acc, va_f1),
            flush=True,
        )
        if va_f1 > best_f1:
            best_f1, best_epoch, wait = va_f1, epoch, 0
            torch.save(model.state_dict(), MODEL_DIR / (args.model + ".pt"))
        else:
            wait += 1
            if wait >= cfg["patience"]:
                print("Early stopping at epoch %d" % epoch)
                break
    train_time = time.time() - start

    hist = pd.DataFrame(history)
    hist.to_csv(RESULT_DIR / ("history_" + args.model + ".csv"), index=False)
    summary = {
        "model": args.model,
        "lr": cfg["lr"],
        "batch_size": BATCH_SIZE,
        "max_epochs": cfg["epochs"],
        "epochs_run": len(hist),
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "train_time_s": round(train_time, 1),
        "device": (
            torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
        ),
    }
    (RESULT_DIR / ("train_summary_" + args.model + ".json")).write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(hist["epoch"], hist["train_loss"], label="train")
    axes[0].plot(hist["epoch"], hist["val_loss"], label="validation")
    axes[0].set_title("Loss")
    axes[1].plot(hist["epoch"], hist["train_acc"], label="train")
    axes[1].plot(hist["epoch"], hist["val_acc"], label="validation")
    axes[1].set_title("Accuracy")
    for ax in axes:
        ax.axvline(best_epoch, color="grey", linestyle="--", linewidth=1)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(args.model)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / ("curves_" + args.model + ".png"), dpi=150)


if __name__ == "__main__":
    main()
