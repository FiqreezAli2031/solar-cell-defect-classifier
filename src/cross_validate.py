import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, TensorDataset

from common import (
    RESULT_DIR,
    SEED,
    SPLIT_FILE,
    CellDataset,
    eval_transform,
    set_seed,
    train_transform,
)
from evaluate import predict
from models import MODEL_NAMES, build_model
from train import BATCH_SIZE, SETTINGS, run_epoch

FOLDS = 5
BLOCK_SIZE = 60
WORKERS = 2


def make_folds():
    frame = pd.read_csv(SPLIT_FILE).drop(columns="split")
    run = (frame["cell_type"] != frame["cell_type"].shift()).cumsum()
    position = frame.groupby(run).cumcount()
    frame["block"] = pd.factorize(
        run.astype(str) + "_" + (position // BLOCK_SIZE).astype(str)
    )[0]
    splitter = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED)
    frame["fold"] = -1
    parts = splitter.split(frame, frame["label"], frame["block"])
    for fold, (_, test_idx) in enumerate(parts):
        frame.loc[test_idx, "fold"] = fold
    return frame


def train_loader_for(frame):
    return DataLoader(
        CellDataset(frame, train_transform()),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=WORKERS,
        persistent_workers=True,
    )


def eval_loader_for(frame):
    images, labels = zip(*CellDataset(frame, eval_transform()))
    return DataLoader(
        TensorDataset(torch.stack(images), torch.tensor(labels)),
        batch_size=BATCH_SIZE,
    )


def train_fold(name, train_df, val_df, device):
    cfg = SETTINGS[name]
    set_seed()
    train_loader = train_loader_for(train_df)
    val_loader = eval_loader_for(val_df)
    counts = np.bincount(train_df["label"], minlength=2)
    weights = torch.tensor(
        len(train_df) / (2 * counts), dtype=torch.float32, device=device
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    model = build_model(name).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"]
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    best_f1, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, cfg["epochs"] + 1):
        run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        _, _, val_f1 = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    return model.eval(), best_f1, best_epoch, epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--fold", type=int, choices=range(FOLDS))
    args = parser.parse_args()
    out_dir = RESULT_DIR / "cross_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame = make_folds()
    folds = range(FOLDS) if args.fold is None else [args.fold]
    for fold in folds:
        start = time.time()
        val_fold = (fold + 1) % FOLDS
        test_df = frame[frame["fold"] == fold].reset_index(drop=True)
        val_df = frame[frame["fold"] == val_fold].reset_index(drop=True)
        train_df = frame[~frame["fold"].isin([fold, val_fold])]
        train_df = train_df.reset_index(drop=True)
        model, val_f1, best_epoch, epochs = train_fold(
            args.model, train_df, val_df, device
        )
        test_df["model"] = args.model
        test_df["defect_proba"] = predict(
            model, eval_loader_for(test_df), device
        )
        path = out_dir / ("%s_fold%d.csv" % (args.model, fold))
        test_df.to_csv(path, index=False)
        print(
            "%s fold %d  train %d val %d test %d  best epoch %d of %d"
            "  val f1 %.4f  time %.0fs"
            % (
                args.model,
                fold,
                len(train_df),
                len(val_df),
                len(test_df),
                best_epoch,
                epochs,
                val_f1,
                time.time() - start,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
