"""Generic training loop with validation monitoring, early stopping, checkpointing and loss curves."""
from __future__ import annotations

import copy
import json
import os
import random
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score


def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def fit(model, train_batches, val_fn, step_fn, *, epochs=30, lr=1e-3, weight_decay=1e-2, patience=5,
        ckpt_path=None, grad_clip=1.0, scheduler=None, optimizer=None, log=print, min_epochs=1):
    """
    train_batches : callable() -> iterable of batches (re-shuffled every epoch)
    step_fn(model, batch) -> loss tensor
    val_fn(model) -> dict with at least 'loss' and 'score' (higher = better)
    Early stopping monitors val 'score'; the best weights are restored at the end.
    """
    opt = optimizer or torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    hist = {"train_loss": [], "val_loss": [], "val_score": [], "epoch_time": []}
    best, best_state, bad = -1e9, None, 0
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); losses = []
        for batch in train_batches():
            loss = step_fn(model, batch)
            opt.zero_grad(); loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            if scheduler is not None:
                scheduler.step()
            losses.append(loss.item())
        v = val_fn(model)
        hist["train_loss"].append(float(np.mean(losses))); hist["val_loss"].append(float(v["loss"]))
        hist["val_score"].append(float(v["score"])); hist["epoch_time"].append(time.time() - t0)
        flag = ""
        if v["score"] > best:
            best, bad, flag = v["score"], 0, " *"
            best_state = copy.deepcopy(model.state_dict())
            if ckpt_path:
                torch.save(best_state, ckpt_path)
        else:
            bad += 1
        log(f"epoch {ep:02d} | train_loss {hist['train_loss'][-1]:.4f} | val_loss {v['loss']:.4f} "
            f"| val_score {v['score']:.4f} | {hist['epoch_time'][-1]:.1f}s{flag}")
        if bad >= patience and ep >= min_epochs:
            log(f"early stopping at epoch {ep} (best val_score {best:.4f})")
            break
    model.load_state_dict(best_state)
    hist["best_epoch"] = int(np.argmax(hist["val_score"]) + 1)
    hist["best_val_score"] = float(best)
    hist["train_time_sec"] = float(sum(hist["epoch_time"]))
    return hist


def plot_curves(hist, title, path=None, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ep = range(1, len(hist["train_loss"]) + 1)
    ax.plot(ep, hist["train_loss"], "o-", label="train loss", ms=3)
    ax.plot(ep, hist["val_loss"], "s-", label="val loss", ms=3)
    ax.axvline(hist["best_epoch"], color="grey", ls="--", lw=1, label=f"best epoch ({hist['best_epoch']})")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_title(title, fontsize=10); ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    if own:
        plt.tight_layout()
        if path:
            plt.savefig(path, dpi=150)
        plt.close()
    return ax


def token_metrics(gold, pred, labels):
    """gold/pred: flat lists of tag ids."""
    ids = list(range(len(labels)))
    return {
        "accuracy": accuracy_score(gold, pred),
        "macro_f1": f1_score(gold, pred, average="macro", labels=ids, zero_division=0),
        "weighted_f1": f1_score(gold, pred, average="weighted", labels=ids, zero_division=0),
        "micro_f1": f1_score(gold, pred, average="micro", labels=ids, zero_division=0),
        "per_class": classification_report(gold, pred, labels=ids, target_names=labels,
                                           output_dict=True, zero_division=0),
    }


def sent_metrics(gold, pred, labels):
    return {
        "accuracy": accuracy_score(gold, pred),
        "macro_f1": f1_score(gold, pred, average="macro"),
        "per_class": classification_report(gold, pred, target_names=labels, output_dict=True, zero_division=0),
    }


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
