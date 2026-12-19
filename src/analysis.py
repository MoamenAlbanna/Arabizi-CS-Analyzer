"""Comparison & error analysis over the saved result files (results/*.json)."""
from __future__ import annotations

import glob
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from . import data as D
from .cs_stats import token_context
from .data import token_script

RES = os.path.join(D.ROOT, "results")


def load(name):
    p = os.path.join(RES, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def find(pattern):
    fs = sorted(glob.glob(os.path.join(RES, pattern + ".json")))
    return load(os.path.basename(fs[0])[:-5]) if fs else None


def main_runs():
    """The three main models (+ scratch multitask) -> dict name -> (lid_preds, sent_preds, meta)."""
    out = {}
    m1l, m1s = load("m1_lid_char1_norm0"), load("m1_sent_char1_norm0")
    if m1l and m1s:
        out["Model 1 (scratch)"] = dict(lid=m1l["predictions"], sent=m1s["predictions"], lid_res=m1l["test"],
                                        sent_res=m1s["test"], train_s=m1l["history"]["train_time_sec"] + m1s["history"]["train_time_sec"],
                                        params=m1l["n_params"] + m1s["n_params"])
    m2l, m2s = find("m2_lid_*_char0_norm0"), find("m2_sent_*_char0_norm0")
    if m2l and m2s:
        out["Model 2 (XLM-R)"] = dict(lid=m2l["lid_predictions"], sent=m2s["sent_predictions"], lid_res=m2l["test_lid"],
                                      sent_res=m2s["test_sent"], train_s=m2l["history"]["train_time_sec"] + m2s["history"]["train_time_sec"],
                                      params=m2l["n_params"] + m2s["n_params"], device=m2l.get("device"))
    m3 = find("m3_mtl_*_char0_norm0")
    if m3:
        out["Model 3 (multitask XLM-R)"] = dict(lid=m3["lid_predictions"], sent=m3["sent_predictions"], lid_res=m3["test_lid"],
                                                sent_res=m3["test_sent"], train_s=m3["history"]["train_time_sec"],
                                                params=m3["n_params"], device=m3.get("device"))
    ms = load("m3scratch_mtl_char1_norm0")
    if ms:
        out["Multitask (scratch)"] = dict(lid=ms["lid_predictions"], sent=ms["sent_predictions"], lid_res=ms["test_lid"],
                                          sent_res=ms["test_sent"], train_s=ms["history"]["train_time_sec"], params=ms["n_params"])
    return out


def token_frame(lid_preds):
    """Flatten sentence predictions into one row per token with context/script annotations."""
    df = pd.DataFrame(lid_preds)
    df["tags"] = df.gold
    ctx = token_context(df)
    rows = []
    for (_, r), c in zip(df.iterrows(), ctx):
        n = len(r.pred)
        for i in range(n):
            w = str(r.tokens[i])
            rows.append({"post_id": r.post_id, "sen_num": r.sen_num, "i": i, "token": w, "gold": D.LID_TAGS[r.gold[i]],
                         "pred": D.LID_TAGS[r.pred[i]], "context": c[i], "script": token_script(w),
                         "franco_digit": any(ch.isdigit() for ch in w) and any(ch.isalpha() for ch in w)})
    t = pd.DataFrame(rows)
    t["correct"] = t.gold == t.pred
    return t


def by_group(t, col):
    g = t.groupby(col)
    out = pd.DataFrame({"tokens": g.size(), "accuracy": g.correct.mean(),
                        "macro_F1": g.apply(lambda x: f1_score(x.gold, x.pred, average="macro", labels=sorted(set(x.gold)), zero_division=0))})
    return out


def switch_point_table(runs):
    tabs = {}
    for name, r in runs.items():
        t = token_frame(r["lid"])
        tabs[name] = by_group(t, "context")["accuracy"]
        tabs[name + " n"] = by_group(t, "context")["tokens"]
    df = pd.DataFrame(tabs)
    order = [c for c in ["switch_point", "intra_cs_sent", "inter_sentence", "monolingual"] if c in df.index]
    ncol = [c for c in df.columns if c.endswith(" n")][0]
    return df.loc[order, [c for c in df.columns if not c.endswith(" n")]].assign(tokens=df.loc[order, ncol])


def script_table(runs):
    tabs = {}
    for name, r in runs.items():
        t = token_frame(r["lid"])
        t["script_group"] = np.where(t.script == "arabic", "Arabic script",
                             np.where((t.gold == "arabizi") & t.franco_digit, "Franco (with digit)",
                             np.where(t.gold == "arabizi", "Franco (letters only)",
                             np.where(t.script == "latin", "other Latin (EN/FR/NE)", "non-alphabetic"))))
        tabs[name] = by_group(t, "script_group")["accuracy"]
        tabs["tokens"] = by_group(t, "script_group")["tokens"]
    return pd.DataFrame(tabs)


def arabizi_recall_table(runs):
    rows = {}
    for name, r in runs.items():
        t = token_frame(r["lid"]); a = t[t.gold == "arabizi"]
        rows[name] = {"Arabizi recall (all)": (a.pred == "arabizi").mean(),
                      "  with Franco digit": (a[a.franco_digit].pred == "arabizi").mean(),
                      "  letters only": (a[~a.franco_digit].pred == "arabizi").mean(),
                      "Arabizi precision": (t[t.pred == "arabizi"].gold == "arabizi").mean()}
    return pd.DataFrame(rows)


def sentiment_by_source(runs):
    rows = {}
    for name, r in runs.items():
        p = pd.DataFrame(r["sent"])
        rows[name] = {f"{s} ({'Tunisian Arabizi' if s == 'tunizi' else 'Egyptian Arabic script'})":
                      f1_score(g.gold, g.pred, average="macro") for s, g in p.groupby("source")}
        rows[name]["all"] = f1_score(p.gold, p.pred, average="macro")
    return pd.DataFrame(rows)


def top_confusions(runs, k=8):
    out = {}
    for name, r in runs.items():
        t = token_frame(r["lid"]); e = t[~t.correct]
        out[name] = Counter(zip(e.gold, e.pred)).most_common(k)
    return out


def error_examples(run, n=6, seed=0, kind="lid"):
    rng = np.random.RandomState(seed)
    if kind == "lid":
        df = pd.DataFrame(run["lid"])
        df["n_err"] = [sum(a != b for a, b in zip(g, p)) for g, p in zip(df.gold, df.pred)]
        return df
    return pd.DataFrame(run["sent"])


def fmt_sentence(tokens, gold, pred):
    parts = []
    for w, g, p in zip(tokens, gold, pred):
        g, p = D.LID_TAGS[g], D.LID_TAGS[p]
        parts.append(f"{w}/{g[:2].upper()}" if g == p else f"[{w}/{g[:2].upper()}→{p[:2].upper()}]")
    return " ".join(parts)


def ablation_table():
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, "m[12]_*_char*_norm*.json"))):
        n = os.path.basename(f)[:-5]
        if "seed" in n or "SMOKE" in n:
            continue
        r = json.load(open(f))
        task = "LID" if "_lid_" in n else "Sentiment"
        model = "Model 1 (scratch)" if n.startswith("m1") else f"Model 2 ({r.get('model_name', '')})"
        t = r.get("test") or r.get("test_lid") or r.get("test_sent")
        rows.append({"model": model, "task": task, "char features": r["use_chars"], "normalisation": r["norm"],
                     "macro-F1": t["macro_f1"], "accuracy": t["accuracy"]})
    return pd.DataFrame(rows).sort_values(["task", "model", "char features", "normalisation"])
