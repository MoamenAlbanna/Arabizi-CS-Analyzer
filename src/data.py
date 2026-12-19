"""Data loading, cleaning and splitting for the Code-Switching Analyzer.

Datasets
--------
* LID  : Shehadi & Wintner (2022) Arabizi code-switching corpus (word-level tags).
* SENT : TUNIZI (Tunisian Arabizi, pos/neg) + ASTD (Egyptian Arabic-script tweets, POS/NEG only).
* TRANSLIT : Darija Open Dataset (DODa) Latin<->Arabic word pairs, used to train the
             from-scratch encoder-decoder transliterator (normalisation component).
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
PROC = os.path.join(ROOT, "data", "processed")
SEED = 42

# Tag scheme of the original corpus (paper, Section 4)
LID_TAGS = ["arabizi", "english", "french", "arabic", "shared", "other"]
TAG2ID = {t: i for i, t in enumerate(LID_TAGS)}
SENT_LABELS = ["negative", "positive"]

AR_CHARS = re.compile(r"[\u0600-\u06FF\u0750-\u077F]")
LATIN = re.compile(r"[A-Za-z]")


def token_script(tok: str) -> str:
    """Script of a token: 'arabic', 'latin', 'mixed' or 'none' (digits/punct/emoji)."""
    a, l = bool(AR_CHARS.search(tok)), bool(LATIN.search(tok))
    if a and l:
        return "mixed"
    if a:
        return "arabic"
    if l:
        return "latin"
    return "none"


# ---------------------------------------------------------------- LID corpus
def load_lid_raw() -> pd.DataFrame:
    # na_filter=False: the token "na" (Arabizi 'I') must not become NaN
    return pd.read_csv(os.path.join(RAW, "words_annotated.csv"), dtype=str, na_filter=False)


def lid_quality_report(df: pd.DataFrame) -> dict:
    rep = {
        "n_tokens": len(df),
        "empty_tokens": int((df.token.str.strip() == "").sum()),
        "invalid_tags": int((~df.categ.isin([str(i) for i in range(6)])).sum()),
        "missing_values": int((df == "").sum().sum()),
    }
    sents = df.groupby(["sen_id", "sen_num"], sort=False)["token"].apply(lambda x: " ".join(x))
    rep["n_sentences"] = int(len(sents))
    rep["duplicate_sentences"] = int(sents.duplicated().sum())
    return rep


def build_lid_sentences(df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = load_lid_raw() if df is None else df
    df = df[df.token.str.strip() != ""]
    df = df[df.categ.isin([str(i) for i in range(6)])]
    g = df.groupby(["sen_id", "sen_num"], sort=False)
    out = g.agg(source=("source", "first"), tokens=("token", list), tags=("categ", lambda x: [int(v) for v in x]))
    out = out.reset_index().rename(columns={"sen_id": "post_id"})
    out["sen_num"] = out["sen_num"].astype(int)
    out["text"] = out.tokens.apply(" ".join)
    # Exact duplicate sentences (same text & tags) are dropped, keeping the first one
    out["_key"] = out.text + "||" + out.tags.astype(str)
    out = out.drop_duplicates("_key").drop(columns="_key").reset_index(drop=True)
    return out


def split_lid(sents: pd.DataFrame, seed: int = SEED):
    """80/10/10 split grouped by post, so sentences of the same post never cross splits."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr, rest = next(gss.split(sents, groups=sents.post_id))
    rest_df = sents.iloc[rest]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    va, te = next(gss2.split(rest_df, groups=rest_df.post_id))
    return sents.iloc[tr].reset_index(drop=True), rest_df.iloc[va].reset_index(drop=True), rest_df.iloc[te].reset_index(drop=True)


# ---------------------------------------------------------- Sentiment corpus
def load_tunizi() -> pd.DataFrame:
    rows, bad = [], []
    with open(os.path.join(RAW, "TUNIZI-Dataset.txt"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.rstrip("\n")
            m = re.match(r'^[^\w-]*(-?1);(.*)$', line)  # tolerates stray '%' / '"' prefixes (but not '-')
            if not m:
                continue
            if not re.match(r'^-?1;', line):
                bad.append(line)                         # malformed prefix, label recovered
            lab = 1 if m.group(1) == "1" else 0
            rows.append({"text": m.group(2).strip(), "label": lab})
    d = pd.DataFrame(rows)
    d["source"], d["dialect"], d["script"] = "tunizi", "Tunisian", "arabizi"
    d.attrs["malformed_lines"] = bad
    return d


def load_astd() -> pd.DataFrame:
    d = pd.read_csv(os.path.join(RAW, "ASTD_Tweets.txt"), sep="\t", header=None, names=["text", "y"],
                    quoting=3, dtype=str, keep_default_na=False)
    d = d[d.y.isin(["POS", "NEG"])].copy()              # binary task, like TUNIZI
    d["label"] = (d.y == "POS").astype(int)
    d["source"], d["dialect"], d["script"] = "astd", "Egyptian", "arabic"
    return d.drop(columns="y")


def build_sentiment() -> tuple[pd.DataFrame, dict]:
    t, a = load_tunizi(), load_astd()
    d = pd.concat([t, a], ignore_index=True)
    rep = {"tunizi_malformed_prefix_lines": len(t.attrs.get("malformed_lines", [])),
           "rows_before_dedup": len(d)}
    d["text"] = d.text.str.replace(r"\s+", " ", regex=True).str.strip()
    rep["empty_texts"] = int((d.text == "").sum())
    d = d[d.text != ""]
    dup_mask = d.duplicated("text", keep=False)
    conflicting = d[dup_mask].groupby("text").label.nunique()
    rep["duplicate_texts"] = int(d.duplicated("text").sum())
    rep["duplicates_with_conflicting_labels"] = int((conflicting > 1).sum())
    d = d[~d.text.isin(conflicting[conflicting > 1].index)]   # ambiguous -> drop
    d = d.drop_duplicates("text").reset_index(drop=True)
    rep["rows_after_cleaning"] = len(d)
    return d, rep


def split_sentiment(d: pd.DataFrame, seed: int = SEED):
    strat = d.source + "_" + d.label.astype(str)
    tr, rest = train_test_split(d, test_size=0.2, random_state=seed, stratify=strat)
    va, te = train_test_split(rest, test_size=0.5, random_state=seed, stratify=strat.loc[rest.index])
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


# ------------------------------------------------------- transliteration pairs
def load_translit_pairs(seed: int = SEED):
    p = pd.read_csv(os.path.join(RAW, "doda_translit_pairs.csv"), dtype=str, keep_default_na=False)
    p = p[(p.arabizi.str.len() <= 20) & (p.arabic.str.len() <= 20)]
    # split by Arabic target so the same word never appears in train and test
    words = np.array(sorted(p.arabic.unique()))
    rng = np.random.RandomState(seed); rng.shuffle(words)
    n = len(words)
    te_w, va_w = set(words[: int(0.05 * n)]), set(words[int(0.05 * n): int(0.10 * n)])
    te = p[p.arabic.isin(te_w)]; va = p[p.arabic.isin(va_w)]
    tr = p[~p.arabic.isin(te_w | va_w)]
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


# --------------------------------------------------------------- persistence
def save_jsonl(df: pd.DataFrame, path: str):
    with open(path, "w", encoding="utf-8") as f:
        for r in df.to_dict("records"):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame([json.loads(l) for l in f])


def prepare_all() -> dict:
    os.makedirs(PROC, exist_ok=True)
    raw = load_lid_raw()
    report = {"lid": lid_quality_report(raw)}
    sents = build_lid_sentences(raw)
    report["lid"]["sentences_after_dedup"] = len(sents)
    for name, part in zip(["train", "val", "test"], split_lid(sents)):
        save_jsonl(part, os.path.join(PROC, f"lid_{name}.jsonl"))
        report["lid"][f"{name}_sentences"] = len(part)
        report["lid"][f"{name}_tokens"] = int(part.tokens.apply(len).sum())
    sent, rep = build_sentiment()
    report["sentiment"] = rep
    for name, part in zip(["train", "val", "test"], split_sentiment(sent)):
        save_jsonl(part, os.path.join(PROC, f"sent_{name}.jsonl"))
        report["sentiment"][f"{name}_size"] = len(part)
    for name, part in zip(["train", "val", "test"], load_translit_pairs()):
        part.to_csv(os.path.join(PROC, f"translit_{name}.csv"), index=False)
        report.setdefault("translit", {})[f"{name}_pairs"] = len(part)
    with open(os.path.join(PROC, "data_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


def load_split(task: str, split: str) -> pd.DataFrame:
    if task == "translit":
        return pd.read_csv(os.path.join(PROC, f"translit_{split}.csv"), dtype=str, keep_default_na=False)
    return load_jsonl(os.path.join(PROC, f"{task}_{split}.jsonl"))


if __name__ == "__main__":
    print(json.dumps(prepare_all(), indent=2))
