"""Traditional (non-neural) reference baselines.

* LID       : linear-chain CRF (sklearn-crfsuite) with hand-crafted token features
              (character n-gram affixes, Franco digits, script, casing) + a +-1 token window.
              This is the same model family as the corpus authors' system (Shehadi & Wintner, 2022).
* Sentiment : TF-IDF over word 1-2-grams and character 2-5-grams + logistic regression.

Run:  python -m src.baselines      -> results/baseline_crf_lid.json, results/baseline_tfidf_sent.json
"""
from __future__ import annotations

import os
import time

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from . import data as D
from .data import token_script
from .normalize import simple_tokenize
from .train_utils import save_json, sent_metrics, token_metrics

RES = os.path.join(D.ROOT, "results")


# ------------------------------------------------------------------- CRF
def word_features(tokens, i):
    w = tokens[i]; lw = w.lower()
    f = {
        "bias": 1.0, "lower": lw, "suffix2": lw[-2:], "suffix3": lw[-3:], "prefix2": lw[:2], "prefix3": lw[:3],
        "is_title": w.istitle(), "is_upper": w.isupper(), "is_digit": w.isdigit(),
        "has_digit": any(c.isdigit() for c in w), "franco_digit": any(c in "2356789" for c in w) and any(c.isalpha() for c in w),
        "script": token_script(w), "len": min(len(w), 12), "has_repeat": any(w[j] == w[j + 1] == w[j + 2] for j in range(len(w) - 2)),
        "is_punct": not any(c.isalnum() for c in w),
    }
    for off in (-1, 1):
        j = i + off
        if 0 <= j < len(tokens):
            o = tokens[j].lower()
            f.update({f"{off}:lower": o, f"{off}:script": token_script(tokens[j]), f"{off}:suffix2": o[-2:],
                      f"{off}:franco_digit": any(c in "2356789" for c in o) and any(c.isalpha() for c in o)})
        else:
            f["BOS" if off < 0 else "EOS"] = True
    return f


def sent2features(tokens):
    return [word_features(tokens, i) for i in range(len(tokens))]


def run_crf(c1=0.1, c2=0.05):
    import sklearn_crfsuite
    tr, va, te = (D.load_split("lid", s) for s in ("train", "val", "test"))
    to_y = lambda tags: [D.LID_TAGS[t] for t in tags]
    best, best_cfg, best_m = -1, None, None
    t0 = time.time()
    for cc1, cc2 in [(0.05, 0.01), (0.1, 0.05), (0.3, 0.1)]:          # small grid, chosen on validation
        m = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=cc1, c2=cc2, max_iterations=150, all_possible_transitions=True)
        m.fit([sent2features(t) for t in tr.tokens], [to_y(t) for t in tr.tags])
        pv = m.predict([sent2features(t) for t in va.tokens])
        f = token_metrics([D.TAG2ID[x] for s in va.tags.apply(to_y) for x in s], [D.TAG2ID[x] for s in pv for x in s], D.LID_TAGS)["macro_f1"]
        if f > best:
            best, best_cfg, best_m = f, (cc1, cc2), m
    train_s = time.time() - t0
    pt = best_m.predict([sent2features(t) for t in te.tokens])
    pred = [[D.TAG2ID[x] for x in s] for s in pt]
    res = {"name": "baseline_crf_lid", "c1_c2": best_cfg, "val_macro_f1": best, "train_time_sec": train_s,
           "test": token_metrics(sum(te.tags.tolist(), []), sum(pred, []), D.LID_TAGS),
           "predictions": [{"post_id": r.post_id, "sen_num": int(r.sen_num), "tokens": list(r.tokens), "gold": list(r.tags), "pred": p}
                           for r, p in zip(te.itertuples(), pred)]}
    save_json(res, os.path.join(RES, "baseline_crf_lid.json"))
    return res


# ------------------------------------------------------------- TF-IDF + LR
def run_tfidf(norm=False):
    tr, va, te = (D.load_split("sent", s) for s in ("train", "val", "test"))
    col = "text_norm" if norm else "text"
    wv = TfidfVectorizer(tokenizer=simple_tokenize, lowercase=True, ngram_range=(1, 2), min_df=1, sublinear_tf=True, token_pattern=None)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    t0 = time.time()
    Xtr = hstack([wv.fit_transform(tr[col]), cv.fit_transform(tr[col])]).tocsr()
    Xva = hstack([wv.transform(va[col]), cv.transform(va[col])]).tocsr()
    Xte = hstack([wv.transform(te[col]), cv.transform(te[col])]).tocsr()
    best, best_C, best_m = -1, None, None
    for C in (0.3, 1, 3, 10):
        m = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Xtr, tr.label)
        f = sent_metrics(va.label.tolist(), m.predict(Xva).tolist(), D.SENT_LABELS)["macro_f1"]
        if f > best:
            best, best_C, best_m = f, C, m
    train_s = time.time() - t0
    pred = best_m.predict(Xte).tolist(); prob = best_m.predict_proba(Xte)[:, 1].tolist()
    name = f"baseline_tfidf_sent_norm{int(norm)}"
    res = {"name": name, "C": best_C, "val_macro_f1": best, "train_time_sec": train_s,
           "test": sent_metrics(te.label.tolist(), pred, D.SENT_LABELS),
           "predictions": [{"text": t, "source": s, "gold": int(g), "pred": int(p), "prob_pos": float(q)}
                           for t, s, g, p, q in zip(te.text, te.source, te.label, pred, prob)]}
    save_json(res, os.path.join(RES, name + ".json"))
    return res


if __name__ == "__main__":
    import pandas as pd
    from sklearn.metrics import f1_score
    r = run_crf()
    print("CRF LID  ", r["c1_c2"], {k: round(r["test"][k], 4) for k in ("accuracy", "macro_f1", "weighted_f1")},
          {c: round(r["test"]["per_class"][c]["f1-score"], 3) for c in D.LID_TAGS}, f'{r["train_time_sec"]:.0f}s')
    for norm in (False, True):
        s = run_tfidf(norm)
        p = pd.DataFrame(s["predictions"])
        print("TF-IDF norm", norm, s["C"], {k: round(s["test"][k], 4) for k in ("accuracy", "macro_f1")},
              {k: round(f1_score(g.gold, g.pred, average="macro"), 3) for k, g in p.groupby("source")}, f'{s["train_time_sec"]:.0f}s')
