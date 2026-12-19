"""Evaluate the trained models on the team's self-annotated sample (annotation/).
Run after the annotation is finished (column `final`, or `annotator_A` if not adjudicated yet):
    python -m scripts.eval_self_annotated
"""
import os

import pandas as pd
from sklearn.metrics import classification_report, f1_score

from src import data as D
from src.pipeline import Analyzer, available
from src import exp_scratch as E

HERE = os.path.join(D.ROOT, "annotation")
tok = pd.read_csv(os.path.join(HERE, "self_annotation_sample_tokens_prefilled.csv" if os.path.exists(os.path.join(HERE, "self_annotation_sample_tokens_prefilled.csv")) else "self_annotation_sample_tokens.csv"), dtype=str, keep_default_na=False)
col = "final" if "final" in tok and (tok["final"] != "").all() else "annotator_A"
tok = tok[tok[col] != ""]
if tok.empty:
    raise SystemExit("The sample is not annotated yet - see annotation/ANNOTATION_GUIDELINES.md")
sents = tok.groupby("item_id").agg(tokens=("token", list), gold=(col, list), auto=("auto_tag", list))
print(f"{len(sents)} sentences, {len(tok)} tokens annotated (column '{col}')")

g = sum(sents.gold, [])
print("\nCorpus automatic tagger vs our gold: macro-F1 =",
      round(f1_score(g, sum(sents.auto, []), average="macro", labels=D.LID_TAGS, zero_division=0), 3))
for which, ok in available().items():
    if not ok:
        continue
    a = Analyzer(which)
    pred = []
    for toks in sents.tokens:
        if which == "m1":
            p = E.tag_sentences(a.lid, a.wv, a.cv, [toks])[0]
        else:
            p = a.H.hf_predict(a.lid, a.enc, toks, "lid")
        pred += p + ["other"] * (len(toks) - len(p))
    print(f"\n=== {which} ===")
    print(classification_report(g, pred, labels=D.LID_TAGS, zero_division=0, digits=3))
