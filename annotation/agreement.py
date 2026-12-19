"""Inter-annotator agreement for the self-annotated sample.  Usage:  python annotation/agreement.py"""
import os

import pandas as pd
from sklearn.metrics import cohen_kappa_score

HERE = os.path.dirname(os.path.abspath(__file__))
tok = pd.read_csv(os.path.join(HERE, "self_annotation_sample_tokens_prefilled.csv" if os.path.exists(os.path.join(HERE, "self_annotation_sample_tokens_prefilled.csv")) else "self_annotation_sample_tokens.csv"), dtype=str, keep_default_na=False)
sen = pd.read_csv(os.path.join(HERE, "self_annotation_sample_sentences.csv"), dtype=str, keep_default_na=False)

done = tok[(tok.annotator_A != "") & (tok.annotator_B != "")]
if done.empty:
    raise SystemExit("No token annotated by both A and B yet.")
print(f"tokens annotated by both: {len(done)}/{len(tok)}")
print(f"token-level Cohen's kappa (A vs B): {cohen_kappa_score(done.annotator_A, done.annotator_B):.3f}")
print(f"raw agreement: {(done.annotator_A == done.annotator_B).mean():.3f}")
print("\nper-tag agreement (share of A's tag that B also chose):")
print(done.groupby("annotator_A").apply(lambda g: (g.annotator_B == g.name).mean()).round(3))
for a in ("annotator_A", "annotator_B"):
    print(f"kappa {a} vs automatic corpus tags: {cohen_kappa_score(done[a], done.auto_tag):.3f}")
print("\nconfusion A (rows) vs B (cols):")
print(pd.crosstab(done.annotator_A, done.annotator_B))

s = sen[(sen.sentiment_A != "") & (sen.sentiment_B != "")]
if len(s):
    print(f"\nsentence sentiment kappa ({len(s)} items): {cohen_kappa_score(s.sentiment_A, s.sentiment_B):.3f}")
