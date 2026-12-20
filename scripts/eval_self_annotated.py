"""Agreement and model evaluation on the team's self-annotated sample (annotation/).
    python -m scripts.eval_self_annotated          -> results/self_annotation_results.json

Gold standard: the tokens (and sentences) on which both annotators chose the same label.  Disputed items are left
out instead of being resolved by one person.  Both annotators worked from the workbook that shows Model 3's guess
next to each word, so agreement is an upper bound and Model 3 is favoured on this sample.
"""
import json
import os
import re

import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

from src import data as D
from src.pipeline import Analyzer

HERE = os.path.join(D.ROOT, "annotation")
OUT = os.path.join(D.ROOT, "results", "self_annotation_results.json")
NONALPHA = re.compile(r"^[\W\d_]+$")


def r(x):
    return round(float(x), 4)


def main():
    tok = pd.read_csv(os.path.join(HERE, "self_annotation_sample_tokens_prefilled.csv"), dtype=str, keep_default_na=False)
    sen = pd.read_csv(os.path.join(HERE, "self_annotation_sample_sentences.csv"), dtype=str, keep_default_na=False)
    tok = tok[(tok.annotator_A != "") & (tok.annotator_B != "")].copy()
    sen = sen[(sen.sentiment_A != "") & (sen.sentiment_B != "")].copy()
    A, B = tok.annotator_A, tok.annotator_B
    alpha = ~tok.token.str.match(NONALPHA)
    res = {"sentences": int(tok.item_id.nunique()), "tokens": len(tok),
           "lid": {"raw_agreement": r((A == B).mean()), "kappa": r(cohen_kappa_score(A, B)),
                   "kappa_words_only": r(cohen_kappa_score(A[alpha], B[alpha])),
                   "n_words_only": int(alpha.sum()),
                   "per_tag_agreement_A": {t: r((B[A == t] == t).mean()) for t in D.LID_TAGS if (A == t).any()},
                   "confusion_A_rows_B_cols": pd.crosstab(A, B).to_dict(orient="index"),
                   "B_tagged_punct_or_number_as_shared": int(((B == "shared") & ~alpha).sum()),
                   "agreement_with_model3_hint": {"A": r((A == tok.model3_suggestion).mean()), "B": r((B == tok.model3_suggestion).mean())},
                   "kappa_with_corpus_auto_tags": {"A": r(cohen_kappa_score(A, tok.auto_tag)), "B": r(cohen_kappa_score(B, tok.auto_tag))}},
           "sentiment": {"raw_agreement": r((sen.sentiment_A == sen.sentiment_B).mean()),
                         "kappa": r(cohen_kappa_score(sen.sentiment_A, sen.sentiment_B)),
                         "distribution_A": sen.sentiment_A.value_counts().to_dict(),
                         "distribution_B": sen.sentiment_B.value_counts().to_dict()}}

    # gold = agreed tokens; models tag whole sentences, then only agreed tokens are scored
    tok["gold"] = A.where(A == B, "")
    sents = tok.groupby("item_id").agg(tokens=("token", list), gold=("gold", list), auto=("auto_tag", list))
    gold = [g for gs in sents.gold for g in gs if g]
    res["gold_tokens"] = len(gold)
    res["gold_tag_counts"] = pd.Series(gold).value_counts().to_dict()

    def score(pred_lists):
        p = [q for gs, ps in zip(sents.gold, pred_lists) for g, q in zip(gs, ps) if g]
        labels = sorted(set(gold))
        return {"accuracy": r(sum(a == b for a, b in zip(gold, p)) / len(gold)),
                "macro_f1": r(f1_score(gold, p, labels=labels, average="macro", zero_division=0)),
                "per_tag_f1": dict(zip(labels, map(r, f1_score(gold, p, labels=labels, average=None, zero_division=0))))}

    models = {"Corpus automatic tagger": score(list(sents.auto))}
    from src.robustness import crf_tagger
    crf = crf_tagger()
    models["CRF baseline"] = score(crf(list(sents.tokens)))
    sent_gold = sen[(sen.sentiment_A == sen.sentiment_B) & (sen.sentiment_A != "neutral")]
    res["sentiment_gold_items"] = len(sent_gold)
    sres = {}
    for key, name in (("m1", "Model 1 (scratch)"), ("m2", "Model 2 (XLM-R)"), ("m3", "Model 3 (XLM-R multitask)")):
        a = Analyzer(key)
        preds = []
        for toks in sents.tokens:
            p = a.tag(toks) if hasattr(a, "tag") else None
            if p is None:
                if key == "m1":
                    from src import exp_scratch as E
                    p = E.tag_sentences(a.lid, a.wv, a.cv, [toks], norm=getattr(a, "norm", False))[0]
                else:
                    p = a.H.hf_predict(a.lid, a.enc, toks, "lid")
            preds.append(list(p) + ["other"] * (len(toks) - len(p)))
        models[name] = score(preds)
        out = [a(t)["sentiment"] for t in sent_gold.text]
        sres[name] = {"accuracy": r(sum(o == g for o, g in zip(out, sent_gold.sentiment_A)) / max(len(out), 1)),
                      "macro_f1": r(f1_score(list(sent_gold.sentiment_A), out, average="macro", zero_division=0))}
        del a
        import gc; gc.collect()
    res["lid_models_on_agreed_tokens"] = models
    res["sentiment_models_on_agreed_polar_sentences"] = sres
    json.dump(res, open(OUT, "w"), indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
