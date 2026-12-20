"""Research bonus 5.3 (robustness study): synthetic code-switching at controlled rates.

Monolingual English sentences from the LID test set are turned into code-switched text by replacing English words with
their Lebanese/Egyptian-Arabic translation from a small lexicon checked by a native-speaker team member (data/lexicons/en_to_arabizi_swap.csv),
written either in Arabizi (Latin letters + digits) or in Arabic script.  For each target rate r the swap replaces
round(r * n_english) of the sentence's English words that the lexicon covers (fewer if it covers fewer).  Swapped
words get the gold tag `arabizi` (Latin) or `arabic` (script); every other token keeps its original gold tag.
Every model then tags every version, and we measure how accuracy falls as the share of switched words rises.

Limits (stated in the report): swaps are word-for-word, so the syntax stays English and no morphology is added
(real Arabizi attaches clitics: "fel beit", "ma3ak"); the lexicon is small; only English->Arabic switches are made.
"""
import csv
import json
import os
import random
import time

import numpy as np

from . import data as D

ROOT = D.ROOT
LEXICON = os.path.join(ROOT, "data", "lexicons", "en_to_arabizi_swap.csv")
OUT = os.path.join(ROOT, "results", "robustness.json")
RATES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0]   # 1.0 = every English word the lexicon covers
SEEDS = [0, 1, 2]
ENG = D.TAG2ID["english"]


def load_lexicon():
    with open(LEXICON, encoding="utf-8") as f:
        return {r["english"]: (r["arabizi"], r["arabic"]) for r in csv.DictReader(f)}


def monolingual_english(split="test"):
    """Sentences whose gold tags are only english / shared / other, with at least one english token."""
    df = D.load_split("lid", split)
    keep = [r for r in df.itertuples() if set(r.tags) <= {ENG, D.TAG2ID["shared"], D.TAG2ID["other"]} and ENG in r.tags]
    return [(list(r.tokens), list(r.tags)) for r in keep]


def make_switched(sents, lex, rate, seed, script="arabizi"):
    """Returns (tokens, gold tag ids, swapped mask) per sentence, and the share of tokens actually swapped."""
    rng = random.Random(seed * 1000 + int(rate * 100))
    out, n_swapped, n_tok, n_eng = [], 0, 0, 0
    col = 0 if script == "arabizi" else 1
    new_tag = D.TAG2ID["arabizi"] if script == "arabizi" else D.TAG2ID["arabic"]
    for toks, tags in sents:
        eng = [i for i, t in enumerate(tags) if t == ENG]
        cand = [i for i in eng if toks[i].lower() in lex]
        k = min(len(cand), int(round(rate * len(eng))))
        pick = set(rng.sample(cand, k)) if k else set()
        nt, ng, mask = [], [], []
        for i, (w, g) in enumerate(zip(toks, tags)):
            if i in pick:
                s = lex[w.lower()][col]
                if col == 0 and w[:1].isupper():
                    s = s[:1].upper() + s[1:]
                nt.append(s); ng.append(new_tag); mask.append(True)
            else:
                nt.append(w); ng.append(g); mask.append(False)
        out.append((nt, ng, mask))
        n_swapped += len(pick); n_tok += len(toks); n_eng += len(eng)
    return out, n_swapped / n_tok, n_swapped / max(n_eng, 1)


def switch_points(gold):
    """Indices of tokens whose language differs from the previous language token (shared/other are neutral)."""
    lang = {D.TAG2ID[t] for t in ("arabizi", "english", "french", "arabic")}
    pts, prev = [], None
    for i, g in enumerate(gold):
        if g in lang:
            if prev is not None and g != prev:
                pts.append(i)
            prev = g
    return pts


def score(items, preds):
    tot = cor = sw_t = sw_c = un_t = un_c = sp_t = sp_c = 0
    for (toks, gold, mask), p in zip(items, preds):
        p = [D.TAG2ID[x] for x in p] + [-1] * (len(gold) - len(p))   # truncated tokens count as wrong
        for g, q, m in zip(gold, p, mask):
            tot += 1; cor += g == q
            if m:
                sw_t += 1; sw_c += g == q
            elif g == ENG:
                un_t += 1; un_c += g == q
        for i in switch_points(gold):
            sp_t += 1; sp_c += gold[i] == p[i]
    r = lambda a, b: round(a / b, 4) if b else None
    return {"acc": r(cor, tot), "acc_swapped": r(sw_c, sw_t), "acc_unswapped_english": r(un_c, un_t),
            "acc_switch_points": r(sp_c, sp_t), "n_tokens": tot, "n_swapped": sw_t, "n_switch_points": sp_t}


# ------------------------------------------------------------------ taggers
def crf_tagger():
    import sklearn_crfsuite
    from .baselines import sent2features
    tr = D.load_split("lid", "train")
    m = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.05, c2=0.01, max_iterations=150, all_possible_transitions=True)
    m.fit([sent2features(t) for t in tr.tokens], [[D.LID_TAGS[x] for x in t] for t in tr.tags])   # same config as the baseline
    return lambda token_lists: m.predict([sent2features(t) for t in token_lists])


def m1_tagger():
    from . import exp_scratch as E
    model, wv, cv, norm = E.load_lid_tagger("m1_lid_char1_norm0")
    return lambda token_lists: E.tag_sentences(model, wv, cv, token_lists, norm=norm)


def hf_tagger(name):
    from . import exp_hf as H
    model, _, enc, _ = H.load_hf(name)
    return lambda token_lists: [H.hf_predict(model, enc, t, "lid") for t in token_lists], model


def run(log=print):
    lex = load_lexicon()
    sents = monolingual_english("test")
    n_eng = sum(t.count(ENG) for _, t in sents)
    covered = sum(1 for toks, tags in sents for w, g in zip(toks, tags) if g == ENG and w.lower() in lex)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res.update({"n_sentences": len(sents), "n_tokens": sum(len(t) for t, _ in sents), "n_english": n_eng,
                "lexicon_entries": len(lex), "lexicon_coverage_of_english_tokens": round(covered / n_eng, 4),
                "rates": RATES, "seeds": SEEDS})
    res.setdefault("models", {})
    # the switched test sets: identical for every model
    sets = {}
    for script in ("arabizi", "arabic"):
        for rate in RATES:
            for seed in (SEEDS if rate > 0 else SEEDS[:1]):
                sets[(script, rate, seed)] = make_switched(sents, lex, rate, seed, script)
    res["achieved"] = {f"{s}|{r}": {"share_of_all_tokens": round(np.mean([sets[(s, r, sd)][1] for sd in (SEEDS if r > 0 else SEEDS[:1])]), 4),
                                    "share_of_english_tokens": round(np.mean([sets[(s, r, sd)][2] for sd in (SEEDS if r > 0 else SEEDS[:1])]), 4)}
                       for s in ("arabizi", "arabic") for r in RATES}
    builders = [("CRF baseline", crf_tagger), ("Model 1 (scratch)", m1_tagger),
                ("Model 2 (XLM-R)", lambda: hf_tagger("m2_lid_xlmrobertabase_char0_norm0")[0]),
                ("Model 3 (XLM-R multitask)", lambda: hf_tagger("m3_mtl_xlmrobertabase_char0_norm0")[0])]
    for name, build in builders:
        if name in res["models"]:
            log(f"skip {name} (done)"); continue
        t0 = time.time(); tag = build()
        out = {}
        for script in ("arabizi", "arabic"):
            for rate in RATES:
                runs = [score(sets[(script, rate, sd)][0], tag([t for t, _, _ in sets[(script, rate, sd)][0]]))
                        for sd in (SEEDS if rate > 0 else SEEDS[:1])]
                agg = {k: (round(float(np.mean([r[k] for r in runs if r[k] is not None])), 4)
                           if any(r[k] is not None for r in runs) else None) for k in runs[0]}
                agg["acc_std"] = round(float(np.std([r["acc"] for r in runs])), 4)
                out[f"{script}|{rate}"] = agg
            log(f"{name} {script}: " + " ".join(f"{r}:{out[f'{script}|{r}']['acc']}" for r in RATES))
        out["seconds"] = round(time.time() - t0, 1)
        res["models"][name] = out
        json.dump(res, open(OUT, "w"), indent=2)   # resumable
        del tag
        import gc; gc.collect()
    # one example per rate, for the report
    toks, _ = next((s for s in sents if 8 <= len(s[0]) <= 14 and sum(w.lower() in lex for w in s[0]) >= 5), sents[0])
    idx = sents.index(next(s for s in sents if s[0] == toks))
    res["example"] = {f"{s}|{r}": " ".join(sets[(s, r, SEEDS[0])][0][idx][0]) for s in ("arabizi", "arabic") for r in (0.0, 0.3, 0.5, 1.0)}
    json.dump(res, open(OUT, "w"), indent=2)
    return res


def diagnose(rate=0.1, log=print):
    """What Model 3 predicts for the switched words at a low rate, and how often Arabic-script words appear as a
    minority (< 30 % of the language-tagged tokens) of a training sentence."""
    import collections
    from . import exp_hf as H
    lex, sents = load_lexicon(), monolingual_english("test")
    m, _, enc, _ = H.load_hf("m3_mtl_xlmrobertabase_char0_norm0")
    diag = {}
    for script in ("arabic", "arabizi"):
        conf = collections.Counter()
        for seed in SEEDS:
            for toks, gold, mask in make_switched(sents, lex, rate, seed, script)[0]:
                p = H.hf_predict(m, enc, toks, "lid")
                conf.update(q for q, k in zip(p, mask) if k)
        diag[f"model3_predictions_for_switched_words|{script}|{rate}"] = dict(conf.most_common())
    A, lang = D.TAG2ID["arabic"], {D.TAG2ID[t] for t in ("arabizi", "english", "french", "arabic")}
    tot = minority = 0
    for t in D.load_split("lid", "train").tags:
        n = list(t).count(A)
        if n:
            tot += n
            minority += n if n / sum(x in lang for x in t) < 0.3 else 0
    diag["train_arabic_script_tokens"] = tot
    diag["train_arabic_script_tokens_as_sentence_minority"] = minority
    res = json.load(open(OUT)); res["diagnosis"] = diag
    json.dump(res, open(OUT, "w"), indent=2)
    log(diag)
    return diag
