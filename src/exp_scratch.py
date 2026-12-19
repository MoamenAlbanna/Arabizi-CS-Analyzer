"""Experiments for Model 1 (from-scratch Transformer) and the scratch multitask variant.

Run from the project root, e.g.
    python -m scripts.run_scratch            (all Model-1 experiments + ablations)
"""
from __future__ import annotations

import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data as D
from .models_scratch import ScratchClassifier, ScratchEncoderBackbone, ScratchMultiTask, ScratchTagger
from .normalize import normalize_sentence, normalize_token_for_lid, rule_transliterate, simple_tokenize
from .scratch_transformer import Seq2SeqTransformer
from .train_utils import fit, save_json, sent_metrics, set_seed, token_metrics
from .vocab import Vocab

ROOT = D.ROOT
RES = os.path.join(ROOT, "results")
MODELS = os.path.join(RES, "models")
MAX_WORD_LEN, MAX_LID_LEN, MAX_SENT_LEN = 16, 128, 64
torch.set_num_threads(max(1, os.cpu_count() or 1))


# =============================================================== batching
def chars_of(tok):
    return list(tok[:MAX_WORD_LEN])


def encode_tokens(tokens, wv: Vocab, cv: Vocab):
    return wv.encode(tokens), [cv.encode(chars_of(t)) for t in tokens]


def collate(items):
    """items: list of (word_ids, char_ids, label) where label is a list (tagging) or int."""
    B = len(items); L = max(len(i[0]) for i in items)
    C = max(max((len(c) for c in i[1]), default=1) for i in items)
    W = torch.zeros(B, L, dtype=torch.long); Ch = torch.zeros(B, L, max(C, 1), dtype=torch.long)
    if isinstance(items[0][2], list):
        Y = torch.full((B, L), -100, dtype=torch.long)
    else:
        Y = torch.zeros(B, dtype=torch.long)
    for b, (w, c, y) in enumerate(items):
        W[b, : len(w)] = torch.tensor(w)
        for j, cc in enumerate(c):
            if cc:
                Ch[b, j, : len(cc)] = torch.tensor(cc)
        if isinstance(y, list):
            Y[b, : len(y)] = torch.tensor(y)
        else:
            Y[b] = y
    return W, Ch, Y


def batch_iter(items, bs, shuffle, seed=None):
    idx = list(range(len(items)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield collate([items[j] for j in idx[i: i + bs]])


# ========================================================= dataset views
def lid_tokens(df, norm: bool):
    toks = df.tokens.tolist()
    if norm:
        toks = [[normalize_token_for_lid(t) for t in s] for s in toks]
    return [s[:MAX_LID_LEN] for s in toks]


def sent_tokens(df, norm: bool):
    col = "text_norm" if norm else "text"
    return [simple_tokenize(t)[:MAX_SENT_LEN] or ["<unk>"] for t in df[col]]


def build_vocabs(train_token_lists):
    wv = Vocab.build(train_token_lists, min_freq=1, lower=False)
    cv = Vocab.build([[c for t in s for c in chars_of(t)] for s in train_token_lists], min_freq=1)
    return wv, cv


# ===================================================== evaluation helpers
@torch.no_grad()
def predict_tags(model, items, bs=64, **kw):
    model.eval(); preds = []
    for W, Ch, Y in batch_iter(items, bs, False):
        logits = model(W, Ch, **kw)
        p = logits.argmax(-1)
        for b in range(W.size(0)):
            n = int((Y[b] != -100).sum())
            preds.append(p[b, :n].tolist())
    return preds


@torch.no_grad()
def predict_sent(model, items, bs=64, **kw):
    model.eval(); preds, probs = [], []
    for W, Ch, Y in batch_iter(items, bs, False):
        pr = torch.softmax(model(W, Ch, **kw), -1)
        preds += pr.argmax(-1).tolist(); probs += pr[:, 1].tolist()
    return preds, probs


@torch.no_grad()
def eval_loss(model, items, kind, bs=64, **kw):
    model.eval(); tot, n = 0.0, 0
    for W, Ch, Y in batch_iter(items, bs, False):
        out = model(W, Ch, **kw)
        if kind == "lid":
            loss = F.cross_entropy(out.view(-1, out.size(-1)), Y.view(-1), ignore_index=-100, reduction="sum")
            n += int((Y != -100).sum())
        else:
            loss = F.cross_entropy(out, Y, reduction="sum"); n += Y.size(0)
        tot += loss.item()
    return tot / max(n, 1)


# ================================================== 1) transliteration
def run_translit(epochs=12, seed=42, log=print):
    set_seed(seed)
    tr, va, te = (D.load_split("translit", s) for s in ("train", "val", "test"))
    sv = Vocab.build([list(w) for w in tr.arabizi]); tv = Vocab.build([list(w) for w in tr.arabic])
    def enc(df):
        return [(sv.encode(list(a)), tv.encode(list(b), add_bos=True, add_eos=True)) for a, b in zip(df.arabizi, df.arabic)]
    trI, vaI = enc(tr), enc(va)

    def pad(seqs):
        L = max(len(s) for s in seqs); t = torch.zeros(len(seqs), L, dtype=torch.long)
        for i, s in enumerate(seqs):
            t[i, : len(s)] = torch.tensor(s)
        return t

    def batches(items, bs=256, shuffle=True):
        idx = list(range(len(items)))
        if shuffle: random.shuffle(idx)
        for i in range(0, len(idx), bs):
            chunk = [items[j] for j in idx[i: i + bs]]
            yield pad([c[0] for c in chunk]), pad([c[1] for c in chunk])

    model = Seq2SeqTransformer(len(sv), len(tv), d_model=128, n_heads=4, d_ff=512, n_enc=3, n_dec=3, dropout=0.1)

    def step(m, b):
        src, tgt = b
        logits = m(src, tgt[:, :-1])                       # teacher forcing
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1),
                               ignore_index=0, label_smoothing=0.1)

    def val(m):
        m.eval(); tot, n = 0.0, 0
        with torch.no_grad():
            for src, tgt in batches(vaI, 512, False):
                lg = m(src, tgt[:, :-1])
                tot += F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=0, reduction="sum").item()
                n += int((tgt[:, 1:] != 0).sum())
        acc = translit_accuracy(m, sv, tv, va.arabizi.tolist()[:500], va.arabic.tolist()[:500])
        return {"loss": tot / n, "score": acc}

    hist = fit(model, lambda: batches(trI), val, step, epochs=epochs, lr=1e-3, patience=5, log=log,
               ckpt_path=os.path.join(MODELS, "translit_scratch.pt"))
    res = {"history": hist}
    preds = transliterate_words(model, sv, tv, te.arabizi.tolist())
    res["test_exact_match_neural"] = float(np.mean([p == g for p, g in zip(preds, te.arabic)]))
    res["test_cer_neural"] = cer(preds, te.arabic.tolist())
    rule = [rule_transliterate(w) for w in te.arabizi]
    res["test_exact_match_rule"] = float(np.mean([p == g for p, g in zip(rule, te.arabic)]))
    res["test_cer_rule"] = cer(rule, te.arabic.tolist())
    res["examples"] = [{"arabizi": a, "gold": g, "neural": p, "rule": r}
                       for a, g, p, r in list(zip(te.arabizi, te.arabic, preds, rule))[:40]]
    torch.save({"model": model.state_dict(), "sv": sv.state_dict(), "tv": tv.state_dict()},
               os.path.join(MODELS, "translit_scratch_full.pt"))
    save_json(res, os.path.join(RES, "translit_scratch.json"))
    return model, sv, tv, res


def transliterate_words(model, sv, tv, words, bs=512):
    out = []
    for i in range(0, len(words), bs):
        chunk = [sv.encode(list(w.lower())) or [1] for w in words[i: i + bs]]
        L = max(len(c) for c in chunk); src = torch.zeros(len(chunk), L, dtype=torch.long)
        for j, c in enumerate(chunk):
            src[j, : len(c)] = torch.tensor(c)
        ys = model.greedy_decode(src, tv.bos_id, tv.eos_id, max_len=24)
        out += ["".join(tv.decode(y.tolist())) for y in ys]
    return out


def translit_accuracy(m, sv, tv, src, gold):
    p = transliterate_words(m, sv, tv, src)
    return float(np.mean([a == b for a, b in zip(p, gold)]))


def _lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(preds, golds):
    return float(sum(_lev(p, g) for p, g in zip(preds, golds)) / max(1, sum(len(g) for g in golds)))


def load_translit():
    ck = torch.load(os.path.join(MODELS, "translit_scratch_full.pt"))
    sv, tv = Vocab.from_state(ck["sv"]), Vocab.from_state(ck["tv"])
    m = Seq2SeqTransformer(len(sv), len(tv), d_model=128, n_heads=4, d_ff=512, n_enc=3, n_dec=3)
    m.load_state_dict(ck["model"]); m.eval()
    return m, sv, tv


# ========================================================== 2) LID tagger
def run_lid(use_chars=True, norm=False, seed=42, epochs=40, log=print, tag="", d_model=128, n_layers=2, n_heads=4, lr=1e-3, dropout=0.1):
    set_seed(seed)
    tr, va, te = (D.load_split("lid", s) for s in ("train", "val", "test"))
    trT, vaT, teT = lid_tokens(tr, norm), lid_tokens(va, norm), lid_tokens(te, norm)
    wv, cv = build_vocabs(trT)
    mk = lambda T, df: [(*encode_tokens(t, wv, cv), y[: len(t)]) for t, y in zip(T, df.tags)]
    trI, vaI, teI = mk(trT, tr), mk(vaT, va), mk(teT, te)
    model = ScratchTagger(ScratchEncoderBackbone(len(wv), len(cv), use_chars=use_chars, d_model=d_model,
                                                 n_heads=n_heads, d_ff=2 * d_model, n_layers=n_layers, dropout=dropout),
                          len(D.LID_TAGS))
    name = f"m1_lid_char{int(use_chars)}_norm{int(norm)}{tag}"
    log(f"[{name}] vocab={len(wv)} chars={len(cv)} params={sum(p.numel() for p in model.parameters()):,} "
        f"val OOV={wv.oov_rate(vaT):.3f}")

    def step(m, b):
        W, Ch, Y = b; out = m(W, Ch)
        return F.cross_entropy(out.view(-1, out.size(-1)), Y.view(-1), ignore_index=-100)

    def val(m):
        p = predict_tags(m, vaI); g = [y for *_, y in vaI]
        f = token_metrics(sum(g, []), sum(p, []), D.LID_TAGS)["macro_f1"]
        return {"loss": eval_loss(m, vaI, "lid"), "score": f}

    hist = fit(model, lambda: batch_iter(trI, 32, True), val, step, epochs=epochs, lr=lr, patience=6, log=log,
               ckpt_path=os.path.join(MODELS, name + ".pt"))
    t0 = time.time(); pred = predict_tags(model, teI); infer = time.time() - t0
    gold = [y for *_, y in teI]
    met = token_metrics(sum(gold, []), sum(pred, []), D.LID_TAGS)
    res = {"name": name, "use_chars": use_chars, "norm": norm, "history": hist, "test": met,
           "hparams": {"d_model": d_model, "n_layers": n_layers, "n_heads": n_heads, "lr": lr, "dropout": dropout},
           "test_oov_rate": wv.oov_rate(teT), "n_params": sum(p.numel() for p in model.parameters()),
           "inference_sec": infer,
           "predictions": [{"post_id": r.post_id, "sen_num": int(r.sen_num), "tokens": r.tokens[:MAX_LID_LEN],
                            "gold": g, "pred": p} for r, g, p in zip(te.itertuples(), gold, pred)]}
    save_json(res, os.path.join(RES, name + ".json"))
    torch.save({"model": model.state_dict(), "wv": wv.state_dict(), "cv": cv.state_dict(),
                "use_chars": use_chars, "norm": norm}, os.path.join(MODELS, name + "_full.pt"))
    return model, wv, cv, res


def load_lid_tagger(name="m1_lid_char1_norm0"):
    ck = torch.load(os.path.join(MODELS, name + "_full.pt"))
    wv, cv = Vocab.from_state(ck["wv"]), Vocab.from_state(ck["cv"])
    m = ScratchTagger(ScratchEncoderBackbone(len(wv), len(cv), use_chars=ck["use_chars"]), len(D.LID_TAGS))
    m.load_state_dict(ck["model"]); m.eval()
    return m, wv, cv, ck["norm"]


def tag_sentences(model, wv, cv, token_lists, norm=False):
    T = [[normalize_token_for_lid(t) for t in s] if norm else s for s in token_lists]
    items = [(*encode_tokens(t[:MAX_LID_LEN], wv, cv), [0] * len(t[:MAX_LID_LEN])) for t in T]
    return [[D.LID_TAGS[i] for i in p] for p in predict_tags(model, items)]


# ================================= sentiment normalisation (pipeline) cache
def build_normalized_sentiment(log=print):
    """Normalised sentiment text = LID tagger (Model 1) -> transliterate tokens tagged Arabizi with the
    scratch encoder-decoder -> Arabic orthographic normalisation.  Cached to data/processed."""
    tagger, wv, cv, _ = load_lid_tagger()
    tm, sv, tv = load_translit()
    translit = lambda ws: transliterate_words(tm, sv, tv, ws)
    for split in ("train", "val", "test"):
        df = D.load_split("sent", split)
        toks = [simple_tokenize(t) for t in df.text]
        tags = tag_sentences(tagger, wv, cv, toks)
        norm, nchg, frac_arabizi = [], [], []
        for t, g in zip(toks, tags):
            g = g + ["other"] * (len(t) - len(g))
            n, ch = normalize_sentence(t, g, translit)
            norm.append(" ".join(n)); nchg.append(len(ch))
            frac_arabizi.append(sum(x == "arabizi" for x in g) / max(1, len(g)))
        df["text_norm"], df["n_changes"], df["pred_lid_tags"], df["frac_arabizi"] = norm, nchg, tags, frac_arabizi
        D.save_jsonl(df, os.path.join(D.PROC, f"sent_{split}.jsonl"))
        log(f"normalised sent_{split}: mean changes/sentence {np.mean(nchg):.2f}")


# ====================================================== 3) sentiment model
def run_sent(use_chars=True, norm=False, seed=42, epochs=30, log=print, tag=""):
    set_seed(seed)
    tr, va, te = (D.load_split("sent", s) for s in ("train", "val", "test"))
    trT, vaT, teT = sent_tokens(tr, norm), sent_tokens(va, norm), sent_tokens(te, norm)
    wv, cv = build_vocabs(trT)
    mk = lambda T, df: [(*encode_tokens(t, wv, cv), int(y)) for t, y in zip(T, df.label)]
    trI, vaI, teI = mk(trT, tr), mk(vaT, va), mk(teT, te)
    model = ScratchClassifier(ScratchEncoderBackbone(len(wv), len(cv), use_chars=use_chars), 2)
    name = f"m1_sent_char{int(use_chars)}_norm{int(norm)}{tag}"
    log(f"[{name}] vocab={len(wv)} val OOV={wv.oov_rate(vaT):.3f}")

    def step(m, b):
        W, Ch, Y = b
        return F.cross_entropy(m(W, Ch), Y)

    def val(m):
        p, _ = predict_sent(m, vaI)
        return {"loss": eval_loss(m, vaI, "sent"), "score": sent_metrics(va.label.tolist(), p, D.SENT_LABELS)["macro_f1"]}

    hist = fit(model, lambda: batch_iter(trI, 32, True), val, step, epochs=epochs, lr=5e-4, patience=6, log=log,
               ckpt_path=os.path.join(MODELS, name + ".pt"))
    t0 = time.time(); pred, prob = predict_sent(model, teI); infer = time.time() - t0
    res = {"name": name, "use_chars": use_chars, "norm": norm, "history": hist,
           "test": sent_metrics(te.label.tolist(), pred, D.SENT_LABELS), "inference_sec": infer,
           "n_params": sum(p.numel() for p in model.parameters()),
           "predictions": [{"text": t, "source": s, "gold": int(g), "pred": int(p), "prob_pos": float(q)}
                           for t, s, g, p, q in zip(te.text, te.source, te.label, pred, prob)]}
    save_json(res, os.path.join(RES, name + ".json"))
    torch.save({"model": model.state_dict(), "wv": wv.state_dict(), "cv": cv.state_dict(),
                "use_chars": use_chars, "norm": norm}, os.path.join(MODELS, name + "_full.pt"))
    return model, wv, cv, res


# ================================================= 4) scratch multitask
def run_multitask_scratch(use_chars=True, norm=False, seed=42, epochs=40, lid_weight=1.0, log=print):
    """Shared scratch encoder + 2 heads.  Each step draws a batch from one task, with probability
    proportional to the number of batches of that task (so both are seen once per epoch)."""
    set_seed(seed)
    L = [D.load_split("lid", s) for s in ("train", "val", "test")]
    S = [D.load_split("sent", s) for s in ("train", "val", "test")]
    LT = [lid_tokens(d, norm) for d in L]
    ST = [sent_tokens(d, norm) for d in S]
    wv, cv = build_vocabs(LT[0] + ST[0])
    LI = [[(*encode_tokens(t, wv, cv), y[: len(t)]) for t, y in zip(T, d.tags)] for T, d in zip(LT, L)]
    SI = [[(*encode_tokens(t, wv, cv), int(y)) for t, y in zip(T, d.label)] for T, d in zip(ST, S)]
    model = ScratchMultiTask(ScratchEncoderBackbone(len(wv), len(cv), use_chars=use_chars), len(D.LID_TAGS), 2)
    name = f"m3scratch_mtl_char{int(use_chars)}_norm{int(norm)}"

    def batches():
        lb = [("lid", b) for b in batch_iter(LI[0], 32, True)]
        sb = [("sent", b) for b in batch_iter(SI[0], 32, True)]
        allb = lb + sb; random.shuffle(allb); return allb

    def step(m, tb):
        task, (W, Ch, Y) = tb; out = m(W, Ch, task=task)
        if task == "lid":
            return lid_weight * F.cross_entropy(out.view(-1, out.size(-1)), Y.view(-1), ignore_index=-100)
        return F.cross_entropy(out, Y)

    def val(m):
        p = predict_tags(m, LI[1], task="lid"); g = [y for *_, y in LI[1]]
        f_lid = token_metrics(sum(g, []), sum(p, []), D.LID_TAGS)["macro_f1"]
        ps, _ = predict_sent(m, SI[1], task="sent")
        f_s = sent_metrics(S[1].label.tolist(), ps, D.SENT_LABELS)["macro_f1"]
        loss = eval_loss(m, LI[1], "lid", task="lid") + eval_loss(m, SI[1], "sent", task="sent")
        return {"loss": loss, "score": (f_lid + f_s) / 2, "lid": f_lid, "sent": f_s}

    hist = fit(model, batches, val, step, epochs=epochs, lr=1e-3, patience=6, log=log,
               ckpt_path=os.path.join(MODELS, name + ".pt"))
    pl = predict_tags(model, LI[2], task="lid"); gl = [y for *_, y in LI[2]]
    ps, pp = predict_sent(model, SI[2], task="sent")
    res = {"name": name, "history": hist,
           "test_lid": token_metrics(sum(gl, []), sum(pl, []), D.LID_TAGS),
           "test_sent": sent_metrics(S[2].label.tolist(), ps, D.SENT_LABELS),
           "n_params": sum(p.numel() for p in model.parameters()),
           "lid_predictions": [{"post_id": r.post_id, "sen_num": int(r.sen_num), "tokens": r.tokens[:MAX_LID_LEN],
                                "gold": g, "pred": p} for r, g, p in zip(L[2].itertuples(), gl, pl)],
           "sent_predictions": [{"text": t, "source": s, "gold": int(g), "pred": int(p), "prob_pos": float(q)}
                                for t, s, g, p, q in zip(S[2].text, S[2].source, S[2].label, ps, pp)]}
    save_json(res, os.path.join(RES, name + ".json"))
    torch.save({"model": model.state_dict(), "wv": wv.state_dict(), "cv": cv.state_dict(),
                "use_chars": use_chars, "norm": norm}, os.path.join(MODELS, name + "_full.pt"))
    return model, res
