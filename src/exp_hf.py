"""Model 2 (fine-tuned multilingual encoder) and Model 3 (multitask, shared encoder, two heads).

Both use the same `HFMultiHead` class so the comparison is controlled:
  * Model 2 = two *separate* fine-tunings (tasks=['lid'] and tasks=['sent'])
  * Model 3 = one fine-tuning with tasks=['lid','sent'] (shared encoder, joint training)

Default checkpoint: xlm-roberta-base (set HF_MODEL env var to e.g. bert-base-multilingual-cased).
On a GPU (Colab T4) a full run takes ~15 min; on CPU it is slow but works.
"""
from __future__ import annotations

import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data as D
from .models_scratch import CharCNN
from .normalize import normalize_token_for_lid, simple_tokenize
from .train_utils import fit, save_json, sent_metrics, set_seed, token_metrics
from .vocab import Vocab

RES = os.path.join(D.ROOT, "results")
MODELS = os.path.join(RES, "models")
MODEL_NAME = os.environ.get("HF_MODEL", "xlm-roberta-base")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 128
FREEZE_EMB = os.environ.get("HF_FREEZE_EMB", "1") == "1"   # set HF_FREEZE_EMB=0 on a GPU with enough memory
MAX_WORDS = 64
MAX_WORD_LEN = 16


def short(name):
    return name.split("/")[-1].replace("-", "")


# ================================================================== model
class HFMultiHead(nn.Module):
    def __init__(self, model_name=MODEL_NAME, n_tags=6, n_classes=2, n_chars=None, use_chars=False, dropout=0.1,
                 encoder=None, freeze_embeddings=FREEZE_EMB):
        super().__init__()
        from transformers import AutoModel
        self.encoder = encoder if encoder is not None else AutoModel.from_pretrained(model_name)
        if freeze_embeddings:
            # XLM-R's 250k x 768 word-embedding table is 192M of its 278M parameters.  Freezing it keeps
            # every Transformer layer trainable but cuts optimizer memory ~3x (needed on an 8 GB CPU box).
            self.encoder.embeddings.word_embeddings.weight.requires_grad_(False)
        H = self.encoder.config.hidden_size
        self.use_chars = use_chars
        extra = 0
        if use_chars:
            self.char = CharCNN(n_chars)
            extra = self.char.out_dim
        self.drop = nn.Dropout(dropout)
        self.lid_head = nn.Linear(H + extra, n_tags)
        self.sent_head = nn.Linear(H + extra, n_classes)

    def forward(self, input_ids, attention_mask, first_sub=None, char_ids=None, word_mask=None, task="lid"):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state   # (B,T,H)
        if task == "lid":
            # gather the FIRST sub-word of every word -> word-level representations (B,W,H)
            idx = first_sub.clamp(min=0).unsqueeze(-1).expand(-1, -1, h.size(-1))
            w = torch.gather(h, 1, idx)
            if self.use_chars:
                w = torch.cat([w, self.char(char_ids)], dim=-1)
            return self.lid_head(self.drop(w))                    # (B,W,n_tags)
        cls = h[:, 0]                                              # <s> / [CLS]
        if self.use_chars:
            c = self.char(char_ids)                                # (B,W,C)
            m = word_mask.unsqueeze(-1).float()
            cls = torch.cat([cls, (c * m).sum(1) / m.sum(1).clamp(min=1)], dim=-1)
        return self.sent_head(self.drop(cls))


# ================================================================ encoding
class Encoder:
    """Turns word lists into sub-word ids + first-sub-word index + char ids."""

    def __init__(self, tokenizer, char_vocab: Vocab | None):
        self.tok, self.cv = tokenizer, char_vocab

    def encode(self, words, max_len=MAX_LEN):
        words = words[:MAX_WORDS] or ["."]
        enc = self.tok(words, is_split_into_words=True, truncation=True, max_length=max_len)
        wid = enc.word_ids()
        first = [-1] * len(words)
        for pos, w in enumerate(wid):
            if w is not None and first[w] == -1:
                first[w] = pos
        n_kept = sum(f >= 0 for f in first)        # words fully truncated away are dropped
        chars = [self.cv.encode(list(w[:MAX_WORD_LEN])) if self.cv else [] for w in words[:n_kept]]
        return enc["input_ids"], first[:n_kept], chars


def collate_hf(items, pad_id):
    """items: (input_ids, first_sub, chars, label) ; label = list (lid) or int (sent)."""
    B = len(items)
    T = max(len(i[0]) for i in items); W = max(len(i[1]) for i in items)
    C = max([len(c) for i in items for c in i[2]] + [1])
    ids = torch.full((B, T), pad_id, dtype=torch.long); att = torch.zeros(B, T, dtype=torch.long)
    first = torch.zeros(B, W, dtype=torch.long); wmask = torch.zeros(B, W, dtype=torch.bool)
    chars = torch.zeros(B, W, C, dtype=torch.long)
    lid = isinstance(items[0][3], list)
    Y = torch.full((B, W), -100, dtype=torch.long) if lid else torch.zeros(B, dtype=torch.long)
    for b, (i, f, ch, y) in enumerate(items):
        ids[b, : len(i)] = torch.tensor(i); att[b, : len(i)] = 1
        first[b, : len(f)] = torch.tensor(f); wmask[b, : len(f)] = True
        for j, c in enumerate(ch):
            if c:
                chars[b, j, : len(c)] = torch.tensor(c)
        if lid:
            Y[b, : len(f)] = torch.tensor(y[: len(f)])
        else:
            Y[b] = y
    return {"input_ids": ids, "attention_mask": att, "first_sub": first, "word_mask": wmask, "char_ids": chars}, Y


def batches(items, bs, shuffle, pad_id):
    idx = list(range(len(items)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        X, Y = collate_hf([items[j] for j in idx[i: i + bs]], pad_id)
        yield {k: v.to(DEVICE) for k, v in X.items()}, Y.to(DEVICE)


def make_items(task, df, enc: Encoder, norm):
    out = []
    if task == "lid":
        for toks, tags in zip(df.tokens, df.tags):
            words = [normalize_token_for_lid(t) for t in toks] if norm else list(toks)
            i, f, c = enc.encode(words)
            out.append((i, f, c, list(tags)))
    else:
        col = "text_norm" if norm else "text"
        for text, y in zip(df[col], df.label):
            i, f, c = enc.encode(simple_tokenize(text))
            out.append((i, f, c, int(y)))
    return out


# ============================================================= evaluation
@torch.no_grad()
def evaluate(model, items, task, pad_id, bs=32):
    model.eval(); preds, probs, tot, n = [], [], 0.0, 0
    for X, Y in batches(items, bs, False, pad_id):
        out = model(**X, task=task)
        if task == "lid":
            tot += F.cross_entropy(out.reshape(-1, out.size(-1)), Y.reshape(-1), ignore_index=-100, reduction="sum").item()
            n += int((Y != -100).sum())
            p = out.argmax(-1).cpu()
            for b in range(p.size(0)):
                k = int((Y[b] != -100).sum()); preds.append(p[b, :k].tolist())
        else:
            tot += F.cross_entropy(out, Y, reduction="sum").item(); n += Y.size(0)
            pr = torch.softmax(out, -1).cpu(); preds += pr.argmax(-1).tolist(); probs += pr[:, 1].tolist()
    return preds, probs, tot / max(n, 1)


def _score(task, items, preds):
    if task == "lid":
        g = sum([it[3][: len(it[1])] for it in items], [])
        return token_metrics(g, sum(preds, []), D.LID_TAGS)
    return sent_metrics([it[3] for it in items], preds, D.SENT_LABELS)


# =================================================================== runs
def run_hf(tasks=("lid",), use_chars=False, norm=False, seed=42, epochs=5, bs=16, lr=2e-5, head_lr=1e-3,
           patience=2, model_name=MODEL_NAME, log=print, tag="", save_model=True):
    """tasks=('lid',) or ('sent',) -> Model 2 ;  tasks=('lid','sent') -> Model 3 (multitask)."""
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    data = {t: [D.load_split(t, s) for s in ("train", "val", "test")] for t in tasks}
    cv = None
    if use_chars:
        words = []
        for t in tasks:
            tr = data[t][0]
            words += [w for s in (tr.tokens if t == "lid" else tr.text.apply(simple_tokenize)) for w in s]
        cv = Vocab.build([[c for w in words for c in w[:MAX_WORD_LEN]]])
    enc = Encoder(tok, cv)
    items = {t: [make_items(t, d, enc, norm) for d in data[t]] for t in tasks}
    model = HFMultiHead(model_name, n_chars=len(cv) if cv else None, use_chars=use_chars).to(DEVICE)
    kind = "m3_mtl" if len(tasks) > 1 else f"m2_{tasks[0]}"
    name = f"{kind}_{short(model_name)}_char{int(use_chars)}_norm{int(norm)}{tag}"
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[{name}] device={DEVICE} params={sum(p.numel() for p in model.parameters()):,} trainable={n_train:,}")

    def train_batches():
        allb = [(t, b) for t in tasks for b in batches(items[t][0], bs, True, tok.pad_token_id)]
        random.shuffle(allb); return allb

    n_steps = epochs * sum((len(items[t][0]) + bs - 1) // bs for t in tasks)
    enc_params = [p for n_, p in model.named_parameters() if n_.startswith("encoder.") and p.requires_grad]
    head_params = [p for n_, p in model.named_parameters() if not n_.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": lr}, {"params": head_params, "lr": head_lr}], weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * n_steps), n_steps)

    def step(m, tb):
        t, (X, Y) = tb; out = m(**X, task=t)
        if t == "lid":
            return F.cross_entropy(out.reshape(-1, out.size(-1)), Y.reshape(-1), ignore_index=-100)
        return F.cross_entropy(out, Y)

    def val(m):
        scores, loss = {}, 0.0
        for t in tasks:
            p, _, l = evaluate(m, items[t][1], t, tok.pad_token_id)
            scores[t] = _score(t, items[t][1], p)["macro_f1"]; loss += l
        return {"loss": loss, "score": float(np.mean(list(scores.values()))), **scores}

    hist = fit(model, train_batches, val, step, epochs=epochs, optimizer=opt, scheduler=sched, patience=patience,
               log=log, ckpt_path=None)
    res = {"name": name, "model_name": model_name, "tasks": list(tasks), "use_chars": use_chars, "norm": norm,
           "history": hist, "n_params": sum(p.numel() for p in model.parameters()), "n_trainable": n_train,
           "frozen_word_embeddings": FREEZE_EMB, "device": str(DEVICE)}
    for t in tasks:
        t0 = time.time(); p, pr, _ = evaluate(model, items[t][2], t, tok.pad_token_id)
        res[f"inference_sec_{t}"] = time.time() - t0
        res[f"test_{t}"] = _score(t, items[t][2], p)
        te = data[t][2]
        if t == "lid":
            res["lid_predictions"] = [{"post_id": r.post_id, "sen_num": int(r.sen_num), "tokens": list(r.tokens)[: len(pp)],
                                       "gold": list(r.tags)[: len(pp)], "pred": pp} for r, pp in zip(te.itertuples(), p)]
        else:
            res["sent_predictions"] = [{"text": tx, "source": s, "gold": int(g), "pred": int(q), "prob_pos": float(pb)}
                                       for tx, s, g, q, pb in zip(te.text, te.source, te.label, p, pr)]
    save_json(res, os.path.join(RES, name + ".json"))
    if save_model:
        os.makedirs(os.path.join(MODELS, name), exist_ok=True)
        torch.save({"state": model.state_dict(), "cv": cv.state_dict() if cv else None, "model_name": model_name,
                    "use_chars": use_chars, "norm": norm, "tasks": list(tasks)}, os.path.join(MODELS, name, "model.pt"))
    return model, tok, enc, res


def load_hf(name):
    """Loads results/models/<name>/model.pt (full) or results/models/compact/<name>.pt (fp16, without the
    frozen word-embedding matrix, which is re-read from the pretrained xlm-roberta-base download)."""
    from transformers import AutoTokenizer
    full = os.path.join(MODELS, name, "model.pt")
    compact = os.path.join(MODELS, "compact", name + ".pt")
    compact8 = os.path.join(MODELS, "compact8", name + ".pt")
    path = next(p for p in (full, compact, compact8) if os.path.exists(p))
    ck = torch.load(path, map_location="cpu")
    if "state_q8" in ck:   # 8-bit file: weight matrices stored as int8 + one fp16 scale per row
        ck["state_delta"] = {k: (v["q"].float() * v["s"].float()) if isinstance(v, dict) else v
                             for k, v in ck.pop("state_q8").items()}
    cv = Vocab.from_state(ck["cv"]) if ck["cv"] else None
    m = HFMultiHead(ck["model_name"], n_chars=len(cv) if cv else None, use_chars=ck["use_chars"])
    if "state" in ck:
        m.load_state_dict(ck["state"])
    else:
        missing, unexpected = m.load_state_dict({k: v.float() for k, v in ck["state_delta"].items()}, strict=False)
        assert missing == ["encoder.embeddings.word_embeddings.weight"] and not unexpected, (missing, unexpected)
    m = m.to(DEVICE); m.eval()
    tok = AutoTokenizer.from_pretrained(ck["model_name"])
    return m, tok, Encoder(tok, cv), ck


@torch.no_grad()
def hf_predict(model, enc, words, task):
    i, f, c = enc.encode(words)
    X, _ = collate_hf([(i, f, c, [0] * len(f) if task == "lid" else 0)], enc.tok.pad_token_id)
    out = model(**{k: v.to(DEVICE) for k, v in X.items()}, task=task)
    if task == "lid":
        return [D.LID_TAGS[k] for k in out.argmax(-1)[0].tolist()]
    return torch.softmax(out, -1)[0].tolist()


def tokenizer_analysis(model_name=MODEL_NAME, n_examples=12):
    """How does the pretrained tokenizer split Arabic-script vs Arabizi vs English words?"""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    tr = D.load_split("lid", "train")
    rows = []
    for toks, tags in zip(tr.tokens, tr.tags):
        for w, t in zip(toks, tags):
            rows.append((D.LID_TAGS[t], w, len(tok.tokenize(w))))
    import pandas as pd
    df = pd.DataFrame(rows, columns=["tag", "word", "n_sub"])
    fert = df.groupby("tag").n_sub.agg(["mean", "median"]).round(2)
    fert["pct_single_piece"] = df.groupby("tag").n_sub.apply(lambda s: round((s == 1).mean() * 100, 1))
    ex = ["3ayez", "7aga", "gamda", "gedan", "ma3andon", "ba2olo", "wallahi", "inshallah", "كانت", "حاجة",
          "بالمدرسة", "movie", "subtweet", "jaza2er", "mabda2yan"]
    splits = {w: tok.tokenize(w) for w in ex}
    unk = {t: float((df[df.tag == t].word.apply(lambda w: tok.unk_token in tok.tokenize(w))).mean()) for t in D.LID_TAGS}
    return fert, splits, unk
