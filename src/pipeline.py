"""End-to-end analyzer: text -> token language tags, normalised text, sentiment.

    from src.pipeline import Analyzer
    a = Analyzer("m1")            # "m1" (scratch), "m2" (separate XLM-R) or "m3" (multitask XLM-R)
    a("el movie كانت gamda gedan")
"""
from __future__ import annotations

import glob
import os

import torch

from . import data as D
from . import exp_scratch as E
from .normalize import normalize_sentence, normalize_token_for_lid, simple_tokenize

MODELS = E.MODELS


def _hf_names(pattern):
    full = [os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(MODELS, pattern, "model.pt"))]
    compact = [os.path.basename(p)[:-3] for p in glob.glob(os.path.join(MODELS, "compact", pattern + ".pt"))
               + glob.glob(os.path.join(MODELS, "compact8", pattern + ".pt"))]
    return sorted(set(full + compact))


def available():
    out = {"m1": os.path.exists(os.path.join(MODELS, "m1_lid_char1_norm0_full.pt"))}
    out["m2"] = bool(_hf_names("m2_lid_*_char0_norm0")) and bool(_hf_names("m2_sent_*_char0_norm0"))
    out["m3"] = bool(_hf_names("m3_mtl_*_char0_norm0"))
    return out


class Analyzer:
    def __init__(self, which="m1"):
        self.which = which
        self.tm, self.sv, self.tv = E.load_translit()        # scratch transliterator is shared
        if which == "m1":
            self.lid, self.wv, self.cv, self.lid_norm = E.load_lid_tagger("m1_lid_char1_norm0")
            from .models_scratch import ScratchClassifier, ScratchEncoderBackbone
            from .vocab import Vocab
            ck = torch.load(os.path.join(MODELS, "m1_sent_char1_norm0_full.pt"))
            self.swv, self.scv = Vocab.from_state(ck["wv"]), Vocab.from_state(ck["cv"])
            self.sent = ScratchClassifier(ScratchEncoderBackbone(len(self.swv), len(self.scv), use_chars=True), 2)
            self.sent.load_state_dict(ck["model"]); self.sent.eval()
        else:
            from . import exp_hf as H
            self.H = H
            if which == "m2":
                ln, sn = _hf_names("m2_lid_*_char0_norm0")[0], _hf_names("m2_sent_*_char0_norm0")[0]
                self.lid, _, self.enc, _ = H.load_hf(ln)
                self.sent, _, self.senc, _ = H.load_hf(sn)
            else:
                mn = _hf_names("m3_mtl_*_char0_norm0")[0]
                self.lid, _, self.enc, _ = H.load_hf(mn)
                self.sent, self.senc = self.lid, self.enc

    @torch.no_grad()
    def __call__(self, text: str):
        toks = simple_tokenize(text)
        if not toks:
            return {"tokens": [], "tags": [], "normalized": "", "sentiment": None, "p_positive": None}
        if self.which == "m1":
            tags = E.tag_sentences(self.lid, self.wv, self.cv, [toks], norm=self.lid_norm)[0]
            W, Ch, _ = E.collate([(*E.encode_tokens(toks[: E.MAX_SENT_LEN], self.swv, self.scv), 0)])
            p = torch.softmax(self.sent(W, Ch), -1)[0, 1].item()
        else:
            tags = self.H.hf_predict(self.lid, self.enc, toks, "lid")
            p = self.H.hf_predict(self.sent, self.senc, toks, "sent")[1]
        tags = tags + ["other"] * (len(toks) - len(tags))
        norm, changes = normalize_sentence(toks, tags, lambda ws: E.transliterate_words(self.tm, self.sv, self.tv, ws))
        return {"tokens": toks, "tags": tags, "normalized": " ".join(norm), "changes": changes,
                "sentiment": "positive" if p >= 0.5 else "negative", "p_positive": round(float(p), 3)}
