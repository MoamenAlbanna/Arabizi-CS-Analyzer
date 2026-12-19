"""Tokenisation & vocabularies for the from-scratch models (Model 1).

* Word level : the corpus is already word-tokenised (LID); for raw sentences we use
               `normalize.simple_tokenize`, which keeps Franco digits inside words (3ayez).
* Char level : every word is also a sequence of characters -> char-CNN features.  This is the
               main defence against the huge out-of-vocabulary rate of Arabizi spelling.
Special tokens: <pad>=0, <unk>=1, <bos>=2, <eos>=3.
"""
from __future__ import annotations

from collections import Counter

PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"
SPECIALS = [PAD, UNK, BOS, EOS]


class Vocab:
    def __init__(self, counter: Counter | None = None, min_freq: int = 1, max_size: int | None = None):
        self.itos = list(SPECIALS)
        if counter:
            for tok, c in counter.most_common(max_size):
                if c >= min_freq and tok not in SPECIALS:
                    self.itos.append(tok)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @classmethod
    def build(cls, sequences, min_freq=1, max_size=None, lower=False):
        cnt = Counter(t.lower() if lower else t for seq in sequences for t in seq)
        v = cls(cnt, min_freq, max_size)
        v.lower = lower
        return v

    lower = False
    pad_id, unk_id, bos_id, eos_id = 0, 1, 2, 3

    def __len__(self):
        return len(self.itos)

    def encode(self, seq, add_bos=False, add_eos=False):
        ids = [self.stoi.get(t.lower() if self.lower else t, self.unk_id) for t in seq]
        return ([self.bos_id] if add_bos else []) + ids + ([self.eos_id] if add_eos else [])

    def decode(self, ids, strip=True):
        out = []
        for i in ids:
            if strip and i == self.eos_id:
                break
            if strip and i in (self.pad_id, self.bos_id):
                continue
            out.append(self.itos[i])
        return out

    def oov_rate(self, sequences):
        toks = [t.lower() if self.lower else t for s in sequences for t in s]
        return sum(t not in self.stoi for t in toks) / max(1, len(toks))

    def state_dict(self):
        return {"itos": self.itos, "lower": self.lower}

    @classmethod
    def from_state(cls, st):
        v = cls()
        v.itos, v.lower = st["itos"], st["lower"]
        v.stoi = {t: i for i, t in enumerate(v.itos)}
        return v
