"""Documentation-grounded help chatbot (bonus 5.2): retrieval-augmented, extractive.

Knowledge base : docs/APP_DOCUMENTATION.md, split into one chunk per '##' section.
Retriever      : BM25 (implemented here, k1=1.5, b=0.75) over lower-cased word tokens.
Generator      : extractive — the answer is built ONLY from sentences of the retrieved sections
                 (the sentences with the highest query-term overlap), so it is grounded by construction.
                 If no section scores above a threshold, the bot says the docs do not cover it.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(ROOT, "docs", "APP_DOCUMENTATION.md")
STOP = set("a an the is are was were be to of and or in on for with by it its this that what how do does can i you "
           "my me which when where why who as at from there their them they not no if then than so".split())
WORD = re.compile(r"[a-z0-9\u0600-\u06FF]+")


def stem(w):
    for suf in ("ing", "est", "ed", "er", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def toks(text):
    return [stem(w) for w in WORD.findall(text.lower()) if w not in STOP]


def load_chunks(path=DOC):
    chunks, title, buf = [], None, []
    for line in open(path, encoding="utf-8"):
        if line.startswith("## "):
            if title:
                chunks.append((title, " ".join(buf).strip()))
            title, buf = line[3:].strip(), []
        elif title and line.strip():
            buf.append(line.strip())
    if title:
        chunks.append((title, " ".join(buf).strip()))
    return chunks


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [toks(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(w for d in self.docs for w in set(d))
        N = len(self.docs)
        self.idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def score(self, q):
        qs = toks(q); out = []
        for tf, d in zip(self.tf, self.docs):
            s = 0.0
            for w in qs:
                if w in tf:
                    s += self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append(s)
        return out


class DocBot:
    def __init__(self, path=DOC, threshold=1.2):
        self.chunks = load_chunks(path)
        # title is repeated so that section names weigh more in retrieval
        self.bm25 = BM25([f"{t} {t} {c}" for t, c in self.chunks])
        self.threshold = threshold

    def retrieve(self, q, k=2):
        sc = self.bm25.score(q)
        order = sorted(range(len(sc)), key=lambda i: -sc[i])[:k]
        return [(self.chunks[i][0], self.chunks[i][1], sc[i]) for i in order]

    def answer(self, q, k=2, n_sent=3):
        hits = self.retrieve(q, k)
        if not hits or hits[0][2] < self.threshold:
            return {"answer": "I could not find this in the application documentation. Try asking about "
                              "models, language tags, normalisation, sentiment, starting the app or limitations.",
                    "sources": hits}
        qs = set(toks(q)); cands = []
        for rank, (title, text, s) in enumerate(hits):
            if s < self.threshold:
                continue
            for j, sent in enumerate(re.split(r"(?<=[.!?])\s+", text)):
                overlap = len(qs & set(toks(sent)))
                cands.append((overlap + (0.5 if rank == 0 else 0) - 0.01 * j, rank, j, sent))
        best = sorted(cands, key=lambda c: -c[0])[:n_sent]
        best = sorted(best, key=lambda c: (c[1], c[2]))        # keep document order
        return {"answer": " ".join(c[3] for c in best), "sources": hits}


if __name__ == "__main__":
    bot = DocBot()
    for q in ["How do I start the app?", "What does the yellow colour mean?", "Which model is the fastest?",
              "Is there a neutral sentiment class?", "Why are French words tagged wrong?", "What is the capital of Peru?"]:
        a = bot.answer(q)
        print("Q:", q); print("A:", a["answer"]); print("   sources:", [(t, round(s, 2)) for t, _, s in a["sources"]]); print()
