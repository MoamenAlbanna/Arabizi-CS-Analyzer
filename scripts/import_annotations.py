"""Copy the team's annotation workbooks into the sample CSVs.
    python -m scripts.import_annotations <annotator_A.xlsx> <annotator_B.xlsx>
Words-sheet rows carry hidden _item/_tok ids, so the order of rows in the workbook does not matter."""
import os
import sys

import pandas as pd

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "annotation")
TOK = os.path.join(HERE, "self_annotation_sample_tokens_prefilled.csv")
SEN = os.path.join(HERE, "self_annotation_sample_sentences.csv")
SENT_MAP = {"positive": "positive", "negative": "negative", "neutral": "neutral"}


def read(xlsx):
    w = pd.read_excel(xlsx, "Words")
    w = w[pd.to_numeric(w["_item"], errors="coerce").notna()]
    tags = {(int(r._item), int(r._tok)): str(r["YOUR TAG"]).strip() for _, r in w.iterrows() if pd.notna(r["YOUR TAG"])}
    s = pd.read_excel(xlsx, "Sentences")
    sent = {int(r._item): SENT_MAP[str(r["YOUR SENTIMENT"]).strip()] for _, r in s.iterrows() if pd.notna(r["YOUR SENTIMENT"])}
    return tags, sent


def main(a_path, b_path):
    tok = pd.read_csv(TOK, dtype=str, keep_default_na=False)
    sen = pd.read_csv(SEN, dtype=str, keep_default_na=False)
    for col, path in (("A", a_path), ("B", b_path)):
        tags, sent = read(path)
        tok[f"annotator_{col}"] = [tags.get((int(i), int(t)), "") for i, t in zip(tok.item_id, tok.tok_idx)]
        sen[f"sentiment_{col}"] = [sent.get(int(i), "") for i in sen.item_id]
        print(f"annotator {col}: {len(tags)} tokens, {len(sent)} sentences from {os.path.basename(path)}")
    tok.to_csv(TOK, index=False)
    sen.to_csv(SEN, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
