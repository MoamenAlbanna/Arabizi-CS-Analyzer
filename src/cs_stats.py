"""Code-switching statistics used in EDA and error analysis."""
from __future__ import annotations

from collections import Counter

LANG_TAGS = {"arabizi", "english", "french", "arabic"}   # 'shared' and 'other' are language-neutral
ID2TAG = ["arabizi", "english", "french", "arabic", "shared", "other"]
# For switch detection Arabizi and Arabic-script count as the same *language* (Arabic) in different scripts.
LANG_OF = {"arabizi": "ar", "arabic": "ar", "english": "en", "french": "fr"}


def _names(tags):
    return [ID2TAG[t] if isinstance(t, int) else t for t in tags]


def switch_points(tags, by_script=True):
    """Indices i where token i's language differs from the previous *language* token.
    by_script=True treats Arabizi vs Arabic-script as a switch too."""
    tags = _names(tags); prev = None; pts = []
    for i, t in enumerate(tags):
        if t not in LANG_TAGS:
            continue
        key = t if by_script else LANG_OF[t]
        if prev is not None and key != prev:
            pts.append(i)
        prev = key
    return pts


def cmi(tags):
    """Code-Mixing Index (Das & Gambäck 2014): 100 * (1 - max_lang / (N - U)); 0 = monolingual."""
    tags = _names(tags); lang = [t for t in tags if t in LANG_TAGS]
    if not lang:
        return 0.0
    return 100.0 * (1 - Counter(lang).most_common(1)[0][1] / len(lang))


def dominant(tags):
    lang = [t for t in _names(tags) if t in LANG_TAGS]
    return Counter(lang).most_common(1)[0][0] if lang else "none"


def token_context(df):
    """For every token of a LID dataframe (post_id, sen_num, tags) return a context label:
       'switch_point'   - the token itself starts an intra-sentential switch
       'intra_cs_sent'  - token in a sentence that contains a switch (but not at the switch point)
       'inter_sentence' - sentence is monolingual, but its language differs from the previous
                          sentence of the same post (switch between sentences)
       'monolingual'    - none of the above
    Returns list (per sentence) of lists of labels."""
    out = []
    prev_dom = {}
    order = df.sort_values(["post_id", "sen_num"]).index
    labels = {}
    for idx in order:
        r = df.loc[idx]
        tags = r["gold"] if "gold" in r else r["tags"]
        sp = set(switch_points(tags))
        dom = dominant(tags)
        p = prev_dom.get(r["post_id"])
        inter = (not sp) and p is not None and dom != "none" and p != "none" and dom != p
        lab = []
        for i in range(len(tags)):
            if i in sp:
                lab.append("switch_point")
            elif sp:
                lab.append("intra_cs_sent")
            elif inter:
                lab.append("inter_sentence")
            else:
                lab.append("monolingual")
        labels[idx] = lab
        if dom != "none":
            prev_dom[r["post_id"]] = dom
    return [labels[i] for i in df.index]
