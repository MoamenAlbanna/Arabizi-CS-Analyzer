"""Script & variant normalisation for Arabic / Arabizi (Franco) / English mixed text.

Design principle (project brief 4.2): never normalise blindly.  Every rule is applied only
to the token type it is meant for:

* Arabic-script tokens  -> orthographic normalisation (diacritics, tatweel, alef/yaa variants,
                           elongation) + lookup of English written in Arabic letters.
* Arabizi (Franco)      -> canonicalisation (lower-case, elongation, Franco digit variants
                           like 7' -> 5) and, optionally, transliteration to Arabic script.
* English / French / other -> left untouched except elongation ("soooo" -> "soo").

Two transliterators are provided:
  - `rule_transliterate`  : deterministic character-mapping baseline (always available)
  - neural transliterator : the from-scratch Transformer encoder-decoder trained on DODa
                            (see src/scratch_transformer.py and scripts/train_translit.py)
"""
from __future__ import annotations

import re

AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL = "\u0640"
ELONG = re.compile(r"(.)\1{2,}")          # 3+ repeats -> 2 (keeps emphasis signal, kills sparsity)
AR_CHARS = re.compile(r"[\u0600-\u06FF]")
LATIN = re.compile(r"[A-Za-z]")
FRANCO_DIGIT = re.compile(r"[a-z][2356789]|[2356789][a-z]")

# English (and French) words commonly written in Arabic letters -> Latin form
ARABIZED_ENGLISH = {
    "اوكي": "ok", "أوكي": "ok", "اوك": "ok", "سوري": "sorry", "ميرسي": "merci", "باي": "bye",
    "هاي": "hi", "هالو": "hello", "برو": "bro", "بليز": "please", "فيسبوك": "facebook",
    "فيس": "face", "تويتر": "twitter", "انستا": "insta", "يوتيوب": "youtube", "لايك": "like",
    "شير": "share", "بوست": "post", "كومنت": "comment", "ستوري": "story", "موبايل": "mobile",
    "لابتوب": "laptop", "كمبيوتر": "computer", "اونلاين": "online", "ميتنج": "meeting",
    "ديدلاين": "deadline", "بيبي": "baby", "تيم": "team", "ماتش": "match", "جيم": "game",
    "فيلم": "film", "موفي": "movie", "سيلفي": "selfie", "واي": "why", "نايس": "nice",
    "كول": "cool", "سبيشل": "special", "تشات": "chat", "براند": "brand", "ويكند": "weekend",
}

# Very frequent Arabizi function words: their spelling is fixed, so a lexicon is safer than any model.
FUNCTION_WORDS = {
    "el": "ال", "al": "ال", "il": "ال", "l": "ل", "w": "و", "we": "و", "wa": "و", "ya": "يا", "ana": "انا",
    "enta": "انت", "enti": "انتي", "inta": "انت", "howa": "هو", "heya": "هي", "hiya": "هي", "e7na": "احنا",
    "fe": "في", "fi": "في", "f": "ف", "b": "ب", "bel": "بال", "bil": "بال", "fel": "في ال", "men": "من",
    "mn": "من", "min": "من", "3ala": "على", "3al": "عال", "3an": "عن", "ma": "ما", "la": "لا", "msh": "مش",
    "mesh": "مش", "mish": "مش", "bas": "بس", "keda": "كده", "kda": "كده", "da": "ده", "di": "دي", "dah": "ده",
    "eh": "ايه", "eih": "ايه", "shu": "شو", "shou": "شو", "chou": "شو", "kol": "كل", "kul": "كل",
    "wala": "ولا", "walla": "ولا", "wallah": "والله", "wallahi": "والله", "inshallah": "ان شاء الله",
    "yalla": "يلا", "ya3ni": "يعني", "ya3ne": "يعني", "gedan": "جدا", "awi": "اوي", "2awi": "اوي",
    "3am": "عم", "lal": "لل", "lel": "لل", "illi": "اللي", "elli": "اللي", "ely": "اللي",
}

# Franco digit conventions.  Apostrophe/dot variants are folded onto the single-digit form.
FRANCO_VARIANTS = [("7'", "5"), ("3'", "8")]

# Greedy longest-match table for the rule-based transliterator
RULES = [
    ("sh", "ش"), ("ch", "ش"), ("kh", "خ"), ("gh", "غ"), ("th", "ث"), ("dh", "ذ"),
    ("ou", "و"), ("oo", "و"), ("ee", "ي"), ("ii", "ي"), ("aa", "ا"), ("ei", "ي"), ("ai", "اي"),
    ("2", "ء"), ("3", "ع"), ("5", "خ"), ("6", "ط"), ("7", "ح"), ("8", "غ"), ("9", "ق"),
    ("a", "ا"), ("b", "ب"), ("c", "ك"), ("d", "د"), ("e", ""), ("f", "ف"), ("g", "ج"),
    ("h", "ه"), ("i", "ي"), ("j", "ج"), ("k", "ك"), ("l", "ل"), ("m", "م"), ("n", "ن"),
    ("o", "و"), ("p", "ب"), ("q", "ق"), ("r", "ر"), ("s", "س"), ("t", "ت"), ("u", "و"),
    ("v", "ف"), ("w", "و"), ("x", "كس"), ("y", "ي"), ("z", "ز"),
]


def is_arabic_script(tok: str) -> bool:
    return bool(AR_CHARS.search(tok)) and not LATIN.search(tok)


def looks_like_franco(tok: str) -> bool:
    """Heuristic: Latin letters mixed with Franco digits (3ayez, 7aga, ba2olo)."""
    return bool(FRANCO_DIGIT.search(tok.lower()))


def de_elongate(tok: str) -> str:
    return ELONG.sub(r"\1\1", tok)


def normalize_arabic(tok: str) -> str:
    t = AR_DIACRITICS.sub("", tok).replace(TATWEEL, "")
    t = re.sub("[إأآٱ]", "ا", t)
    t = t.replace("ى", "ي")
    if re.fullmatch("ه{3,}", t):
        return "ههه"                       # laughter: keep as a single canonical token
    t = ELONG.sub(r"\1", t)               # Arabic elongation is purely expressive
    return t


def canon_arabizi(tok: str) -> str:
    t = tok.lower()
    for a, b in FRANCO_VARIANTS:
        t = t.replace(a, b)
    t = de_elongate(t)
    return t


def normalize_token_for_lid(tok: str) -> str:
    """Tag-agnostic normalisation applied *before* language identification.
    It must not depend on the (unknown) tag, so it is deliberately conservative."""
    if is_arabic_script(tok):
        return normalize_arabic(tok)
    if LATIN.search(tok):
        return canon_arabizi(tok)        # lower-case + elongation + Franco variants
    return tok


def prepare_for_neural(tok: str) -> str:
    """The neural transliterator was trained on Moroccan Darija, where 'g' is rare; in Egyptian and
    Levantine Arabizi 'g' is ج (gamda, 7aga), which DODa spells with 'j'."""
    return canon_arabizi(tok).replace("g", "j")


def rule_transliterate(tok: str) -> str:
    t = canon_arabizi(tok)
    out, i = [], 0
    # word-initial vowel -> alef ;  word-final 'a'/'ah'/'eh' -> taa marbuta-ish 'ة' kept as 'ه/ة'
    if t and t[0] in "aeiou":
        out.append("ا")
        i = 1 if t[0] in "ae" else 0
    while i < len(t):
        for src, tgt in RULES:
            if t.startswith(src, i):
                out.append(tgt); i += len(src); break
        else:
            i += 1                       # drop unknown chars (apostrophes etc.)
    res = "".join(out)
    if t.endswith("a") and len(t) > 3:
        res = res[:-1] + "ة"
    return res


def normalize_sentence(tokens, tags, transliterate=None):
    """Full normalisation given language tags (gold or predicted).

    tags use the LID label names ('arabizi', 'english', ...).
    transliterate: callable(list[str]) -> list[str]; defaults to the rule-based one.
    Returns (normalised_tokens, list_of_changes).
    """
    if transliterate is None:
        transliterate = lambda ws: [rule_transliterate(w) for w in ws]
    out = list(tokens)
    franco_idx = [i for i, (t, g) in enumerate(zip(tokens, tags)) if g == "arabizi" and LATIN.search(t)]
    lex = [i for i in franco_idx if canon_arabizi(tokens[i]) in FUNCTION_WORDS]
    rest = [i for i in franco_idx if i not in lex]
    for i in lex:
        out[i] = FUNCTION_WORDS[canon_arabizi(tokens[i])]
    if rest:
        trans = transliterate([prepare_for_neural(tokens[i]) for i in rest])
        for i, tr in zip(rest, trans):
            out[i] = tr
    for i, (t, g) in enumerate(zip(tokens, tags)):
        if i in franco_idx:
            continue
        if is_arabic_script(t):
            n = normalize_arabic(t)
            out[i] = ARABIZED_ENGLISH.get(n, n)      # English written in Arabic letters
        elif g in ("english", "french"):
            out[i] = de_elongate(t)
    changes = [(a, b) for a, b in zip(tokens, out) if a != b]
    return out, changes


TOKEN_RE = re.compile(r"[\w']+|[^\w\s]", re.UNICODE)


def simple_tokenize(text: str):
    """Whitespace/punctuation tokeniser that keeps Franco digits inside words (3ayez, 7aga)."""
    return TOKEN_RE.findall(text)
