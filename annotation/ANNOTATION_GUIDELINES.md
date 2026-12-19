# Annotation Guidelines — Self-Annotated Code-Switching Sample

**Goal.** Build a small, independently annotated test sample (150 sentences, ≈2,050 tokens) of Arabizi / English / French / Arabic-script social-media text, to check how the trained models behave on data they have never seen (new users, new threads).

**Source.** Public Reddit sentences from the raw, *unlabelled* part of the Shehadi & Wintner (2022) corpus (`arabizi-reddit_new.csv`). Sentences whose post appears in the gold LID corpus were removed, so the sample never overlaps the training/test data. Sentences were sampled at random (seed 7) among those that the corpus' automatic tagger marked as containing Arabizi **and** another language, with 5–25 tokens.

**Files.**
| File | One row per | Fill in |
|---|---|---|
| `self_annotation_sample_tokens.csv` | token | `annotator_A`, `annotator_B` (language tag); `normalized_form` for Arabizi tokens (optional, Arabic script) |
| `self_annotation_sample_sentences.csv` | sentence | `sentiment_A`, `sentiment_B` (`positive` / `negative` / `neutral`) |

The column `auto_tag` is the automatic tag supplied with the raw corpus. **Annotators must not copy it** — hide the column (or annotate in a copy without it) so that it does not bias you. It is kept only so that we can later measure how good the corpus' own automatic tags are.

Two team members annotate **independently** (A and B). Disagreements are discussed afterwards and a final adjudicated label is written in a new column `final`. Report Cohen's κ *before* adjudication (`python annotation/agreement.py`).

---

## 1. Token-level language tags

| Tag | Use for | Examples |
|---|---|---|
| `arabizi` | Arabic (any dialect) written in Latin letters, with or without Franco digits; includes Arabic function words and clitics in Latin script | *3ayez, 7aga, ma3ak, la2, ana, el, w, bas, mish, yalla* |
| `english` | English words, incl. social-media variants: misspellings, abbreviations, letter repetition | *the, idiot, trust, plz, idk, sooo, cuuute* |
| `french` | French words, with the same social-media tolerance | *merci, vraiment, c'est, trop* |
| `arabic` | Any word written in Arabic script — Arabic **or** English/French written in Arabic letters (note the latter in a comment) | *كانت, حاجة, اوكي, موفي* |
| `shared` | Named entities and words that plausibly belong to more than one mental lexicon: place/person/brand names, religious formulae used across languages | *Lebanon/Lubnan, Beirut, Allah, Ramadan, Hezbollah, Facebook* |
| `other` | Punctuation, numbers, emoji, URLs, laughter strings, words of any other language | *. , ? 😂 700k hahaha lol(?)* |

**Decision rules (apply in order).**
1. **Script first.** Any token containing Arabic letters → `arabic` (unless it is punctuation/emoji only).
2. **Intra-word switching** (*ba-act*, *el-party*, *bel-weekend*): tag by the *stem*; the Arabizi clitic does not change the tag → `english`. If the token is written as two tokens (*el party*), tag each separately.
3. **Borrowings.** A foreign word fully adapted into Arabic morphology (*nishar*, *ba3mel share*) → `arabizi` for the adapted form; an unadapted foreign word inside an Arabic sentence (*balcon*) → its source language.
4. **Ambiguous short words** (*a, la, ma, ya, w, b*): decide from context. *ya* before a name → `arabizi`; *la* in a French phrase → `french`.
5. **Laughter** (*hahaha, hhhh, lol*) → `other`; English acronyms with lexical meaning (*idk, btw*) → `english`.
6. When genuinely undecidable, choose the tag of the surrounding words and add `?` in a comment column.

## 2. Normalised form (optional)
For each `arabizi` token, write the most natural **Arabic-script** spelling in the speaker's dialect (*7aga → حاجة, ma3ak → معك, la2 → لأ*). Do not translate; transliterate. Leave empty if unsure.

## 3. Sentence sentiment
* `positive` — praise, joy, affection, approval, humour that is clearly friendly.
* `negative` — insult, anger, complaint, sarcasm that criticises, sadness.
* `neutral` — information, questions, or mixed/unclear polarity.
Judge the *writer's* attitude, not the topic (a neutral report about a war is `neutral`). Insults are `negative` even when mixed with laughter.

## 4. Agreement
Run `python annotation/agreement.py` after both annotators finish. It reports token-level Cohen's κ, per-tag agreement, sentence-level κ for sentiment, and agreement of each annotator with the corpus' automatic tags. Target κ ≥ 0.80 for language tags; κ for sentiment is typically lower (0.6–0.7).

## 5. Ethics
Texts are public posts; usernames are not stored. Offensive content is kept for realism but must not be redistributed outside the course. If the sample is released (research bonus 5.3), release only the post IDs plus labels, as the original corpus does.

## 6. Faster option: model-assisted annotation
`self_annotation_sample_tokens_prefilled.csv` has a column `model3_suggestion`: the tag our best model (Model 3) predicts for each word. Model 3 matches the corpus's own automatic tags on 91.6 % of these words (κ = 0.84), so most suggestions only need confirming.

To keep the agreement score honest:
- **Annotator A** may start from the suggestions: copy `model3_suggestion` into `annotator_A`, then read every row and correct what is wrong (about 30 minutes).
- **Annotator B** must label **without** the suggestions: hide `model3_suggestion` and `auto_tag` and fill `annotator_B` from scratch. Otherwise both annotators copy the same model and κ is meaningless.
- In the report, say that annotator A was model-assisted and annotator B was not.

`agreement.py` and `scripts/eval_self_annotated.py` read the prefilled file automatically when it exists.
