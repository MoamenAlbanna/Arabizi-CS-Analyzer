from scripts.nbtools import build

cells = [
r'''MD:
# 01 — Dataset Exploration, Cleaning, Preprocessing & Tokenisation
**Project:** Cross-Lingual Code-Switching Analyzer (Option 1) — Arabizi / Arabic / English / French social-media text.

This notebook covers project requirements **4.1 (dataset selection & exploration)**, **4.2 (preprocessing)** and **4.3 (tokenisation, traditional side)**.

| Purpose | Dataset | Size | Licence / citation |
|---|---|---|---|
| Word-level language ID | Shehadi & Wintner (2022), *Identifying Code-switching in Arabizi* (Reddit + Twitter, Lebanese/Egyptian/other dialects) | 2,642 sentences, 29,810 tokens | cite WANLP 2022 |
| Sentiment (Arabizi) | TUNIZI — Tunisian Arabizi YouTube comments | 3,000 comments, pos/neg | Fourati et al., 2020 |
| Sentiment (Arabic script) | ASTD — Egyptian Arabic tweets, POS/NEG subset | 2,483 tweets | Nabil et al., 2015 (GPL-2.0) |
| Transliteration (normalisation) | DODa — Darija Open Dataset, Latin ↔ Arabic word pairs | ≈53.8k pairs | Outchakoucht & Es-Samaali (CC BY-NC 4.0) |

**Tag set** (from the corpus paper): `0 arabizi`, `1 english`, `2 french`, `3 arabic` (Arabic script), `4 shared` (named entities / words belonging to several lexicons, e.g. *Allah, Lubnan*), `5 other` (punctuation, numbers, emoji, other languages). This maps onto the brief's "Arabic / English / other-NE" scheme while also keeping the **script** distinction (Arabizi vs Arabic script) that we need for normalisation and error analysis.
''',
r'''import sys, os, json, re
sys.path.insert(0, os.path.abspath('..'))
from collections import Counter
import numpy as np, pandas as pd, matplotlib.pyplot as plt
%matplotlib inline
from src import data as D, plotstyle as PS
from src.cs_stats import switch_points, cmi, dominant
from src.normalize import *
FIG = '../results/figures'; os.makedirs(FIG, exist_ok=True)
pd.set_option('display.max_colwidth', 120)''',
r'''MD:
## 1. Load the raw LID corpus and check data quality
We read with `na_filter=False`: the Arabizi word **"na"** (and "nan") would otherwise silently become a missing value — a classic pandas trap on this kind of data.''',
r'''raw = D.load_lid_raw()
print(raw.shape); display(raw.head(8))
rep = D.lid_quality_report(raw); rep''',
r'''# What exactly is malformed?
print("empty token rows:"); display(raw[raw.token.str.strip()==''])
s = raw.groupby(['sen_id','sen_num'], sort=False).token.apply(' '.join)
dups = s[s.duplicated(keep=False)]
print("duplicated sentences (same text under different ids):"); display(dups.sort_values().head(10))
# tokens with odd formatting: zero-width joiners, URLs, mentions
odd = raw[raw.token.str.contains('\u200d|http|@', regex=True)]
print('tokens with ZWJ / URL / mention:', len(odd)); display(odd.head())''',
r'''MD:
**Findings.** No missing tags and no out-of-range labels; 1 empty token (dropped); 5 duplicated sentences (4 identical text+tag pairs dropped — keeping one copy so the same sentence cannot appear in both train and test). Usernames/URLs were already anonymised by the corpus authors.

## 2. Build sentences and split **by post**
Several sentences come from the same post (`sen_id`). Splitting at sentence level would leak a user's vocabulary and topic into the test set, so we use a **grouped 80/10/10 split on the post id** (seed 42).''',
r'''rep_all = json.load(open('../data/processed/data_report.json'))
pd.DataFrame(rep_all['lid'], index=['value']).T''',
r'''tr, va, te = (D.load_split('lid', s) for s in ('train','val','test'))
allS = pd.concat([tr.assign(split='train'), va.assign(split='val'), te.assign(split='test')], ignore_index=True)
allS['tagnames'] = allS.tags.apply(lambda t: [D.LID_TAGS[i] for i in t])
tok = allS.explode(['tokens','tagnames']).reset_index(drop=True)
ct = pd.crosstab(tok.tagnames, tok.split, normalize='columns').loc[D.LID_TAGS]*100
ct.round(2)''',
r'''MD:
## 3. Visual exploration''',
r'''fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
cnt = tok.tagnames.value_counts().reindex(D.LID_TAGS)
axes[0].barh(cnt.index[::-1], cnt.values[::-1], color=PS.SERIES[0], height=.6)
for y, v in enumerate(cnt.values[::-1]): axes[0].text(v + 150, y, f'{v:,}', va='center', color=PS.INK2, fontsize=9)
axes[0].set_title('Tokens per language tag (whole corpus)'); axes[0].set_xlabel('tokens'); axes[0].grid(axis='y', visible=False)
bysrc = pd.crosstab(tok.tagnames, tok.source, normalize='columns').loc[D.LID_TAGS]*100
x = np.arange(len(D.LID_TAGS)); w = .38
for k,(src,c) in enumerate(zip(bysrc.columns, PS.SERIES)):
    axes[1].bar(x + (k-.5)*w, bysrc[src], w-.04, label=src, color=c)
axes[1].set_xticks(x, D.LID_TAGS, rotation=20); axes[1].set_ylabel('% of tokens'); axes[1].set_title('Tag distribution by source'); axes[1].legend()
plt.tight_layout(); plt.savefig(f'{FIG}/eda_tag_distribution.png'); plt.show()''',
r'''allS['n_tok'] = allS.tokens.apply(len)
allS['n_switch'] = allS.tags.apply(lambda t: len(switch_points(t)))
allS['cmi'] = allS.tags.apply(cmi)
allS['dominant'] = allS.tags.apply(dominant)
langs = allS.tagnames.apply(lambda t: tuple(sorted(set(t) & {'arabizi','english','french','arabic'})))
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
axes[0].hist(allS.n_tok.clip(upper=60), bins=30, color=PS.SERIES[0], edgecolor='white')
axes[0].set_title('Sentence length (tokens, clipped at 60)'); axes[0].set_xlabel('tokens')
sw = allS.n_switch.clip(upper=6).value_counts().sort_index()
axes[1].bar([str(i) if i<6 else '6+' for i in sw.index], sw.values, color=PS.SERIES[0], width=.6)
axes[1].set_title('Intra-sentential switch points per sentence'); axes[1].set_xlabel('switch points')
combo = langs.apply(lambda t: '+'.join(t) if t else 'none').value_counts().head(8)
axes[2].barh(combo.index[::-1], combo.values[::-1], color=PS.SERIES[0], height=.6)
axes[2].set_title('Languages present in a sentence'); axes[2].grid(axis='y', visible=False)
plt.tight_layout(); plt.savefig(f'{FIG}/eda_switching.png'); plt.show()
print(f"sentences with >=1 intra-sentential switch: {(allS.n_switch>0).mean():.1%}")
print(f"mean CMI over code-mixed sentences: {allS.loc[allS.cmi>0,'cmi'].mean():.1f}")''',
r'''MD:
### Arabizi spelling variation and Franco digits
Arabizi has no standard orthography. Franco digits stand for Arabic sounds that have no Latin letter: **2**=ء/ق, **3**=ع, **5**=خ, **6**=ط, **7**=ح, **8**=غ, **9**=ق/ص. The same word appears in many spellings — this is the core motivation for (a) character-level features and (b) normalisation.''',
r'''az = tok[tok.tagnames=='arabizi'].tokens.astype(str)
dig = Counter(c for w in az for c in w if c.isdigit())
fig, ax = plt.subplots(figsize=(6,3))
k = sorted(dig, key=lambda c: -dig[c])
ax.bar(k, [dig[c] for c in k], color=PS.SERIES[0], width=.6); ax.set_title('Digits used inside Arabizi words'); ax.set_ylabel('occurrences')
plt.tight_layout(); plt.savefig(f'{FIG}/eda_franco_digits.png'); plt.show()
print(f"{az.apply(lambda w: any(c.isdigit() for c in w)).mean():.1%} of Arabizi tokens contain a Franco digit")
# spelling variants of a few frequent words (grouped by their canonical form & by hand-picked regexes)
for pat in [r'^w?a?l+a+h+i?$', r'^(shu|shou|chou|shou)$', r'^(ya3ni|ya3neh|ya3ne|y3ni)$', r'^(7abibi|habibi|7abibe|habibe)$']:
    m = az[az.str.lower().str.match(pat)].str.lower().value_counts()
    print(f'{pat:40s} -> {dict(m.head(8))}')''',
r'''top = az.str.lower().value_counts().head(25)
print('Most frequent Arabizi tokens:'); print(', '.join(f'{w} ({c})' for w,c in top.items()))
ar_tok = tok[tok.tagnames=='arabic'].tokens.astype(str)
print('\nMost frequent Arabic-script tokens:'); print(', '.join(f'{w} ({c})' for w,c in ar_tok.value_counts().head(20).items()))
sh = tok[tok.tagnames=='shared'].tokens.astype(str).str.lower().value_counts().head(20)
print('\nMost frequent SHARED tokens:'); print(', '.join(f'{w} ({c})' for w,c in sh.items()))''',
r'''MD:
### Examples of code-switched sentences''',
r'''ex = allS[(allS.n_switch>=2) & (allS.n_tok.between(6,18))].sample(6, random_state=3)
for _, r in ex.iterrows():
    print(' '.join(f'{w}/{t[:2].upper()}' for w,t in zip(r.tokens, r.tagnames)), f'   [CMI={r.cmi:.0f}]\n')''',
r'''MD:
## 4. Sentiment data (downstream task)
The LID corpus has no sentiment labels, so the downstream task uses two public datasets that together cover **both scripts and two dialects**:
* **TUNIZI** — Tunisian Arabizi (Latin script + digits), often mixed with French.
* **ASTD** — Egyptian Arabic-script tweets. We keep only POS and NEG (the OBJ/NEUTRAL classes have no counterpart in TUNIZI).

This combination is what makes the downstream task a test of *robustness across scripts*: a model must handle the same sentiment expressed in Arabizi and in Arabic script.''',
r'''pd.DataFrame(rep_all['sentiment'], index=['value']).T''',
r'''st = pd.concat([D.load_split('sent', s).assign(split=s) for s in ('train','val','test')], ignore_index=True)
st['n_tok'] = st.text.apply(lambda t: len(simple_tokenize(t)))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
cb = pd.crosstab(st.source, st.label).rename(columns={0:'negative',1:'positive'})
x = np.arange(len(cb)); w=.36
for k,(lab,c) in enumerate(zip(cb.columns, [PS.SERIES[1], PS.SERIES[0]])):
    axes[0].bar(x+(k-.5)*w, cb[lab], w-.04, label=lab, color=c)
axes[0].set_xticks(x, [f'{s}\n({d})' for s,d in zip(cb.index, ['Egyptian, Arabic script','Tunisian, Arabizi'])])
axes[0].set_title('Sentiment labels by source'); axes[0].legend(); axes[0].set_ylabel('texts')
for k,(src,c) in enumerate(zip(['astd','tunizi'], PS.SERIES)):
    axes[1].hist(st[st.source==src].n_tok.clip(upper=50), bins=25, alpha=.75, label=src, color=c, edgecolor='white')
axes[1].set_title('Text length (tokens, clipped at 50)'); axes[1].legend()
plt.tight_layout(); plt.savefig(f'{FIG}/eda_sentiment.png'); plt.show()
display(st.groupby('source').sample(3, random_state=1)[['source','label','text']])''',
r'''MD:
## 5. Preprocessing decisions (4.2) — and what we deliberately do **not** do
| Operation | Applied? | Why |
|---|---|---|
| Lower-casing | Only inside the *normalisation* ablation | Capitalisation helps spot English names / sentence starts; we test its effect rather than assume it. |
| Removing punctuation | **No** | Punctuation is its own LID class (`other`), and "!!!" / "?!" carry sentiment. |
| Removing digits | **No** | Digits inside words *are letters* in Arabizi (3=ع, 7=ح). Removing them destroys the word. |
| Elongation (`hhhhhh`, `noooo`, `كتيييير`) | Collapsed to 2 (Latin) / 1 (Arabic) in normalisation | Huge sparsity source; 2 repeats keep the emphasis signal. |
| Arabic diacritics, tatweel, alef/yaa variants | Normalised in Arabic-script tokens only | Standard Arabic orthographic normalisation; never applied to Latin tokens. |
| Franco digit variants (`7'`→`5`, `3'`→`8`) | In normalisation | Two spellings for the same letter (خ, غ). |
| Arabizi → Arabic-script transliteration | Sentiment normalisation only, **only for tokens the LID model tags as Arabizi** | Lets TUNIZI (Latin) and ASTD (Arabic) share one vocabulary. Applying it to English words would be wrong — hence LID first. |
| English written in Arabic letters (اوكي, موفي) | Lexicon lookup → Latin form | Small hand-built lexicon (40 entries); a known limitation. |
| URLs / emojis | Kept as tokens (`other`) | Already anonymised in the LID corpus; TUNIZI authors removed emoji. |''',
r'''examples = [("el movie كانت gamda gedan".split(), ['arabizi','english','arabic','arabizi','arabizi']),
            ("ana msh 3ayez 7aga mn el nas dool !!!".split(), ['arabizi']*8+['other']),
            ("Yaaaaaa 3ammmmm this is soooo funny هههههههه".split(), ['arabizi','arabizi','english','english','english','english','arabic']),
            ("اوكي habibi merci كتيييير".split(), ['arabic','arabizi','french','arabic'])]
for toks, tags in examples:
    print('LID-stage  :', ' '.join(normalize_token_for_lid(t) for t in toks))
    n, ch = normalize_sentence(toks, tags)
    print('full (rule):', ' '.join(n))
    print('changes    :', ch, '\n')''',
r'''MD:
The rule-based transliterator above is only the **baseline**; the final pipeline uses the from-scratch Transformer encoder-decoder (notebook 02), which learns the many-to-many letter mapping from data.

## 6. Tokenisation for the traditional (from-scratch) model (4.3)
* **Word level:** the LID corpus is already tokenised; for raw text we use a regex tokeniser (`simple_tokenize`) that keeps letters *and digits* together (`3ayez` stays one token) and splits punctuation.
* **Vocabulary:** built on the training split only; `<pad>`=0, `<unk>`=1, `<bos>`=2, `<eos>`=3.
* **Character level:** each word also becomes a character sequence (max 16) for the char-CNN.
The table shows why word-level alone is fragile: a large share of validation words are unseen.''',
r'''from src.vocab import Vocab
from src.exp_scratch import lid_tokens, sent_tokens
rows = []
for norm in (False, True):
    T = lid_tokens(tr, norm); V = Vocab.build(T)
    rows.append({'task':'LID', 'normalised':norm, 'vocab_size':len(V),
                 'val_OOV': round(V.oov_rate(lid_tokens(va, norm)),4), 'test_OOV': round(V.oov_rate(lid_tokens(te, norm)),4),
                 'char_vocab': len(Vocab.build([[c for w in s for c in w] for s in T]))})
pd.DataFrame(rows)''',
r'''V = Vocab.build(lid_tokens(tr, False))
s = "el movie كانت gamda gedan !".split()
ids = V.encode(s)
print(list(zip(s, ids)))
CV = Vocab.build([[c for w in s_ for c in w] for s_ in lid_tokens(tr, False)])
print('char vocab size:', len(CV), '| char ids of "gamda":', CV.encode(list('gamda')), '| of "7aga":', CV.encode(list('7aga')))''',
r'''MD:
## 7. Limitations and biases of the data
* **Domain & dialect mismatch.** The LID corpus is mostly Lebanese/Levantine and Egyptian Reddit/Twitter; TUNIZI is Tunisian YouTube; ASTD is Egyptian Twitter; DODa is Moroccan. Arabizi spelling conventions differ by region (e.g. *9* = ق in Tunisia/Morocco but ص in the Gulf), so transliteration learned on Moroccan words transfers imperfectly.
* **Label imbalance.** English dominates the LID corpus (≈56 % of tokens) while French has only 149 tokens; macro-F1 is therefore much harder than accuracy and the French class is essentially few-shot.
* **Script confounded with source in sentiment.** All Arabizi sentiment comes from TUNIZI and all Arabic-script sentiment from ASTD. A model can partially learn "source" instead of sentiment; we report results per source to expose this.
* **ASTD is imbalanced** (NEG ≈ 2× POS) and political; TUNIZI topics are TV/celebrity comments — so sentiment vocabulary differs by source.
* **Annotation subjectivity.** The *shared* class depends on annotator judgement (named entities, loanwords); some disagreement is inherent.
* **Demographic bias.** Social-media users skew young and urban; no gender/age metadata is available to audit this.''',
r'''# Save key EDA numbers for the report
eda = {'pct_sent_with_switch': float((allS.n_switch>0).mean()), 'mean_cmi_mixed': float(allS.loc[allS.cmi>0,'cmi'].mean()),
       'pct_arabizi_with_digit': float(az.apply(lambda w: any(c.isdigit() for c in w)).mean()),
       'tag_counts': cnt.to_dict(), 'mean_sent_len': float(allS.n_tok.mean()),
       'sent_by_source_label': {f'{a}_{b}': int(v) for (a,b),v in pd.crosstab(st.source, st.label).stack().items()}}
json.dump(eda, open('../results/eda_stats.json','w'), indent=2); eda''',
]
build(cells, "notebooks/01_EDA_preprocessing_tokenization.ipynb")
