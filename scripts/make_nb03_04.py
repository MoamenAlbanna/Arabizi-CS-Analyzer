from scripts.nbtools import build

SETUP = r'''# ---- Environment (works locally or on Google Colab with a GPU runtime) ----
import sys, os, json
IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    # Upload the project zip to Colab (or clone your team's Git repo), then:
    # !unzip -q arabizi-cs-analyzer.zip -d /content && %cd /content/arabizi-cs-analyzer/notebooks
    # !pip -q install -r ../requirements.txt
    pass
sys.path.insert(0, os.path.abspath('..'))
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
%matplotlib inline
from src import data as D, plotstyle as PS
from src import exp_hf as H
from src.train_utils import plot_curves
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
FIG, RES = '../results/figures', '../results'
MODEL = os.environ.get('HF_MODEL', 'xlm-roberta-base')
print('device:', H.DEVICE, '| checkpoint:', MODEL)

RETRAIN = False   # False: load the runs already produced by `python -m scripts.run_hf` (results/*.json)
def get_run(tasks, chars=False, norm=False):
    kind = 'm3_mtl' if len(tasks) > 1 else f'm2_{tasks[0]}'
    name = f'{kind}_{H.short(MODEL)}_char{int(chars)}_norm{int(norm)}'
    path = f'{RES}/{name}.json'
    if os.path.exists(path) and not RETRAIN:
        r = json.load(open(path)); print(f'loaded {name}: best epoch {r["history"]["best_epoch"]}, '
                                        f'{r["history"]["train_time_sec"]/60:.1f} min on {r["device"]}')
        for e, (a, b, c) in enumerate(zip(r['history']['train_loss'], r['history']['val_loss'], r['history']['val_score']), 1):
            print(f'  epoch {e}: train_loss {a:.4f} | val_loss {b:.4f} | val_score {c:.4f}')
        return r
    return H.run_hf(tasks=tasks, use_chars=chars, norm=norm, model_name=MODEL)[3]'''

nb03 = [
r'''MD:
# 03 — Model 2: Fine-tuned Multilingual Encoder (XLM-RoBERTa)
We fine-tune **`xlm-roberta-base`** (Conneau et al., 2020; 270M parameters, pretrained on 2.5 TB of CommonCrawl in 100 languages incl. Arabic, English and French) with Hugging Face Transformers, **separately** for the two tasks:

* **Token-level LID:** the word representation is the hidden state of the word's **first sub-word** → linear layer over 6 tags. The other sub-words of the word are ignored in the loss (label −100 is implicit because we gather only first sub-words).
* **Sentiment:** the `<s>` (CLS) hidden state → linear layer over 2 classes.

Both heads live in one class (`src/exp_hf.py::HFMultiHead`); Model 2 trains it with one task at a time, Model 3 (notebook 04) trains both heads together — so the only difference between Model 2 and Model 3 is joint training.

**Fine-tuning recipe:** XLM-R's 250k×768 word-embedding matrix (192M of the 278M parameters) is **frozen** so that training fits in 8 GB of CPU RAM; all 12 Transformer layers, position embeddings and the heads are fine-tuned (86M trainable parameters). Set `HF_FREEZE_EMB=0` on a GPU to fine-tune everything. AdamW, lr 2e-5 for the encoder and 1e-3 for the new heads, weight decay 0.01, linear schedule with 10 % warm-up, batch 16, max 128 sub-words, up to 5 epochs with early stopping (patience 2) on validation macro-F1, gradient clipping 1.0. On a Colab T4 GPU each run takes a few minutes.''',
SETUP,
r'''MD:
## 1. How the XLM-R tokenizer splits Arabic, Arabizi and English
XLM-R uses a **SentencePiece unigram** model with a 250k vocabulary shared across 100 languages. Words are segmented into the most probable sequence of pieces; `▁` marks a word start. Common English and Arabic-script words are often single pieces; Arabizi — which barely appears in the pretraining data and mixes letters with digits — is cut into short, mostly meaningless fragments (e.g. a digit becomes its own piece). The "fertility" (pieces per word) quantifies this.''',
r'''fert, splits, unk = H.tokenizer_analysis(MODEL)
display(fert)
for w, p in splits.items(): print(f'{w:12s} -> {p}')
print('\nshare of words containing <unk>:', {k: round(v, 4) for k, v in unk.items()})''',
r'''MD:
**Comparison with Model 1's tokenisation.** Model 1 uses whole words (closed training vocabulary, 30 % OOV on validation) plus a character CNN; it can never see a sub-word unit shared between *7aga* and *7agat*, but its char-CNN sees every character. XLM-R never produces OOV words (byte-fallback-like coverage via pieces) and brings pretrained knowledge for English/Arabic pieces, but for Arabizi its pieces are fragments it has little prior knowledge about. The model must learn, during fine-tuning, that `▁3`, `▁7` + letters signal Arabizi.

## 2. Language identification — Model 2 (main run + ablations)''',
r'''RUN_ABLATIONS = True      # set False to run only the main configuration
configs = [(False, False)] + ([(False, True)] if RUN_ABLATIONS else [])   # (use_chars, norm)
# (True, False) = XLM-R + char-CNN: ran out of memory on our 8 GB CPU machine; add it back on a GPU
lid = {}
for chars, norm in configs:
    res = get_run(('lid',), chars, norm)
    lid[res['name']] = res''',
r'''fig, axes = plt.subplots(1, len(lid), figsize=(5.5*len(lid), 3.6), squeeze=False)
for ax, (n, r) in zip(axes[0], lid.items()): plot_curves(r['history'], n, ax=ax)
plt.tight_layout(); plt.savefig(f'{FIG}/curves_m2_lid.png'); plt.show()
rows = {}
for n, r in lid.items():
    t = r['test_lid']; pc = t['per_class']
    rows[n] = {'char feats': r['use_chars'], 'normalised': r['norm'], 'acc': t['accuracy'], 'macro-F1': t['macro_f1'],
               'weighted-F1': t['weighted_f1'], **{f'F1 {c}': pc[c]['f1-score'] for c in D.LID_TAGS},
               'train s': r['history']['train_time_sec']}
pd.DataFrame(rows).T.round(3)''',
r'''main = lid[[n for n in lid if n.endswith('char0_norm0')][0]]
g = sum([p['gold'] for p in main['lid_predictions']], []); p = sum([p['pred'] for p in main['lid_predictions']], [])
fig, ax = plt.subplots(figsize=(5.5, 4.6))
ConfusionMatrixDisplay(confusion_matrix(g, p, normalize='true', labels=range(6)), display_labels=D.LID_TAGS).plot(ax=ax, cmap='Blues', values_format='.2f', colorbar=False)
ax.set_title('Model 2 LID — row-normalised'); plt.xticks(rotation=30); ax.grid(False)
plt.tight_layout(); plt.savefig(f'{FIG}/cm_m2_lid.png'); plt.show()''',
r'''MD:
## 3. Sentiment — Model 2 (main run + ablations)
`norm=True` uses the cached `text_norm` column (Model-1 LID → scratch transliterator → Arabic normalisation), identical to what Model 1 used.''',
r'''sent = {}
for chars, norm in configs:
    res = get_run(('sent',), chars, norm)
    sent[res['name']] = res''',
r'''fig, axes = plt.subplots(1, len(sent), figsize=(5.5*len(sent), 3.6), squeeze=False)
for ax, (n, r) in zip(axes[0], sent.items()): plot_curves(r['history'], n, ax=ax)
plt.tight_layout(); plt.savefig(f'{FIG}/curves_m2_sent.png'); plt.show()
rows = {}
for n, r in sent.items():
    pr = pd.DataFrame(r['sent_predictions'])
    rows[n] = {'char feats': r['use_chars'], 'normalised': r['norm'], 'acc': r['test_sent']['accuracy'],
               'macro-F1': r['test_sent']['macro_f1'],
               **{f'macro-F1 {s}': f1_score(g.gold, g.pred, average='macro') for s, g in pr.groupby('source')},
               'train s': r['history']['train_time_sec']}
pd.DataFrame(rows).T.round(3)''',
r'''MD:
## 4. Demo: Model 2 on the brief's example''',
r'''m, tok, enc, ck = H.load_hf([n for n in lid if n.endswith('char0_norm0')][0])
ms, _, encs, _ = H.load_hf([n for n in sent if n.endswith('char0_norm0')][0])
for s in ["el movie كانت gamda gedan", "ana msh 3ayez 7aga mn el nas dool", "this film was 7elw awi bas el ending was bad"]:
    w = s.split(); tags = H.hf_predict(m, enc, w, 'lid'); pr = H.hf_predict(ms, encs, w, 'sent')
    print(' '.join(f'{a}/{b}' for a, b in zip(w, tags)), f'=> positive={pr[1]:.2f}')''',
]

nb04 = [
r'''MD:
# 04 — Model 3: Multitask Model (one shared encoder, two heads)
**Architecture.** One shared encoder (XLM-R base, same checkpoint as Model 2) with two task heads: a token-level LID head on first sub-words and a sentence-level sentiment head on `<s>`. Exactly the same class and hyper-parameters as Model 2 (`HFMultiHead`) — the *only* change is that both heads are trained **jointly**.

**Joint training.** The two datasets are different (LID sentences have no sentiment label and vice-versa), so each training step draws one mini-batch from **one** task; the batch list of an epoch contains every LID batch and every sentiment batch, shuffled together (so both tasks are seen once per epoch, in proportion to their size: ≈132 LID vs ≈272 sentiment batches). The loss of that batch updates the shared encoder plus that task's head. Early stopping uses the *mean* of the two validation macro-F1s.

**Question asked by the brief:** does sharing the encoder help or hurt compared with the separately trained Models 2? We also run the same experiment with the **from-scratch** encoder (shared scratch encoder vs. the separate Model-1 runs), which shows how multitask learning behaves with and without pretraining.''',
SETUP,
r'''mtl = get_run(('lid', 'sent'))
plot_curves(mtl['history'], 'Model 3 — multitask XLM-R', f'{FIG}/curve_m3_mtl.png'); plt.show()''',
r'''from src import exp_scratch as E
p = f'{RES}/m3scratch_mtl_char1_norm0.json'
mtl_s = json.load(open(p)) if os.path.exists(p) and not RETRAIN else E.run_multitask_scratch(use_chars=True, norm=False)[1]
plot_curves(mtl_s['history'], 'Multitask — scratch encoder', f'{FIG}/curve_m3_scratch.png'); plt.show()''',
r'''def load(n): return json.load(open(f'{RES}/{n}.json'))
sm = H.short(MODEL)
m2l, m2s = load(f'm2_lid_{sm}_char0_norm0'), load(f'm2_sent_{sm}_char0_norm0')
m1l, m1s = load('m1_lid_char1_norm0'), load('m1_sent_char1_norm0')
def sent_by_src(preds):
    pr = pd.DataFrame(preds); return {s: f1_score(g.gold, g.pred, average='macro') for s, g in pr.groupby('source')}
rows = {
  'Model 2 (separate XLM-R)':  {'LID macro-F1': m2l['test_lid']['macro_f1'], 'LID acc': m2l['test_lid']['accuracy'], 'Sent macro-F1': m2s['test_sent']['macro_f1'], **{f'Sent {k}': v for k,v in sent_by_src(m2s['sent_predictions']).items()}, 'train s': m2l['history']['train_time_sec']+m2s['history']['train_time_sec'], 'params': m2l['n_params']+m2s['n_params']},
  'Model 3 (multitask XLM-R)': {'LID macro-F1': mtl['test_lid']['macro_f1'], 'LID acc': mtl['test_lid']['accuracy'], 'Sent macro-F1': mtl['test_sent']['macro_f1'], **{f'Sent {k}': v for k,v in sent_by_src(mtl['sent_predictions']).items()}, 'train s': mtl['history']['train_time_sec'], 'params': mtl['n_params']},
  'Model 1 (separate scratch)': {'LID macro-F1': m1l['test']['macro_f1'], 'LID acc': m1l['test']['accuracy'], 'Sent macro-F1': m1s['test']['macro_f1'], **{f'Sent {k}': v for k,v in sent_by_src(m1s['predictions']).items()}, 'train s': m1l['history']['train_time_sec']+m1s['history']['train_time_sec'], 'params': m1l['n_params']+m1s['n_params']},
  'Multitask scratch':          {'LID macro-F1': mtl_s['test_lid']['macro_f1'], 'LID acc': mtl_s['test_lid']['accuracy'], 'Sent macro-F1': mtl_s['test_sent']['macro_f1'], **{f'Sent {k}': v for k,v in sent_by_src(mtl_s['sent_predictions']).items()}, 'train s': mtl_s['history']['train_time_sec'], 'params': mtl_s['n_params']},
}
cmp = pd.DataFrame(rows).T; cmp.round(3)''',
r'''MD:
**Reading the table.** One multitask model replaces two separate models (half the parameters to store and serve). Whether joint training *helps* depends on the encoder: see the discussion in notebook 05 and the report. Note the two tasks barely share data — the LID corpus is Levantine/Egyptian Reddit/Twitter, the sentiment data is Tunisian YouTube + Egyptian tweets — so the main thing the LID task can transfer to sentiment is *script/language awareness* of the encoder.''',
]
build(nb03, "notebooks/03_model2_xlmr_finetuning.ipynb")
build(nb04, "notebooks/04_model3_multitask.ipynb")
