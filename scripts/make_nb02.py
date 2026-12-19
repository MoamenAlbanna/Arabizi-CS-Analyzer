from scripts.nbtools import build

cells = [
r'''MD:
# 02 — Model 1: Transformer Built From Scratch (PyTorch)
Model 1 is a Transformer implemented by us from basic tensor operations (`src/scratch_transformer.py`). It is used three ways:

1. **Encoder → token-tagging head** for word-level language identification (the core of Model 1).
2. **Encoder → pooled sentence head** for sentiment (so Model 1 also covers the downstream task).
3. **Encoder–decoder** (character level) as the **Franco → Arabic-script transliterator** used for normalisation — this is where our own **decoder, cross-attention and causal masking** do real work.

**Not used anywhere:** `nn.Transformer`, `nn.TransformerEncoder(Layer)`, `nn.TransformerDecoder(Layer)`, `nn.MultiheadAttention`, `F.scaled_dot_product_attention` (verified by the grep cell below). We only use `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout`, `nn.Conv1d` and autograd.''',
r'''import sys, os, json, inspect, re
sys.path.insert(0, os.path.abspath('..'))
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
%matplotlib inline
from src import data as D, plotstyle as PS
from src import scratch_transformer as ST
from src import exp_scratch as E
from src.train_utils import plot_curves
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
FIG = '../results/figures'; RES = '../results'
torch.manual_seed(0)''',
r'''# Proof that no built-in Transformer modules are used (docstrings/comments stripped via the AST)
import ast
def code_without_docs(path):
    tree = ast.parse(open(path).read())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) \
           and isinstance(getattr(node.body[0], 'value', None), ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
    return ast.unparse(tree)
code = code_without_docs('../src/scratch_transformer.py') + code_without_docs('../src/models_scratch.py')
for banned in ['nn.Transformer', 'TransformerEncoder', 'TransformerDecoder', 'MultiheadAttention', 'F.scaled_dot_product_attention', 'functional.scaled_dot_product_attention']:
    print(f'{banned:42s} -> {"NOT USED" if banned not in code else "FOUND!"}')''',

r'''MD:
## 1. The components, one by one

**Scaled dot-product attention.** For queries $Q$, keys $K$, values $V$:
$$\text{Attention}(Q,K,V)=\text{softmax}\Big(\frac{QK^\top}{\sqrt{d_k}} + M\Big)V$$
Dividing by $\sqrt{d_k}$ keeps the dot products from growing with the dimension (which would saturate the softmax and kill gradients). $M$ is the mask: $-\infty$ (we use the dtype minimum) where attention is forbidden.

**Multi-head attention.** The model dimension $d_{model}$ is split into $h$ heads of size $d_k=d_{model}/h$. Each head has its own slice of the $W_Q, W_K, W_V$ projections, so different heads can attend to different things (e.g. the previous word's language vs. the sentence's dominant language). Heads are concatenated and mixed by $W_O$.

**Masks.** *Padding mask* `(B,1,1,L)` hides `<pad>` keys. *Causal mask* `(1,1,L,L)` (lower triangular) stops the decoder from looking at future characters. In the decoder they are combined with a logical AND.

**Positional encoding.** Attention is permutation-invariant, so order is injected with sinusoids $PE_{(pos,2i)}=\sin(pos/10000^{2i/d})$, $PE_{(pos,2i+1)}=\cos(\cdot)$.

**Encoder layer (pre-LN).** `x = x + Dropout(MHA(LN(x)))`, then `x = x + Dropout(FFN(LN(x)))`, with FFN = Linear → GELU → Linear. We chose pre-LayerNorm (instead of the original post-LN) because it trains stably on small data without a learning-rate warm-up.

**Decoder layer.** masked self-attention → cross-attention over the encoder output (queries from the decoder, keys/values from the encoder) → FFN, each with residual + pre-LN.''',
r'''print(inspect.getsource(ST.scaled_dot_product_attention))
print(inspect.getsource(ST.MultiHeadAttention.forward))''',
r'''MD:
### Unit checks — the components behave as the theory says''',
r'''B, L, d, h = 2, 5, 16, 4
x = torch.randn(B, L, d)
ids = torch.tensor([[5, 6, 7, 0, 0], [5, 6, 7, 8, 9]])            # first sentence has 2 pads
pad = ST.make_padding_mask(ids)                                     # (B,1,1,L)
mha = ST.MultiHeadAttention(d, h, dropout=0.0); out = mha(x, x, x, pad)
A = mha.last_attention                                              # (B,h,L,L)
print('output shape', tuple(out.shape), '| attention shape', tuple(A.shape))
print('rows sum to 1 :', torch.allclose(A.sum(-1), torch.ones(B, h, L)))
print('attention on pad keys (sentence 0) =', A[0, :, :, 3:].abs().max().item())
causal = ST.make_causal_mask(L)
print('causal mask:\n', causal[0, 0].int())
_, A2 = ST.scaled_dot_product_attention(x.view(B, L, h, d//h).transpose(1, 2), *(x.view(B, L, h, d//h).transpose(1, 2),)*2, causal)
print('attention to the future =', A2.triu(1).abs().max().item())
# changing a future token must not change earlier decoder outputs
dec = ST.Decoder(d, h, 32, 1, 0.0); dec.eval(); mem = torch.randn(1, 3, d)
y = torch.randn(1, L, d); y2 = y.clone(); y2[0, -1] += 5
o1 = dec(y, mem, causal, None); o2 = dec(y2, mem, causal, None)
print('decoder causality holds:', torch.allclose(o1[0, :-1], o2[0, :-1], atol=1e-6))''',
r'''MD:
## 2. Inputs to the tagger: word embeddings + character CNN
Each word is represented by a learned **word embedding** (vocabulary from the training split; unknown words → `<unk>`) concatenated with a **character-CNN** vector (char embeddings → 1-D convolutions of widths 2, 3, 4 → max-pool). The char-CNN sees the Franco digits (*3, 7, 2*), digraphs (*sh, kh*) and Arabic letters even when the word itself was never seen — 30 % of validation tokens are out-of-vocabulary (notebook 01). **Word dropout** (10 % of known words replaced by `<unk>` during training) forces the model to use those character cues.

```
tokens ─► word-emb (128) ─┐
       └► char-CNN (96)  ─┴► concat ─► Linear(→128) ─► + positional enc ─► [Encoder layer]×2 ─► LayerNorm ─► Linear(→6 tags)
                                                                    (d_model=128, 4 heads, d_ff=256)
```''',
r'''MD:
## 3. The encoder–decoder: Franco → Arabic-script transliteration
Trained on ≈48k Latin→Arabic word pairs from DODa (split by Arabic word, so test words are unseen). Character-level, 3 encoder + 3 decoder layers, teacher forcing with label smoothing 0.1, greedy decoding. It was trained with `python -m scripts.run_scratch translit` (≈20 min on CPU) — here we load the saved model and results.''',
r'''tr_res = json.load(open(f'{RES}/translit_scratch.json'))
plot_curves(tr_res['history'], 'Transliterator (scratch encoder-decoder)', f'{FIG}/curve_translit.png'); plt.show()
pd.DataFrame({'exact match': [tr_res['test_exact_match_rule'], tr_res['test_exact_match_neural']],
              'character error rate': [tr_res['test_cer_rule'], tr_res['test_cer_neural']]},
             index=['rule-based baseline', 'scratch Transformer seq2seq']).round(3)''',
r'''pd.DataFrame(tr_res['examples']).head(20)''',
r'''tm, sv, tv = E.load_translit()
words = ['3ayez', '7aga', 'gamda', 'gedan', 'keda', 'ma3andon', 'wallahi', 'habibi', 'sha2le', 'mabda2yan', 'ya3ni', 'shu']
pd.DataFrame({'arabizi': words, 'neural': E.transliterate_words(tm, sv, tv, words),
              'rule': [__import__('src.normalize', fromlist=['x']).rule_transliterate(w) for w in words]})''',
r'''MD:
Exact match is a harsh metric here: DODa is Moroccan, often lists one Arabic spelling for several Latin variants, and Arabizi short vowels are ambiguous. The **character error rate** is the more informative number. The learned model clearly beats the hand-written rules, which motivates using it in the normalisation pipeline.

## 4. Language-identification tagger — main run + ablations
Ablations required by the brief: **with/without character-level features** × **with/without normalisation** (lower-casing, elongation, Franco-variant folding, Arabic orthographic normalisation — applied *before* tagging, so it cannot depend on the tag). Optimiser AdamW (lr 1e-3, weight decay 0.01), batch 32, gradient clipping 1.0, dropout 0.1, early stopping on validation token macro-F1 (patience 6), best checkpoint restored.''',
r'''lid_runs = {}
for chars, norm in [(True, False), (False, False), (True, True), (False, True)]:
    _, wv, cv, res = E.run_lid(use_chars=chars, norm=norm)
    lid_runs[res['name']] = res''',
r'''fig, axes = plt.subplots(1, 4, figsize=(18, 3.6), sharey=True)
for ax, (n, r) in zip(axes, lid_runs.items()):
    plot_curves(r['history'], n, ax=ax)
plt.tight_layout(); plt.savefig(f'{FIG}/curves_m1_lid.png'); plt.show()''',
r'''def lid_row(r):
    t = r['test']; pc = t['per_class']
    return {'char feats': r['use_chars'], 'normalised': r['norm'], 'acc': t['accuracy'], 'macro-F1': t['macro_f1'],
            'weighted-F1': t['weighted_f1'], **{f'F1 {c}': pc[c]['f1-score'] for c in D.LID_TAGS},
            'best epoch': r['history']['best_epoch'], 'train s': r['history']['train_time_sec']}
tab = pd.DataFrame({n: lid_row(r) for n, r in lid_runs.items()}).T
tab.round(3)''',
r'''best = lid_runs['m1_lid_char1_norm0']
g = sum([p['gold'] for p in best['predictions']], []); p = sum([p['pred'] for p in best['predictions']], [])
fig, ax = plt.subplots(figsize=(5.5, 4.6))
ConfusionMatrixDisplay(confusion_matrix(g, p, normalize='true'), display_labels=D.LID_TAGS).plot(ax=ax, cmap='Blues', values_format='.2f', colorbar=False)
ax.set_title('Model 1 LID (chars, no norm) — row-normalised'); plt.xticks(rotation=30); ax.grid(False)
plt.tight_layout(); plt.savefig(f'{FIG}/cm_m1_lid.png'); plt.show()''',
r'''MD:
## 5. What does the attention look at?
Attention weights of the last encoder layer for a code-switched example (average over heads).''',
r'''m, wv, cv, _ = E.load_lid_tagger('m1_lid_char1_norm0')
sent = "el movie كانت gamda gedan bas el ending was so bad".split()
W, Ch, _ = E.collate([(*E.encode_tokens(sent, wv, cv), [0]*len(sent))])
with torch.no_grad(): pred = m(W, Ch).argmax(-1)[0].tolist()
A = m.backbone.encoder.layers[-1].self_attn.last_attention[0].mean(0).numpy()
labels = [PS.ar(w) for w in sent]
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(A, cmap='Blues'); ax.grid(False)
ax.set_xticks(range(len(sent)), labels, rotation=60); ax.set_yticks(range(len(sent)), [f'{D.LID_TAGS[t]:>8s} | {l}' for l, t in zip(labels, pred)])
ax.set_title('Last-layer self-attention (mean over heads); y = predicted tag | word'); plt.colorbar(im, fraction=.046)
plt.tight_layout(); plt.savefig(f'{FIG}/attention_m1.png'); plt.show()''',
r'''MD:
## 6. Normalised sentiment data (pipeline) and the sentiment model
The normalisation pipeline for sentiment is: **Model-1 LID tagger → transliterate only tokens tagged `arabizi` with the scratch encoder–decoder → Arabic orthographic normalisation → English-in-Arabic-letters lexicon**. The result is cached as `text_norm` and shared by all models (so Model 2/3 use exactly the same normalised text).''',
r'''E.build_normalized_sentiment()
s = D.load_split('sent', 'test')
s[['source', 'text', 'text_norm']].groupby('source').head(4)''',
r'''sent_runs = {}
for chars, norm in [(True, False), (False, False), (True, True), (False, True)]:
    _, _, _, res = E.run_sent(use_chars=chars, norm=norm)
    sent_runs[res['name']] = res''',
r'''fig, axes = plt.subplots(1, 4, figsize=(18, 3.6), sharey=True)
for ax, (n, r) in zip(axes, sent_runs.items()):
    plot_curves(r['history'], n, ax=ax)
plt.tight_layout(); plt.savefig(f'{FIG}/curves_m1_sent.png'); plt.show()
def sent_row(r):
    pr = pd.DataFrame(r['predictions']); t = r['test']
    from sklearn.metrics import f1_score
    by = {f'macro-F1 {s}': f1_score(g.gold, g.pred, average='macro') for s, g in pr.groupby('source')}
    return {'char feats': r['use_chars'], 'normalised': r['norm'], 'acc': t['accuracy'], 'macro-F1': t['macro_f1'], **by,
            'best epoch': r['history']['best_epoch'], 'train s': r['history']['train_time_sec']}
pd.DataFrame({n: sent_row(r) for n, r in sent_runs.items()}).T.round(3)''',
r'''MD:
## 7. Summary of Model 1
The interpretation of these tables is written up in notebook 05 and the report. All runs are saved in `results/` (metrics, per-sentence predictions, loss histories) and `results/models/` (best checkpoints).''',
r'''summary = {'lid': {n: {'macro_f1': r['test']['macro_f1'], 'acc': r['test']['accuracy']} for n, r in lid_runs.items()},
           'sent': {n: {'macro_f1': r['test']['macro_f1'], 'acc': r['test']['accuracy']} for n, r in sent_runs.items()},
           'translit': {k: tr_res[k] for k in tr_res if k.startswith('test_') and not isinstance(tr_res[k], list)}}
json.dump(summary, open(f'{RES}/summary_model1.json', 'w'), indent=2); summary''',
]
build(cells, "notebooks/02_model1_scratch_transformer.ipynb")
