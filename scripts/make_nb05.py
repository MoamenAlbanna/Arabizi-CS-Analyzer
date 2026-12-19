from scripts.nbtools import build

cells = [
r'''MD:
# 05 — Model Comparison & Error Analysis
Everything here is computed from the saved prediction files in `results/` (no retraining), so the numbers match notebooks 02–04 and the report exactly.

Required by the brief: token-level F1 for LID, macro-F1 for sentiment; error analysis **by switch point** (within vs. between sentences), **by script** (Arabic script vs. Franco) and **by dialect**; quantitative tables and qualitative examples; training time and compute.''',
r'''import sys, os, json
sys.path.insert(0, os.path.abspath('..'))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
%matplotlib inline
from src import analysis as A, data as D, plotstyle as PS
FIG = '../results/figures'
runs = A.main_runs()
print('available runs:', list(runs))''',
r'''MD:
## 1. Headline comparison''',
r'''rows = {}
for n, r in runs.items():
    rows[n] = {'LID token acc': r['lid_res']['accuracy'], 'LID macro-F1': r['lid_res']['macro_f1'],
               'LID weighted-F1': r['lid_res']['weighted_f1'],
               'Sentiment acc': r['sent_res']['accuracy'], 'Sentiment macro-F1': r['sent_res']['macro_f1'],
               'trainable params (M)': r['params'] / 1e6, 'train time (min)': r['train_s'] / 60,
               'hardware': r.get('device', 'cpu')}
headline = pd.DataFrame(rows).T
headline.to_csv('../results/headline_comparison.csv'); headline.round(3)''',
r'''per_class = pd.DataFrame({n: {c: r['lid_res']['per_class'][c]['f1-score'] for c in D.LID_TAGS} for n, r in runs.items()})
per_class['support'] = [runs[list(runs)[0]]['lid_res']['per_class'][c]['support'] for c in D.LID_TAGS]
per_class.round(3)''',
r'''names = [n for n in runs if 'Multitask (scratch)' != n]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
x = np.arange(len(D.LID_TAGS)); w = 0.8 / len(names)
for k, n in enumerate(names):
    axes[0].bar(x + (k - (len(names)-1)/2) * w, per_class[n], w - .03, label=n, color=PS.SERIES[k])
axes[0].set_xticks(x, D.LID_TAGS); axes[0].set_ylabel('F1'); axes[0].set_ylim(0, 1.05); axes[0].set_title('LID F1 per tag (test)'); fig.legend(*axes[0].get_legend_handles_labels(), ncol=len(names), loc='upper center', bbox_to_anchor=(0.5, 1.06), fontsize=9)
sb = A.sentiment_by_source({n: runs[n] for n in names})
x2 = np.arange(len(sb.index)); w2 = 0.8 / len(names)
for k, n in enumerate(names):
    axes[1].bar(x2 + (k - (len(names)-1)/2) * w2, sb[n], w2 - .03, label=n, color=PS.SERIES[k])
axes[1].set_xticks(x2, [s.replace(' (', '\n(') for s in sb.index], fontsize=8); axes[1].set_ylim(0, 1.05)
axes[1].set_ylabel('macro-F1'); axes[1].set_title('Sentiment macro-F1 by dataset / dialect / script')
plt.tight_layout(); plt.savefig(f'{FIG}/comparison_main.png'); plt.show()''',
r'''MD:
## 2. Ablations (normalisation × character features)''',
r'''abl = A.ablation_table(); abl.to_csv('../results/ablations.csv', index=False)
abl.pivot_table(index=['task', 'model', 'char features'], columns='normalisation', values='macro-F1').round(3)''',
r'''MD:
## 3. Error analysis by switch point
Every test token is put in one context class (computed from the **gold** tags):
* `switch_point` — the token starts an intra-sentential switch (its language differs from the previous language token);
* `intra_cs_sent` — other tokens of a code-switched sentence;
* `inter_sentence` — the sentence is monolingual but its language differs from the previous sentence of the same post (switch **between** sentences);
* `monolingual` — none of the above.''',
r'''sp = A.switch_point_table(runs); sp.round(3)''',
r'''fig, ax = plt.subplots(figsize=(7.5, 3.6))
ctx = [c for c in sp.index]; x = np.arange(len(ctx)); w = 0.8 / len(names)
for k, n in enumerate(names):
    ax.bar(x + (k - (len(names)-1)/2) * w, sp.loc[ctx, n], w - .03, label=n, color=PS.SERIES[k])
ax.set_xticks(x, [f'{c}\n(n={int(sp.loc[c, "tokens"])})' for c in ctx]); ax.set_ylim(0.5, 1.0); ax.set_ylabel('token accuracy')
ax.set_title('LID accuracy by switching context'); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f'{FIG}/error_switchpoint.png'); plt.show()''',
r'''MD:
## 4. Error analysis by script''',
r'''sc = A.script_table(runs); display(sc.round(3))
display(A.arabizi_recall_table(runs).round(3))''',
r'''MD:
## 5. Error analysis by dialect (sentiment)
The sentiment test set has two dialect/script groups: **Tunisian Arabizi** (TUNIZI) and **Egyptian Arabic script** (ASTD). We also check whether sentences with a high share of Arabizi tokens (according to the Model-1 tagger) are harder.''',
r'''display(A.sentiment_by_source(runs).round(3))
te = D.load_split('sent', 'test')
for n, r in runs.items():
    p = pd.DataFrame(r['sent']).assign(frac_arabizi=te.frac_arabizi.values, n_tok=te.text.str.split().str.len().values)
    p['bucket'] = pd.cut(p.n_tok, [0, 5, 10, 20, 1000], labels=['1-5', '6-10', '11-20', '21+'])
    print(n, '— accuracy by text length:', p.groupby('bucket', observed=True).apply(lambda g: round((g.gold == g.pred).mean(), 3)).to_dict())''',
r'''MD:
## 6. Most frequent confusions and qualitative examples
Notation: `word/TAG` = correct; `[word/GOLD→PRED]` = error. Tags: AR=arabizi, EN=english, FR=french, AR(script)=arabic→`AR`… we print the first two letters, so `AR`=arabizi/arabic — check the script of the word.''',
r'''for n, c in A.top_confusions(runs).items():
    print(f'{n}:'); print('   ' + ', '.join(f'{g}→{p} ({k})' for (g, p), k in c)); print()''',
r'''best_name = max(names, key=lambda n: runs[n]['lid_res']['macro_f1'])
other = [n for n in names if n != best_name]
df = pd.DataFrame(runs[best_name]['lid'])
df['n_err'] = [sum(a != b for a, b in zip(g, p)) for g, p in zip(df.gold, df.pred)]
df['n_sw'] = df.gold.apply(lambda g: len(__import__('src.cs_stats', fromlist=['x']).switch_points(g)))
print(f'== {best_name}: correctly tagged code-switched sentences ==')
for _, r in df[(df.n_err == 0) & (df.n_sw >= 2) & (df.tokens.str.len().between(5, 16))].head(5).iterrows():
    print(' ', A.fmt_sentence(r.tokens, r.gold, r.pred))
print(f'\n== {best_name}: sentences with errors ==')
for _, r in df[df.n_err >= 2].sample(8, random_state=1).iterrows():
    print(' ', A.fmt_sentence(r.tokens, r.gold, r.pred))''',
r'''# Same sentences under every model: where do they disagree?
keys = df[(df.n_sw >= 1)].sample(4, random_state=4)[['post_id', 'sen_num']].values.tolist()
for pid, sn in keys:
    for n in names:
        d = pd.DataFrame(runs[n]['lid']); r = d[(d.post_id == pid) & (d.sen_num == sn)].iloc[0]
        print(f'{n:28s}', A.fmt_sentence(r.tokens, r.gold, r.pred))
    print()''',
r'''print('Sentiment — examples (gold / prediction per model)')
S = {n: pd.DataFrame(runs[n]['sent']) for n in names}
base = S[names[0]].copy()
for n in names: base[n] = S[n].pred.values
base['n_wrong'] = sum((base[n] != base.gold).astype(int) for n in names)
for title, sel in [('all models right', base.n_wrong == 0), ('all models wrong', base.n_wrong == len(names)),
                   ('models disagree', base.n_wrong.between(1, len(names)-1))]:
    print(f'\n--- {title} ---')
    for _, r in base[sel].groupby('source').head(2).iterrows():
        print(f"[{r.source}] gold={D.SENT_LABELS[r.gold]:8s} " + ' '.join(f'{n.split()[1]}={D.SENT_LABELS[r[n]][:3]}' for n in names) + f" | {r.text[:110]}")''',
r'''MD:
## 7. Training time and compute''',
r'''hist = {}
for f in ['m1_lid_char1_norm0', 'm1_sent_char1_norm0', 'translit_scratch', 'm3scratch_mtl_char1_norm0']:
    r = A.load(f)
    if r: hist[f] = {'epochs run': len(r['history']['train_loss']), 'best epoch': r['history']['best_epoch'],
                     'sec/epoch': np.mean(r['history']['epoch_time']), 'total min': r['history']['train_time_sec']/60, 'device': 'cpu (2 cores)'}
for pat in ['m2_lid_*_char0_norm0', 'm2_sent_*_char0_norm0', 'm3_mtl_*_char0_norm0']:
    r = A.find(pat)
    if r: hist[r['name']] = {'epochs run': len(r['history']['train_loss']), 'best epoch': r['history']['best_epoch'],
                             'sec/epoch': np.mean(r['history']['epoch_time']), 'total min': r['history']['train_time_sec']/60, 'device': r['device']}
pd.DataFrame(hist).T.round(2)''',
]
build(cells, "notebooks/05_comparison_error_analysis.ipynb")
