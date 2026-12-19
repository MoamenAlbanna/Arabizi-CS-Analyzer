"""Draws the system / architecture diagrams used in the report and slides."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from src import plotstyle as PS

def box(ax, x, y, w, h, text, fc="#ffffff", ec=PS.INK2, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, color=PS.INK, weight="bold" if bold else "normal", wrap=True)

def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=PS.INK2, lw=1.2))

# ---------- 1. system pipeline
fig, ax = plt.subplots(figsize=(12, 4.2)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.2); ax.axis("off")
box(ax, 0.1, 1.7, 1.7, 0.8, "Input text\n“el movie كانت\ngamda gedan”", "#f9f9f9")
box(ax, 2.2, 1.7, 1.6, 0.8, "Tokeniser\nwords + chars /\nSentencePiece", "#f9f9f9")
box(ax, 4.3, 2.8, 2.4, 0.9, "Language-ID tagger\n(Model 1 / 2 / 3)", "#cce3fd", bold=True)
box(ax, 4.3, 0.5, 2.4, 0.9, "Sentiment classifier\n(Model 1 / 2 / 3)", "#cce3fd", bold=True)
box(ax, 7.3, 2.8, 2.3, 0.9, "Normaliser\nFranco→Arabic seq2seq\n(scratch enc-dec) + rules", "#caecc8")
box(ax, 10.1, 3.05, 1.8, 0.65, "token tags", "#ffffff")
box(ax, 10.1, 2.15, 1.8, 0.65, "normalised text", "#ffffff")
box(ax, 10.1, 0.6, 1.8, 0.65, "positive / negative", "#ffffff")
arrow(ax, 1.8, 2.1, 2.2, 2.1); arrow(ax, 3.8, 2.3, 4.3, 3.1); arrow(ax, 3.8, 1.9, 4.3, 1.0)
arrow(ax, 6.7, 3.25, 7.3, 3.25); arrow(ax, 9.6, 3.4, 10.1, 3.4); arrow(ax, 9.6, 3.0, 10.1, 2.5)
arrow(ax, 6.7, 0.95, 10.1, 0.95)
ax.text(8.45, 2.45, "only tokens tagged arabizi\nare transliterated", ha="center", fontsize=8, color=PS.INK2)
ax.text(5.5, 2.05, "Model 3: ONE shared encoder\nfeeds both heads", ha="center", fontsize=8, color=PS.INK2, style="italic")
plt.savefig("results/figures/diagram_pipeline.png"); plt.close()

# ---------- 2. the three models
fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
for ax in axes: ax.set_xlim(0, 4); ax.set_ylim(0, 6); ax.axis("off")
a = axes[0]; a.set_title("Model 1 — Transformer from scratch", fontsize=11)
box(a, 0.2, 0.2, 1.6, 0.6, "word ids", "#f9f9f9"); box(a, 2.2, 0.2, 1.6, 0.6, "char ids", "#f9f9f9")
box(a, 0.2, 1.1, 1.6, 0.6, "word emb (128)"); box(a, 2.2, 1.1, 1.6, 0.6, "char-CNN (96)")
box(a, 0.7, 2.0, 2.6, 0.6, "concat → Linear(128) + sin PE")
box(a, 0.7, 2.9, 2.6, 1.2, "Encoder layer × 2\npre-LN · 4-head self-attn\n(own MHA + masks) · FFN 256", "#cce3fd", bold=True)
box(a, 0.2, 4.5, 1.6, 0.8, "tag head\n(per token)", "#caecc8"); box(a, 2.2, 4.5, 1.6, 0.8, "sentiment head\n(mean pool)", "#f7d9ca")
for x in (1.0, 3.0): arrow(a, x, 0.8, x, 1.1)
arrow(a, 1.0, 1.7, 1.5, 2.0); arrow(a, 3.0, 1.7, 2.5, 2.0); arrow(a, 2.0, 2.6, 2.0, 2.9)
arrow(a, 1.5, 4.1, 1.0, 4.5); arrow(a, 2.5, 4.1, 3.0, 4.5)
a.text(2.0, 5.65, "separate models per task (same design)", ha="center", fontsize=8, color=PS.INK2)
b = axes[1]; b.set_title("Model 2 — fine-tuned XLM-R (separate)", fontsize=11)
for k, (x, head, col) in enumerate([(0.15, "LID head on\n1st sub-word", "#caecc8"), (2.15, "sentiment head\non <s>", "#f7d9ca")]):
    box(b, x, 0.4, 1.7, 0.7, "SentencePiece\nsub-words", "#f9f9f9")
    box(b, x, 1.5, 1.7, 2.3, "XLM-R base\n12 layers\n768 hidden\n(pretrained)", "#cce3fd", bold=True)
    box(b, x, 4.3, 1.7, 0.9, head, col)
    arrow(b, x+0.85, 1.1, x+0.85, 1.5); arrow(b, x+0.85, 3.8, x+0.85, 4.3)
b.text(2.0, 5.65, "two encoders, each fine-tuned on one task", ha="center", fontsize=8, color=PS.INK2)
c = axes[2]; c.set_title("Model 3 — multitask (shared encoder)", fontsize=11)
box(c, 1.0, 0.4, 2.0, 0.7, "SentencePiece sub-words", "#f9f9f9")
box(c, 0.7, 1.5, 2.6, 2.3, "ONE shared XLM-R encoder\n(updated by both tasks;\nbatches alternate between\nLID and sentiment)", "#cce3fd", bold=True)
box(c, 0.15, 4.3, 1.7, 0.9, "LID head", "#caecc8"); box(c, 2.15, 4.3, 1.7, 0.9, "sentiment head", "#f7d9ca")
arrow(c, 2.0, 1.1, 2.0, 1.5); arrow(c, 1.5, 3.8, 1.0, 4.3); arrow(c, 2.5, 3.8, 3.0, 4.3)
c.text(2.0, 5.65, "loss = CE(task of the batch)", ha="center", fontsize=8, color=PS.INK2)
plt.tight_layout(); plt.savefig("results/figures/diagram_models.png"); plt.close()

# ---------- 3. transliterator encoder-decoder
fig, ax = plt.subplots(figsize=(10, 3.4)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.4); ax.axis("off")
box(ax, 0.1, 1.3, 1.6, 0.8, "g a m d a\n(Latin chars)", "#f9f9f9")
box(ax, 2.1, 1.0, 2.4, 1.4, "Encoder × 3\nself-attn (padding mask)\n+ FFN", "#cce3fd", bold=True)
box(ax, 5.3, 1.0, 2.6, 1.4, "Decoder × 3\nmasked self-attn (causal)\ncross-attn → encoder\n+ FFN", "#caecc8", bold=True)
box(ax, 8.3, 1.3, 1.6, 0.8, "ج ا م د ة\n(Arabic chars)", "#f9f9f9")
box(ax, 5.3, 0.05, 2.6, 0.6, "<bos> + previous outputs", "#ffffff")
arrow(ax, 1.7, 1.7, 2.1, 1.7); arrow(ax, 4.5, 1.7, 5.3, 1.7); arrow(ax, 7.9, 1.7, 8.3, 1.7); arrow(ax, 6.6, 0.65, 6.6, 1.0)
ax.text(4.9, 2.6, "memory (K, V)", ha="center", fontsize=8, color=PS.INK2)
ax.text(5.0, 3.1, "Character-level Transformer encoder–decoder (all components written from scratch), greedy decoding", ha="center", fontsize=9, color=PS.INK)
plt.savefig("results/figures/diagram_translit.png"); plt.close()
print("ok")
