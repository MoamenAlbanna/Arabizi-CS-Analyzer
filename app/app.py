"""Interactive demo (bonus 5.1).  Run from the project root:   python app/app.py
Opens a Gradio web app at http://127.0.0.1:7860 connected to the trained models in results/models/.
"""
import html
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gradio as gr

from src.pipeline import Analyzer, available
from app.rag import DocBot

TAG_COLORS = {"arabizi": "#257de0", "english": "#f47230", "french": "#6a4ce2", "arabic": "#00b894",
              "shared": "#f2a600", "other": "#9c9c9c"}
NAMES = {"m1": "Model 1 – Transformer from scratch", "m2": "Model 2 – fine-tuned XLM-R (separate)",
         "m3": "Model 3 – multitask XLM-R"}
_cache = {}


def get(which):
    if which not in _cache:
        _cache[which] = Analyzer(which)
    return _cache[which]


def render(res, title):
    chips = " ".join(
        f'<span style="display:inline-block;margin:2px;padding:2px 6px;border-radius:4px;'
        f'border:2px solid {TAG_COLORS[t]};"><b>{html.escape(w)}</b> '
        f'<small style="color:{TAG_COLORS[t]}">{t}</small></span>' for w, t in zip(res["tokens"], res["tags"]))
    s = res["sentiment"]
    badge = f'<b style="color:{"#008a17" if s == "positive" else "#ec4647"}">{s}</b> (p(positive) = {res["p_positive"]})'
    return (f"<h4>{title}</h4><div dir='auto'>{chips}</div>"
            f"<p><b>Normalised:</b> <span dir='auto'>{html.escape(res['normalized'])}</span></p>"
            f"<p><b>Sentiment:</b> {badge}</p>")


LEGEND = " ".join(f'<span style="color:{c}">■ {t}</span>' for t, c in TAG_COLORS.items())
MAX_LINES = 50


def model_keys(choice):
    avail = available()
    return [k for k in NAMES if avail[k]] if choice == "Compare all" else [k for k, v in NAMES.items() if v == choice]


def analyze(text, choice):
    if not text.strip():
        return "<i>Please type a sentence (Arabizi / Arabic / English / French).</i>"
    avail = available()
    keys = model_keys(choice)
    out = []
    for k in keys:
        if not avail[k]:
            out.append(f"<p>{NAMES[k]} is not trained yet (see README).</p>"); continue
        out.append(render(get(k)(text), NAMES[k]))
    return f"<p>{LEGEND}</p>" + "<hr>".join(out)


def read_text_file(path):
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp1256", "latin-1"):    # UTF-8 first, then the usual Windows Arabic code page
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue


def analyze_file(path, choice):
    """Uploaded .txt file: every non-empty line is analysed as one text (first 50 lines).
    Returns the results page and a CSV with one row per line and model."""
    import csv, tempfile
    if not path:
        return "<i>Choose a .txt file with one sentence per line.</i>", None
    lines = [l.strip() for l in read_text_file(path).splitlines() if l.strip()]
    if not lines:
        return "<i>The file has no text.</i>", None
    note = f"<p><i>Showing the first {MAX_LINES} of {len(lines)} lines.</i></p>" if len(lines) > MAX_LINES else ""
    lines = lines[:MAX_LINES]
    rows, blocks = [], []
    for n, line in enumerate(lines, 1):
        parts = []
        for k in model_keys(choice):
            r = get(k)(line)
            parts.append(render(r, f"Line {n} · {NAMES[k]}"))
            rows.append({"line": n, "text": line, "model": NAMES[k],
                         "tags": " ".join(f"{w}/{t}" for w, t in zip(r["tokens"], r["tags"])),
                         "normalised": r["normalized"], "sentiment": r["sentiment"], "p_positive": r["p_positive"]})
        blocks.append("".join(parts))
    out = tempfile.NamedTemporaryFile("w", suffix="_analysis.csv", delete=False, newline="", encoding="utf-8-sig")
    with out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return f"<p>{LEGEND}</p>{note}" + "<hr>".join(blocks), out.name


avail = available()
choices = [v for k, v in NAMES.items() if avail[k]] + ["Compare all"]
bot = DocBot()


def ask(q):
    a = bot.answer(q)
    src = "\n".join(f"- **{t}** (BM25 score {s:.2f})" for t, _, s in a["sources"])
    return f"{a['answer']}\n\n*Retrieved sections:*\n{src}"


with gr.Blocks(title="Code-Switching Analyzer") as demo:
    gr.Markdown("# Cross-Lingual Code-Switching Analyzer\nArabizi (Franco) · Arabic · English · French — "
                "word-level language tags, normalisation and sentiment.")
    with gr.Tab("Analyzer"):
        with gr.Row():
            inp = gr.Textbox(label="Text", value="el movie كانت gamda gedan", lines=2)
            sel = gr.Radio(choices, value=choices[0], label="Model")
        btn = gr.Button("Analyze", variant="primary")
        out = gr.HTML()
        gr.Examples([["el movie كانت gamda gedan"], ["ana msh 3ayez 7aga mn el nas dool"],
                     ["this film was 7elw awi bas el ending was bad"], ["ya3tik el sa7a merci beaucoup"],
                     ["الفيلم ده تحفة بجد"]], inputs=inp)
        btn.click(analyze, [inp, sel], out); inp.submit(analyze, [inp, sel], out)
        gr.Markdown("**Or upload a text file** (.txt, one sentence per line, up to 50 lines). "
                    "Every line is analysed with the model chosen above; the results can be downloaded as a CSV.")
        with gr.Row():
            upl = gr.File(label="Text file", file_types=[".txt"], type="filepath")
            csv_out = gr.File(label="Results (CSV)")
        gr.Button("Analyze file").click(analyze_file, [upl, sel], [out, csv_out])
    with gr.Tab("Help chatbot (RAG)"):
        q = gr.Textbox(label="Ask a question about the application", value="How do I compare the models?")
        qa = gr.Markdown()
        gr.Button("Ask").click(ask, q, qa); q.submit(ask, q, qa)

if __name__ == "__main__":
    # On Google Colab (or with GRADIO_SHARE=1) also make a public share link.
    demo.launch(share="google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
                or os.environ.get("GRADIO_SHARE") == "1")
