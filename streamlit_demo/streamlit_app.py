"""Hosted live demo (Streamlit Community Cloud, free tier).  Same pipeline as app/app.py (Gradio), connected to the
trained models in results/models/.  Run locally from the project root:   streamlit run streamlit_demo/streamlit_app.py

The free host gives about 2.7 GB of RAM, enough for Model 1 and Model 3 together but not for Model 2 as well
(two more XLM-R encoders), so the hosted demo offers Models 1 and 3.  The Gradio app and the Colab notebook offer all three.
"""
import csv
import html
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import streamlit as st

from app.rag import DocBot
from src.pipeline import Analyzer, available

TAG_COLORS = {"arabizi": "#257de0", "english": "#f47230", "french": "#6a4ce2", "arabic": "#00b894",
              "shared": "#f2a600", "other": "#9c9c9c"}
NAMES = {"m1": "Model 1 – Transformer from scratch", "m3": "Model 3 – multitask XLM-R"}
MAX_LINES = 50
EXAMPLES = ["el movie كانت gamda gedan", "ana msh 3ayez 7aga mn el nas dool",
            "this film was 7elw awi bas el ending was bad", "ya3tik el sa7a merci beaucoup", "الفيلم ده تحفة بجد"]

st.set_page_config(page_title="Code-Switching Analyzer", page_icon="🔤", layout="centered")


@st.cache_resource(show_spinner="Loading the model (the first time takes up to a minute)…")
def get(which):
    return Analyzer(which)


@st.cache_resource
def bot():
    return DocBot()


def render(res, title):
    chips = " ".join(
        f'<span style="display:inline-block;margin:2px;padding:2px 6px;border-radius:4px;'
        f'border:2px solid {TAG_COLORS[t]};"><b>{html.escape(w)}</b> '
        f'<small style="color:{TAG_COLORS[t]}">{t}</small></span>' for w, t in zip(res["tokens"], res["tags"]))
    s = res["sentiment"]
    color = "#008a17" if s == "positive" else "#ec4647"
    return (f"<h4 style='margin-bottom:4px'>{title}</h4><div dir='auto'>{chips}</div>"
            f"<p><b>Normalised:</b> <span dir='auto'>{html.escape(res['normalized'])}</span><br>"
            f"<b>Sentiment:</b> <b style='color:{color}'>{s}</b> (p(positive) = {res['p_positive']})</p>")


avail = available()
keys_all = [k for k in NAMES if avail[k]]
legend = " ".join(f'<span style="color:{c}">■ {t}</span>' for t, c in TAG_COLORS.items())

st.title("Cross-Lingual Code-Switching Analyzer")
st.caption("Arabizi (Franco) · Arabic · English · French — word-level language tags, normalisation and sentiment. "
           "NLP Final Project, Option 1 · Moamen Mohamed, Omar Ahmed, Belal Salah, Mahmoud Magdy, Ziad Nasser · "
           "[Code and report on GitHub](https://github.com/MoamenAlbanna/Arabizi-CS-Analyzer)")

tab_an, tab_help = st.tabs(["Analyzer", "Help chatbot (RAG)"])

with tab_an:
    choice = st.radio("Model", [NAMES[k] for k in keys_all] + ["Compare all"], horizontal=True)
    keys = keys_all if choice == "Compare all" else [k for k in keys_all if NAMES[k] == choice]
    st.caption("This free host has room for Models 1 and 3. Model 2 (two separate XLM-R encoders) runs in the "
               "Colab notebook and the local app.")
    example = st.selectbox("Example sentences", ["(type your own)"] + EXAMPLES)
    text = st.text_area("Text", value="" if example == "(type your own)" else example, height=80,
                        placeholder="e.g. el movie كانت gamda gedan")
    if st.button("Analyze", type="primary"):
        if not text.strip():
            st.info("Please type a sentence (Arabizi / Arabic / English / French).")
        else:
            st.markdown(legend, unsafe_allow_html=True)
            for k in keys:
                st.markdown(render(get(k)(text), NAMES[k]), unsafe_allow_html=True)

    st.divider()
    st.markdown("**Or upload a text file** (.txt, one sentence per line, up to 50 lines). Every line is analysed "
                "with the model chosen above; the results can be downloaded as a CSV.")
    up = st.file_uploader("Text file", type=["txt"])
    if up is not None and st.button("Analyze file"):
        raw = up.getvalue()
        for enc in ("utf-8-sig", "cp1256", "latin-1"):
            try:
                content = raw.decode(enc); break
            except UnicodeDecodeError:
                continue
        lines = [l.strip() for l in content.splitlines() if l.strip()]
        if not lines:
            st.info("The file has no text.")
        else:
            if len(lines) > MAX_LINES:
                st.caption(f"Showing the first {MAX_LINES} of {len(lines)} lines.")
            rows = []
            st.markdown(legend, unsafe_allow_html=True)
            for n, line in enumerate(lines[:MAX_LINES], 1):
                for k in keys:
                    r = get(k)(line)
                    st.markdown(render(r, f"Line {n} · {NAMES[k]}"), unsafe_allow_html=True)
                    rows.append({"line": n, "text": line, "model": NAMES[k],
                                 "tags": " ".join(f"{w}/{t}" for w, t in zip(r["tokens"], r["tags"])),
                                 "normalised": r["normalized"], "sentiment": r["sentiment"], "p_positive": r["p_positive"]})
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            st.download_button("Download results (CSV)", buf.getvalue().encode("utf-8-sig"), "analysis.csv", "text/csv")

with tab_help:
    q = st.text_input("Ask a question about the application", value="How do I compare the models?")
    if st.button("Ask"):
        a = bot().answer(q)
        st.markdown(a["answer"])
        st.markdown("*Retrieved sections:*\n" + "\n".join(f"- **{t}** (BM25 score {s:.2f})" for t, _, s in a["sources"]))
