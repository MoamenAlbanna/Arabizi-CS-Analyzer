# Cross-Lingual Code-Switching Analyzer

(NLP Final Project — Option 1)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MoamenAlbanna/Arabizi-CS-Analyzer/blob/main/notebooks/00_run_on_colab.ipynb) — run the demo in the browser, nothing to install.

📄 Bonus paper (ACL format): [`paper/paper.pdf`](paper/paper.pdf) · Report: [`docs/Project_Report.pdf`](docs/Project_Report.pdf)

Takes social-media text that mixes **Arabizi (Franco)**, **Arabic script**, **English** and **French** and returns:

1. a **language tag for every word** (`arabizi`, `english`, `french`, `arabic`, `shared` = named entity / shared word, `other`);
2. a **normalised text**: Franco words rewritten in Arabic script by a from-scratch Transformer encoder–decoder, Arabic orthography normalised, English-in-Arabic-letters mapped back;
3. the **sentiment** of the text (positive / negative).

```
Input : el movie كانت gamda gedan
Tags  : el/arabizi movie/english كانت/arabic gamda/arabizi gedan/arabizi
Norm  : ال movie كانت جمدة جدا        (Model 1 pipeline; transliteration quality: CER 0.185)
Sent  : positive (p = 0.999)
```

## Three modelling approaches
| | What | Where |
|---|---|---|
| **Model 1** | Transformer **implemented from scratch** in PyTorch (own scaled-dot-product attention, multi-head attention, positional encoding, encoder, decoder, padding & causal masks). Encoder + tagging head for LID, encoder + pooling head for sentiment, encoder–decoder for Franco→Arabic transliteration. Word embeddings + character CNN. | `src/scratch_transformer.py`, `src/models_scratch.py`, `notebooks/02_*` |
| **Model 2** | **XLM-RoBERTa-base** fine-tuned with Hugging Face Transformers, separately for LID (first-sub-word tagging) and sentiment (`<s>` classification). | `src/exp_hf.py`, `notebooks/03_*` |
| **Model 3** | **Multitask**: one shared XLM-R encoder, two heads (LID + sentiment), trained jointly; compared with the separate Model-2 runs. A scratch-encoder multitask variant is also reported. | `src/exp_hf.py`, `notebooks/04_*` |

Required ablations (with/without normalisation, with/without character features) are run for Model 1 (notebook 02) and Model 2 (notebook 03).

## Data
| Use | Dataset | Licence / citation |
|---|---|---|
| Word-level LID | Shehadi & Wintner (2022), *Identifying Code-switching in Arabizi*, WANLP — 2,642 sentences, 29,810 tokens (Reddit + Twitter) | see `data/raw/ARABIZI_README.md` |
| Sentiment (Arabizi, Tunisian) | TUNIZI (Fourati et al., 2020) — 3,000 YouTube comments | as published by iCompass |
| Sentiment (Arabic script, Egyptian) | ASTD (Nabil et al., 2015) — POS/NEG tweets only | GPL-2.0 (`data/raw/ASTD_LICENSE`) |
| Transliteration pairs | DODa — Darija Open Dataset (Latin↔Arabic) | CC BY-NC 4.0 (`data/raw/DODA_LICENSE`) |
| Self-annotated sample | 150 Reddit sentences from the same corpus' raw part, + guidelines; the first 75 (979 tokens) labelled independently by Belal Salah (A) and Mahmoud Magdy (B): token κ 0.78 (0.84 on words), sentiment κ 0.48. Both annotators saw Model 3's suggestions, so agreement is an upper bound | `annotation/` |

All raw files are in `data/raw/`; `python -m src.data` rebuilds the cleaned splits in `data/processed/` (LID split **by post**, 80/10/10, seed 42; sentiment stratified by source × label).

## Repository layout
```
src/                  data.py  normalize.py  vocab.py  scratch_transformer.py  models_scratch.py
                      exp_scratch.py (Model 1 + scratch MTL)  exp_hf.py (Models 2 & 3)
                      train_utils.py  cs_stats.py  analysis.py  pipeline.py  plotstyle.py
                      baselines.py (CRF, TF-IDF)  robustness.py (research bonus 5.3)
notebooks/            01_EDA_preprocessing_tokenization   02_model1_scratch_transformer
                      03_model2_xlmr_finetuning           04_model3_multitask
                      05_comparison_error_analysis
scripts/              run_scratch.py (all Model-1 runs)  run_robustness.py  eval_self_annotated.py  make_nb*.py (notebook sources)
app/                  app.py (Gradio demo with text and .txt upload, bonus 5.1)
streamlit_demo/       streamlit_app.py (hosted live demo, Models 1 and 3, for Streamlit Community Cloud)  rag.py (documentation chatbot, bonus 5.2)
docs/                 APP_DOCUMENTATION.md (RAG knowledge base)
annotation/           ANNOTATION_GUIDELINES.md, sample CSVs, agreement.py
data/lexicons/        en_to_arabizi_swap.csv (148-word swap lexicon for the robustness study)
results/              *.json (metrics, histories, per-sentence predictions), figures/, models/
```

## Reproduce
```bash
pip install -r requirements.txt
python -m src.data                                  # cleaned splits + data_report.json
python -m src.baselines                             # CRF and TF-IDF baselines (seconds)
python -m scripts.run_scratch translit              # scratch encoder-decoder transliterator (~20 min CPU)
jupyter nbconvert --execute --inplace notebooks/01_EDA_preprocessing_tokenization.ipynb
jupyter nbconvert --execute --inplace notebooks/02_model1_scratch_transformer.ipynb   # Model 1 + ablations (~25 min CPU)
# Models 2 & 3 need huggingface.co (+ hf.co download servers); ~3.5 h on 2 CPU cores, minutes on a GPU
python -m scripts.run_hf all                        # trains Model 2, Model 3 and the XLM-R ablations (resumable)
jupyter nbconvert --execute --inplace notebooks/03_model2_xlmr_finetuning.ipynb   # loads those runs (RETRAIN=False)
jupyter nbconvert --execute --inplace notebooks/04_model3_multitask.ipynb
jupyter nbconvert --execute --inplace notebooks/05_comparison_error_analysis.ipynb
python -m scripts.run_robustness                    # research bonus: synthetic code-switching (~12 min CPU)
python scripts/make_robustness_fig.py
python app/app.py                                   # demo at http://127.0.0.1:7860
streamlit run streamlit_demo/streamlit_app.py       # the same demo in Streamlit (what the hosted link runs)
```
The XLM-R checkpoints for the demo app are included in `results/models/compact8/` (~82 MB each). They hold only the trained weights, stored in 8 bits (99.9 % of LID tags and 99.3 % of sentiment labels identical to the full model); the frozen word-embedding matrix is re-read from the `xlm-roberta-base` download (internet needed the first time). `python -m scripts.run_hf main` retrains them from scratch instead.
Seeds are fixed (42; Model-1 main runs repeated with seeds 1 and 2). Every number in the report is read from `results/*.json`, produced by the code above.

## Results (test sets)
| Model | LID acc | LID macro-F1 | Sentiment macro-F1 |
|---|---|---|---|
| Model 1 — scratch Transformer (chars, no norm) | 0.928 | 0.760 (0.775 ± 0.012 over 3 seeds) | 0.758 |
| Model 1 — best ablation (chars + norm) | 0.940 | 0.782 | — |
| Multitask, scratch encoder | 0.928 | 0.748 | 0.739 |
| Baselines: CRF (LID) · TF-IDF + LR (sentiment) | 0.946 | 0.838 | 0.788 (Tunisian Arabizi 0.803) |
| Model 2 — XLM-R, separate | 0.964 | 0.878 | 0.748 |
| **Model 3 — XLM-R, multitask** | 0.963 | **0.896** | **0.798** |

Sentiment by dialect/script (macro-F1): Egyptian Arabic script — M1 0.688, M2 0.819, M3 0.842; Tunisian Arabizi — M1 0.789, M2 0.685, M3 0.752.
XLM-R runs: CPU only (2 cores), word-embedding matrix frozen to fit 8 GB RAM (86M of 278M parameters trained), up to 5 epochs; `python -m scripts.run_hf main` reproduces them (set `HF_FREEZE_EMB=0` on a GPU to fine-tune everything).

Transliterator (2,694 unseen words): exact match 0.438 / CER 0.185 vs. rule baseline 0.335 / 0.224.
Full tables: `results/headline_comparison.csv`, `results/ablations.csv`, `results/hparam_sweep_m1_lid.json`, notebook 05.

## Research bonus: robustness to synthetic code-switching
117 English-only test sentences are turned into code-switched text by swapping English words for Levantine/Egyptian Arabic from a 148-word lexicon checked by a native-speaker team member (Omar Ahmed), in Arabizi or Arabic script, at rates up to 39 % of all tokens (3 seeds per rate). Overall LID token accuracy:

| Model | No switches | Arabizi, 16 % | Arabizi, 39 % | Arabic script, 16 % | Arabic script, 39 % |
|---|---|---|---|---|---|
| CRF baseline | 96.5 | 89.5 | 84.0 | 96.0 | 95.4 |
| Model 1 (scratch) | 95.7 | 88.4 | 85.2 | 95.4 | 93.6 |
| Model 2 (XLM-R) | 96.2 | 90.7 | 90.1 | 91.3 | 93.3 |
| Model 3 (XLM-R multitask) | 95.9 | 91.2 | 90.2 | 89.4 | 92.2 |

XLM-R degrades least on Arabizi switches, but tags only 43–46 % of lone Arabic-script words correctly (mostly as English), where Model 1 and the CRF are near 100 %: only 1.9 % of Arabic-script training words appear inside a sentence in another language. Details: report section 9.3, `results/robustness.json`, `results/figures/robustness_switch_rate.png`.

## Self-annotated sample and dataset release
`annotation/` holds the 150-sentence sample, the guidelines, both annotators' labels for the first 75 sentences (`self_annotation_sample_tokens_prefilled.csv`: `annotator_A`, `annotator_B`; `self_annotation_sample_sentences.csv`: `sentiment_A`, `sentiment_B`) and the labelling workbooks. `python annotation/agreement.py` prints agreement; `python -m scripts.eval_self_annotated` scores every model on the 859 tokens both annotators agree on (`results/self_annotation_results.json`):

| System | Accuracy | Macro-F1 |
|---|---|---|
| Corpus automatic tagger | 0.942 | 0.843 |
| CRF baseline | 0.922 | 0.842 |
| Model 1 (scratch) | 0.907 | 0.822 |
| Model 2 (XLM-R) | 0.960 | 0.895 |
| Model 3 (XLM-R multitask) | 0.970 | 0.919 |

Model 3 is favoured on this sample because both annotators saw its suggestions (report sections 2, 6 and 9.4).

## Use of AI assistance
Parts of the code, documentation and analysis were drafted with an AI assistant (Claude, Anthropic) and then reviewed, run and checked by the team, as required by the course's academic-integrity rules. Every team member must be able to explain every component — see the per-component explanations in notebooks 02–04.

## Individual contributions
| Member | Main part | Model / experiment owned | Code and notebooks |
|---|---|---|---|
| 1 · Moamen Mohamed (2305328) | Data and annotation | Baselines: CRF (language ID), TF-IDF + logistic regression (sentiment) | `src/data.py`, `src/baselines.py`, notebook 01, `annotation/` |
| 2 · Omar Ahmed (2305082) | Preprocessing and Franco normalisation | Normaliser (scratch transliterator) and normalisation ablation | `src/normalize.py`, `run_translit` / `build_normalized_sentiment` in `src/exp_scratch.py` |
| 3 · Belal Salah (2305335) | Model 1: Transformer from scratch | Character-feature ablation, hyper-parameter search | `src/scratch_transformer.py`, `src/models_scratch.py`, `src/vocab.py`, notebook 02, `scripts/hparam_sweep.py` |
| 4 · Mahmoud Magdy (2305332) | Model 2: XLM-R fine-tuning | Evaluation and error analysis | `src/exp_hf.py`, `src/train_utils.py`, `src/analysis.py`, `src/cs_stats.py`, notebook 03 |
| 5 · Ziad Nasser (2305438) | Model 3: multitask | Comparison, system integration and demo | notebooks 04–05, `src/pipeline.py`, `app/app.py`, `app/rag.py` |

**Shared work.** Self-annotated sample: Belal Salah (annotator A) and Mahmoud Magdy (annotator B) labelled it independently. Robustness study: designed and discussed by the whole team; Omar Ahmed checked the swap lexicon.
