# Code-Switching Analyzer — Application Documentation

## What the application does
The Code-Switching Analyzer takes a short social-media text that mixes Arabizi (Arabic written in Latin letters with Franco digits such as 3, 7 and 2), Arabic script, English and French. It returns three outputs: a language tag for every word, a normalised version of the text in which Franco words are rewritten in Arabic script, and the sentiment of the whole text (positive or negative) with a probability.

## How to start the application
From the project root folder run `python app/app.py`. The application opens in the web browser at http://127.0.0.1:7860. The trained models must exist in `results/models/`. Model 1 is trained by running notebook 02 or `python -m scripts.run_scratch`. Models 2 and 3 are trained by notebooks 03 and 04, preferably on a GPU such as Google Colab.

## How to analyse a text
Type or paste the text in the Text box, choose a model with the Model selector, and press the Analyze button or the Enter key. Example sentences are listed under the button; clicking one copies it into the Text box. The text can be in any mix of Arabizi, Arabic script, English and French. Very long texts are cut: the analyzer reads at most 64 words for sentiment and 128 words for language tagging.

## Uploading a text file
Under the text box on the Analyzer tab, choose a .txt file with one sentence per line and press "Analyze file". Every non-empty line (up to the first 50) is analysed with the model selected above, or with every model if "Compare all" is selected. The results appear on the page, and a CSV file with one row per line and model (text, tags, normalised text, sentiment, probability) can be downloaded under "Results (CSV)". Files saved as UTF-8 work best; files in the Windows Arabic code page (cp1256) are read too.

## Choosing a model
The Model selector offers the models that are trained on this machine. Model 1 is the Transformer built from scratch; it is small and fast and runs well on a laptop CPU. Model 2 is XLM-RoBERTa fine-tuned separately for language identification and for sentiment; it is large (about 280 million parameters per task). Model 3 is the multitask model: one shared XLM-RoBERTa encoder with two heads, so one model does both tasks, and it is the most accurate model overall. For Tunisian Arabizi sentiment, Model 1 is often the best choice. If a model is not trained yet, it is not shown in the list.

## Comparing models
Select "Compare all" in the Model selector to run every available model on the same text. The results are shown one under the other so that you can see where the models disagree, for example on a short ambiguous word such as "ma" or "la".

## Reading the language tags
Every word is shown in a coloured box with its tag. Blue means arabizi (Arabic in Latin letters), orange means english, violet means french, green means arabic (Arabic script), yellow means shared (named entities and words that belong to several languages, such as Allah, Lebanon or Facebook) and grey means other (punctuation, numbers, emoji, laughter). A legend with the colours is shown above the results.

## Normalised text
The normalised text rewrites every word tagged arabizi in Arabic script, using a character-level encoder-decoder Transformer that we trained from scratch on Latin–Arabic word pairs. For example "7aga" becomes "حاجة" and "3ayez" becomes "عايز". Arabic-script words are cleaned: diacritics and tatweel are removed, alef and yaa variants are unified and elongated letters are shortened. English words written in Arabic letters, such as "اوكي" or "موفي", are mapped back to Latin ("ok", "movie") using a small lexicon. English and French words are kept, only their letter repetitions are shortened ("soooo" becomes "soo"). Punctuation is never removed.

## Sentiment output
The sentiment line shows the predicted label, positive or negative, and the probability that the text is positive. A probability close to 0.5 means the model is unsure. The sentiment models were trained on Tunisian Arabizi YouTube comments (TUNIZI) and Egyptian Arabic tweets (ASTD), so texts from other dialects or topics can be less reliable. There is no neutral class.

## Supported languages and dialects
The language identification data comes mostly from Lebanese, Syrian, Jordanian, Palestinian and Egyptian users on Reddit and Twitter. The sentiment data covers Tunisian and Egyptian Arabic. The transliterator was trained on Moroccan Darija word pairs. Other dialects work, but with lower quality, especially for transliteration.

## Known limitations
Very short words such as "a", "la", "ma", "w" can belong to several languages, and the models sometimes tag them wrongly. French has very little training data (149 tokens), so French words are often tagged as English or Arabizi. Transliteration is exact for only about 44 percent of unseen words; the character error rate is about 18 percent. Sarcasm and mixed opinions are often misclassified. The models were trained on social-media text and are less reliable on formal text.

## Files and models used by the application
The application uses `src/pipeline.py`, which loads `results/models/m1_lid_char1_norm0_full.pt` and `m1_sent_char1_norm0_full.pt` for Model 1, `m2_lid_*` and `m2_sent_*` folders for Model 2, the `m3_mtl_*` folder for Model 3, and `translit_scratch_full.pt` for the transliterator. All models are loaded once, the first time they are selected, and then kept in memory.

## Asking the help chatbot
The Help chatbot tab answers questions about the application using only this documentation. It retrieves the most relevant sections with a BM25 search and shows them as the answer, together with the section names and retrieval scores, so every answer can be checked against the documentation. If the question is not covered, it says so instead of guessing.

## Troubleshooting
If the application says a model is not trained yet, run the corresponding notebook first. If Arabic text looks disconnected in plots, install `arabic-reshaper` and `python-bidi`. If XLM-RoBERTa cannot be downloaded, the machine has no access to huggingface.co; use Google Colab or copy the model folder manually. If the application is slow, choose Model 1, which runs on a CPU in milliseconds.
