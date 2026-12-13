# Bangla-English Sentiment Analysis

Sentiment analysis for Bangla-English code-mixed text — the way we actually type on social media, like "movie ta onek valo chilo".

## What it does

Classifies a short text as positive, negative or neutral.

## Step 1 (done)

Notebook: `sentiment_analysis_step1.ipynb` (run in Google Colab)

- Dataset: Bengali-English code-mixed sentiment dataset from Hugging Face
- After cleaning: train 14,512 / test 1,820
- Model: TF-IDF (1-2 grams, 20k features) + Logistic Regression
- Test accuracy: 75.99%

Example:
- "movie ta onek valo chilo, khub moja paisi" -> positive (0.98)
- "service ta khub baje, ar kokhono ashbo na" -> negative (0.92)

## What I learned

Neutral is the hardest class. "ajke weather ta normal" got predicted as negative, because neutral sentences often have no strong sentiment words.

## TODO

- [ ] Web app (type text, get sentiment + confidence)
- [ ] Live demo
- [ ] Try Bangla script text too, not only Roman Bangla
