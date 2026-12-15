# Bangla-English Sentiment Analysis

Sentiment analysis for Bangla-English code-mixed text — the way we actually type on social media, like "movie ta onek valo chilo".

## What it does

Classifies a short text as positive, negative or neutral.

## Step 1 (done)

Notebook: `01_bangla_english_sentiment_analysis.ipynb` (run in Google Colab)

- Dataset: [asfaqur/bn_code_mix_sentiment_dataset](https://huggingface.co/datasets/asfaqur/bn_code_mix_sentiment_dataset) from Hugging Face
- After cleaning and removing train/test overlap: train 14,432 / test 1,793
- Model: TF-IDF (1-2 grams) + Logistic Regression, saved as one pipeline
- Test accuracy: 74.68%

Examples:
- "Ajker class ta onek bhalo chilo, really enjoyed it!" -> positive (93.85%)
- "Ei app ta pura faltu, bar bar crash kore." -> negative (85.61%)
- "Kalke class koytay start hobe?" -> neutral (62.75%)

## What I learned

Neutral is the hardest class. Also, removing duplicate texts that appear in both train and test matters — otherwise the accuracy looks better than it really is.

## Web app

Live demo: https://bangla-sentiment-arafat254.streamlit.app/

Run locally: `streamlit run streamlit_app.py`

## TODO

- [ ] Try character n-grams for spelling variations (bhalo / valo / vlo)
