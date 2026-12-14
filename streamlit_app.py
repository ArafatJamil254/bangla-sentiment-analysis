import pickle
import re
from pathlib import Path

import streamlit as st


MODEL_PATH = Path(__file__).resolve().parent / "sentiment_model.pkl"
DISPLAY_ORDER = ("positive", "neutral", "negative")


def clean_text(text):
    text = text.lower()
    text = re.sub(r"(?:https?://|www\.)\S+", " ", text)
    text = re.sub(r"[^a-z0-9\u0980-\u09FF\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource
def load_model():
    # Load only the trusted model saved in Step 1.
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


def show_prediction(model, text):
    # Use the model's own class order for its probabilities.
    prediction = model.predict([text])[0]
    scores = model.predict_proba([text])[0]
    probabilities = dict(zip(model.classes_, scores))

    confidence = probabilities[prediction]
    st.markdown(f"**{prediction.capitalize()} \u2014 {confidence:.1%}**")

    rows = []
    for label in DISPLAY_ORDER:
        probability = probabilities[label]
        rows.append(
            '<div class="probability-row">'
            f'<span>{label.capitalize()}</span>'
            '<div class="probability-track" aria-hidden="true">'
            f'<div class="probability-fill" style="width:{probability:.1%}"></div>'
            '</div>'
            f'<span class="probability-value">{probability:.1%}</span>'
            '</div>'
        )

    st.markdown("".join(rows), unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="Bangla Sentiment", layout="centered")

    st.markdown(
        """
        <style>
        .block-container {
            max-width: 760px;
            padding-top: 4rem;
            padding-bottom: 2rem;
        }
        h1.app-title {
            font-size: 1.7rem;
            font-weight: 600;
            padding: 0;
            margin: 0;
        }
        p.app-subtitle {
            color: #666;
            font-size: 0.9rem;
            margin: 0.4rem 0 0.9rem;
        }
        .stTextArea [data-baseweb="textarea"] {
            background: #fff;
            border: 1px solid #d9d9d9;
            border-radius: 6px;
        }
        .stTextArea [data-baseweb="textarea"]:focus-within {
            border-color: #c62828;
        }
        .stTextArea textarea {
            background: #fff;
            font-size: 1rem;
            line-height: 1.5;
        }
        .stButton > button {
            width: auto;
            padding: 0.45rem 1rem;
            border-radius: 6px;
        }
        .probability-row {
            display: grid;
            grid-template-columns: 75px minmax(0, 1fr) 58px;
            align-items: center;
            gap: 12px;
            margin: 0.65rem 0;
            font-size: 0.9rem;
        }
        .probability-track {
            height: 5px;
            background: #ededed;
            border-radius: 3px;
            overflow: hidden;
        }
        .probability-fill {
            height: 100%;
            background: #777;
            border-radius: 3px;
        }
        .probability-value {
            text-align: right;
            font-variant-numeric: tabular-nums;
        }
        p.baseline-note {
            color: #666;
            font-size: 0.82rem;
            margin: 1.8rem 0 0;
        }
        </style>
        <h1 class="app-title">Bangla Sentiment</h1>
        <p class="app-subtitle">TF-IDF + Logistic Regression &middot; Test accuracy 74.68%</p>
        """,
        unsafe_allow_html=True,
    )

    try:
        model = load_model()
    except FileNotFoundError:
        st.error("sentiment_model.pkl is missing. Put it beside streamlit_app.py.")
        st.stop()
    except Exception:
        st.error("Could not load the model. Check the pickle file and scikit-learn version.")
        st.stop()

    text = st.text_area(
        "Enter a sentence",
        placeholder="Ajker class ta onek bhalo chilo, really enjoyed it!",
        height=140,
        label_visibility="collapsed",
    )

    if st.button("Check sentiment", type="primary"):
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            cleaned = clean_text(text)
            if not cleaned:
                st.warning("No text left after cleaning. Please enter a sentence.")
            else:
                show_prediction(model, cleaned)

    st.markdown(
        '<p class="baseline-note">Baseline model. Sarcasm or unusual spelling may mislead it.</p>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
