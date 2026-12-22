
import re
from pathlib import Path

import joblib
import nltk
import pandas as pd
import streamlit as st

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Samsung Review Sentiment Analysis",
    page_icon="📱",
    layout="wide"
)


# --------------------------------------------------
# 2. NLTK SETUP
# --------------------------------------------------

@st.cache_resource
def setup_nltk():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)

    return (
        set(stopwords.words("english")),
        WordNetLemmatizer()
    )


stop_words, lemmatizer = setup_nltk()

# Preserve negation words because they affect sentiment.
NEGATION_WORDS = {"no", "not", "nor", "never", "neither"}
stop_words = stop_words - NEGATION_WORDS


# --------------------------------------------------
# 3. LOAD TRAINED MODEL FILES
# --------------------------------------------------

@st.cache_resource
def load_all_artifacts():

    base_dir = Path(__file__).resolve().parent.parent
    model_dir = base_dir / "models"

    required_files = {
        "model": model_dir / "linear_svm_model.pkl",
        "encoder": model_dir / "label_encoder.pkl",
        "tfidf_vectorizer": model_dir / "tfidf_vectorizer.pkl"
    }

    artifacts = {}

    for name, file_path in required_files.items():
        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing model file: {file_path}"
            )

    artifacts["model"] = joblib.load(required_files["model"])
    artifacts["encoder"] = joblib.load(required_files["encoder"])
    artifacts["tfidf_vectorizer"] = joblib.load(
        required_files["tfidf_vectorizer"]
    )

    return artifacts


try:
    artifacts = load_all_artifacts()
    model_loaded = True

except Exception as e:
    artifacts = None
    model_loaded = False
    load_error = str(e)


# --------------------------------------------------
# 4. TEXT PREPROCESSING
# --------------------------------------------------

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z\s']", " ", text)

    tokens = text.split()

    tokens = [
        word for word in tokens
        if word not in stop_words and len(word) > 1
    ]

    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

    return " ".join(tokens)


# --------------------------------------------------
# 5. PREDICTION FUNCTION
# --------------------------------------------------

def predict_sentiment(review_title, review_body):

    combined_text = str(review_title) + " " + str(review_body)

    cleaned_review = clean_text(combined_text)

    vectorizer = artifacts["tfidf_vectorizer"]
    model = artifacts["model"]
    encoder = artifacts["encoder"]

    transformed_text = vectorizer.transform([cleaned_review])

    prediction = model.predict(transformed_text)

    predicted_label = encoder.inverse_transform(prediction)[0]

    return predicted_label


# --------------------------------------------------
# 6. APPLICATION HEADER
# --------------------------------------------------

st.title("📱 Samsung Mobile Review Sentiment Analysis")

st.write(
    "An NLP and Machine Learning application that "
    "analyses customer reviews and predicts their sentiment."
)

st.divider()


# --------------------------------------------------
# 7. MODEL STATUS
# --------------------------------------------------

if model_loaded:

    st.success("All three trained model files loaded successfully!")

else:

    st.error("Unable to load the trained model files.")

    st.code(load_error)

    st.info(
        "Check that linear_svm_model.pkl, label_encoder.pkl "
        "and tfidf_vectorizer.pkl are inside the models folder."
    )

    st.stop()


# --------------------------------------------------
# 8. INDIVIDUAL REVIEW PREDICTION
# --------------------------------------------------

st.header("🔍 Analyse an Individual Review")

review_title = st.text_input(
    "Review Title",
    placeholder="Example: Excellent mobile phone"
)

review_body = st.text_area(
    "Customer Review",
    placeholder="Enter your Samsung mobile customer review here...",
    height=150
)

if st.button("Predict Sentiment", type="primary"):

    if not review_body.strip():

        st.warning("Please enter a customer review.")

    else:

        try:

            sentiment = predict_sentiment(
                review_title,
                review_body
            )

            sentiment_text = str(sentiment).strip().lower()

            if sentiment_text == "positive":

                st.success("😊 Predicted Sentiment: Positive")

            elif sentiment_text == "negative":

                st.error("😞 Predicted Sentiment: Negative")

            elif sentiment_text == "neutral":

                st.warning("😐 Predicted Sentiment: Neutral")

            else:

                st.info(f"Predicted Sentiment: {sentiment}")

        except Exception as e:

            st.error(f"Prediction error: {e}")


# --------------------------------------------------
# 9. CSV FILE UPLOAD AND BATCH PREDICTION
# --------------------------------------------------

st.divider()

st.header("📂 Analyse Multiple Reviews")

st.write(
    "Upload a CSV file containing customer reviews. "
    "The file should contain a body column and may contain a title column."
)

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        if "body" not in df.columns:

            st.error("CSV file must contain a 'body' column.")

        else:

            if "title" not in df.columns:
                df["title"] = ""

            st.subheader("Uploaded Data")

            st.dataframe(df.head(), use_container_width=True)

            if st.button("Analyse All Reviews", type="primary"):

                results = []

                progress = st.progress(0)

                total = len(df)

                for index, row in df.iterrows():

                    prediction = predict_sentiment(
                        row["title"],
                        row["body"]
                    )

                    results.append(prediction)

                    progress.progress((index + 1) / total)

                df["Predicted_Sentiment"] = results

                st.success("Sentiment analysis completed!")

                st.subheader("Prediction Results")

                st.dataframe(
                    df,
                    use_container_width=True
                )

                st.subheader("Sentiment Distribution")

                sentiment_counts = (
                    df["Predicted_Sentiment"]
                    .value_counts()
                )

                st.bar_chart(sentiment_counts)

                csv_data = df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="Download Prediction Results",
                    data=csv_data,
                    file_name="sentiment_predictions.csv",
                    mime="text/csv"
                )

    except Exception as e:

        st.error(f"Unable to process CSV file: {e}")


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Developed using Python, NLP, TF-IDF, Linear SVM and Streamlit."
)
