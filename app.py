import streamlit as st
import pandas as pd
import numpy as np
import re
import nltk
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from nltk.corpus import stopwords

nltk.download('stopwords')

# -------------------------
# CLEAN TEXT
# -------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    words = [w for w in words if w not in stopwords.words("english")]
    return " ".join(words)

# -------------------------
# LOAD DATA
# -------------------------
@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/dD2405/Twitter_Sentiment_Analysis/master/train.csv"
    df = pd.read_csv(url)
    df = df[['label', 'tweet']]
    df['sentiment'] = df['label'].map({0: 'Negative', 1: 'Positive'})
    df['cleaned'] = df['tweet'].apply(clean_text)
    return df

data = load_data()

# -------------------------
# TRAIN SVM
# -------------------------
@st.cache_resource
def train_model(df):
    X = df['cleaned']
    y = df['sentiment']

    vectorizer = TfidfVectorizer(max_features=5000)
    X_vec = vectorizer.fit_transform(X)

    model = LinearSVC()
    model.fit(X_vec, y)

    return model, vectorizer

model, vectorizer = train_model(data)

# -------------------------
# STREAMLIT UI
# -------------------------
st.set_page_config(page_title="Sentiment Analysis", layout="centered")
st.title("Sentiment Analysis of Social Media Presence")

user_input = st.text_area("Enter a social media post:")

if st.button("Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        cleaned = clean_text(user_input)
        st.write("**Cleaned Text:**", cleaned)

        # -------------------------
        # GUARANTEED LOGIC
        # -------------------------
        positive_emojis = ["😍", "❤️", "😊", "😃", "😁"]

        if any(emoji in user_input for emoji in positive_emojis):
            sentiment = "Positive"
        elif len(cleaned.split()) < 4:
            sentiment = "Neutral"
        else:
            vec = vectorizer.transform([cleaned])
            sentiment = model.predict(vec)[0]

        # Display result
        if sentiment == "Positive":
            st.success(f"Sentiment: {sentiment}")
        elif sentiment == "Negative":
            st.error(f"Sentiment: {sentiment}")
        else:
            st.info(f"Sentiment: {sentiment}")

# -------------------------
# VISUALIZATION
# -------------------------
st.subheader("Dataset Sentiment Distribution")
counts = data['sentiment'].value_counts()

fig, ax = plt.subplots()
ax.bar(counts.index, counts.values)
ax.set_ylabel("Count")
ax.set_title("Sentiment Distribution")

st.pyplot(fig)
