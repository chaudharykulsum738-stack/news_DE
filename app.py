import streamlit as st
import pandas as pd
import re
import string
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="wide"
)

st.title("📰 Fake News Detection using Machine Learning")
st.markdown("### Streamlit + TF-IDF + Logistic Regression")

# ---------------- TEXT CLEANING FUNCTION ----------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ---------------- SIDEBAR ----------------
st.sidebar.header("📂 Upload News Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Choose a CSV file", type="csv"
)

st.sidebar.info("""
Dataset must contain two columns:

- text → News content
- label → FAKE or REAL
""")

# ---------------- SAMPLE DATA ----------------
if uploaded_file is None:

    st.warning("Using sample dataset because no CSV was uploaded.")

    sample_data = {
        "text": [
            "Government launches a new education policy for schools.",
            "Scientists discover water on Mars after latest mission.",
            "Actor is actually an alien from another galaxy.",
            "Free money available! Click this link immediately.",
            "India wins cricket series after exciting final match.",
            "Miracle fruit cures every disease instantly.",
            "New technology helps farmers increase crop production.",
            "Earth will disappear tomorrow according to viral message."
        ],
        "label": [
            "REAL", "REAL", "FAKE", "FAKE",
            "REAL", "FAKE", "REAL", "FAKE"
        ]
    }

    df = pd.DataFrame(sample_data)

else:
    df = pd.read_csv(uploaded_file)

# ---------------- CHECK COLUMNS ----------------
if "text" not in df.columns or "label" not in df.columns:
    st.error("CSV must contain 'text' and 'label' columns.")
    st.stop()

# ---------------- CLEAN DATA ----------------
df["text"] = df["text"].apply(clean_text)

# ---------------- DATASET PREVIEW ----------------
st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# ---------------- STATISTICS ----------------
st.subheader("📈 Dataset Statistics")

col1, col2, col3 = st.columns(3)

col1.metric("Total News Articles", len(df))
col2.metric("Fake News", (df["label"] == "FAKE").sum())
col3.metric("Real News", (df["label"] == "REAL").sum())

# ---------------- BAR CHART ----------------
st.subheader("📉 Fake vs Real News Distribution")

counts = df["label"].value_counts()

fig, ax = plt.subplots(figsize=(5,4))
ax.bar(counts.index, counts.values)
ax.set_xlabel("Label")
ax.set_ylabel("Count")
ax.set_title("News Distribution")
st.pyplot(fig)

# ---------------- TRAIN MODEL ----------------
X = df["text"]
y = df["label"]

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X_vector = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vector,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ---------------- MODEL PERFORMANCE ----------------
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

st.subheader("🤖 Model Performance")

st.success(f"Model Accuracy: {accuracy*100:.2f}%")

with st.expander("📋 Classification Report"):
    st.text(classification_report(y_test, predictions))

# ---------------- CONFUSION MATRIX ----------------
st.subheader("📌 Confusion Matrix")

cm = confusion_matrix(y_test, predictions, labels=model.classes_)

fig2, ax2 = plt.subplots(figsize=(4,4))
ax2.imshow(cm)

ax2.set_xticks(range(len(model.classes_)))
ax2.set_yticks(range(len(model.classes_)))

ax2.set_xticklabels(model.classes_)
ax2.set_yticklabels(model.classes_)

for i in range(len(model.classes_)):
    for j in range(len(model.classes_)):
        ax2.text(j, i, cm[i, j], ha="center", va="center")

ax2.set_xlabel("Predicted")
ax2.set_ylabel("Actual")

st.pyplot(fig2)

# ---------------- PREDICTION SECTION ----------------
st.divider()
st.header("🔍 Detect Fake News")

news_input = st.text_area(
    "Paste a News Headline or Article",
    height=200
)

if st.button("Predict News"):

    if news_input.strip() == "":
        st.warning("Please enter a news article.")
    else:

        cleaned_news = clean_text(news_input)

        news_vector = vectorizer.transform([cleaned_news])

        prediction = model.predict(news_vector)[0]
        probabilities = model.predict_proba(news_vector)[0]
        confidence = max(probabilities) * 100

        st.subheader("Prediction Result")

        if prediction == "FAKE":
            st.error("🚨 This News is FAKE")
        else:
            st.success("✅ This News is REAL")

        st.info(f"Confidence Score: {confidence:.2f}%")

        st.progress(int(confidence))

        st.write("### Prediction Probability")

        for label, prob in zip(model.classes_, probabilities):
            st.write(f"**{label} : {prob*100:.2f}%**")

# ---------------- PROJECT FEATURES ----------------
st.divider()
st.header("✨ Features Included")

st.markdown("""
- Upload your own CSV dataset.
- Automatic text preprocessing.
- TF-IDF feature extraction.
- Logistic Regression Machine Learning model.
- Dataset preview and statistics.
- Fake vs Real news visualization.
- Model accuracy.
- Classification report.
- Confusion matrix.
- Predict fake or real news.
- Confidence percentage.
""")

# ---------------- PROJECT INFO ----------------
st.divider()
st.header("📚 Project Information")

st.write("""
**Project Title:** Fake News Detection using Machine Learning

**Programming Language:** Python

**Frontend:** Streamlit

**Machine Learning Algorithm:** Logistic Regression

**Feature Extraction Technique:** TF-IDF (Term Frequency–Inverse Document Frequency)

**Libraries Used:** Streamlit, Pandas, Scikit-learn, Matplotlib.
""")

st.success("🎉 Fake News Detection Project Ready!")
