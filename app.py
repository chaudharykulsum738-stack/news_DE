import streamlit as st
import pandas as pd
import numpy as np
import re
import string
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="wide"
)

st.title("📰 Fake News Detection using Machine Learning")
st.markdown("### Passive Aggressive Classifier + TF-IDF")

# --------------------------------------------------
# TEXT PREPROCESSING
# --------------------------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.header("📂 Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV Dataset",
    type=["csv"]
)

st.sidebar.info(
    "Dataset should contain:\n\n"
    "- text : News article/headline\n"
    "- label : FAKE or REAL"
)

# --------------------------------------------------
# SAMPLE DATASET  (FIX 1: larger, so the split is meaningful)
# --------------------------------------------------
if uploaded_file is None:

    st.warning("Using built-in sample dataset.")

    data = {
        "text":[
            "Government launches new education policy for schools across the country.",
            "Scientists discover water on Mars after latest space mission.",
            "India wins cricket world cup after thrilling final match.",
            "Researchers develop a new vaccine for flu virus.",
            "ISRO successfully launches communication satellite into orbit.",
            "Stock market reaches record high after strong economic data.",
            "New highway project announced to connect major cities.",
            "Doctors recommend regular exercise for a healthy heart.",
            "University researchers publish study on renewable energy.",
            "National team qualifies for world championship final round.",
            "Actor is actually an alien living on Earth says viral post.",
            "Miracle fruit cures cancer in one day claims website.",
            "Free money available for everyone click here now.",
            "Earth will disappear tomorrow according to viral post.",
            "NASA confirms dinosaurs are alive on the moon.",
            "Secret ingredient in water turns people into zombies overnight.",
            "Famous celebrity died five times this year rumours claim.",
            "You won a lottery you never entered claim your prize.",
            "Scientists hide the truth that the earth is flat.",
            "Eating chocolate every day makes you live forever."
        ],
        "label":[
            "REAL","REAL","REAL","REAL","REAL",
            "REAL","REAL","REAL","REAL","REAL",
            "FAKE","FAKE","FAKE","FAKE","FAKE",
            "FAKE","FAKE","FAKE","FAKE","FAKE"
        ]
    }

    df = pd.DataFrame(data)

else:
    df = pd.read_csv(uploaded_file)

# --------------------------------------------------
# VALIDATION  (FIX 2: drop NaN / empty rows, normalize labels)
# --------------------------------------------------
if "text" not in df.columns or "label" not in df.columns:
    st.error("Dataset must contain 'text' and 'label' columns.")
    st.stop()

# FIX 2a: remove rows with missing or empty text
df = df.dropna(subset=["text", "label"])
df = df[df["text"].astype(str).str.strip() != ""]
df = df.reset_index(drop=True)

# FIX 2b: normalize labels so lowercase / "True"/"False" etc. still work
label_map = {
    "real": "REAL", "true": "REAL", "1": "REAL", "genuine": "REAL",
    "fake": "FAKE", "false": "FAKE", "0": "FAKE"
}
df["label"] = df["label"].astype(str).str.strip().str.lower().map(label_map)

if df["label"].isna().any():
    bad = df[df["label"].isna()]["label"]
    st.error("Labels must be FAKE or REAL. Found unrecognised values.")
    st.stop()

# Clean text
df["text"] = df["text"].apply(clean_text)

# --------------------------------------------------
# DATA PREVIEW
# --------------------------------------------------
st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# --------------------------------------------------
# DATASET INFORMATION
# --------------------------------------------------
st.subheader("📈 Dataset Overview")

col1,col2,col3,col4 = st.columns(4)

col1.metric("Total Articles",len(df))
col2.metric("Real News",(df.label=="REAL").sum())
col3.metric("Fake News",(df.label=="FAKE").sum())
col4.metric("Features","TF-IDF")

# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------
st.subheader("📉 News Distribution")

count = df["label"].value_counts()

fig,ax = plt.subplots(figsize=(5,4))
colors = ["green" if lbl == "REAL" else "red" for lbl in count.index]
ax.bar(count.index,count.values,color=colors)
ax.set_xlabel("News Type")
ax.set_ylabel("Number of Articles")
ax.set_title("Fake vs Real News")
st.pyplot(fig)

# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------
X = df["text"]
Y = df["label"]

# FIX 3: stratify so both classes appear in train and test
x_train,x_test,y_train,y_test = train_test_split(
    X,Y,test_size=0.25,random_state=7,stratify=Y
)

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7
)

tfidf_train = vectorizer.fit_transform(x_train)
tfidf_test = vectorizer.transform(x_test)

# --------------------------------------------------
# PASSIVE AGGRESSIVE MODEL
# --------------------------------------------------
model = PassiveAggressiveClassifier(max_iter=1000)
model.fit(tfidf_train,y_train)

prediction = model.predict(tfidf_test)

accuracy = accuracy_score(y_test,prediction)

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------
st.subheader("🤖 Model Performance")

st.success(f"Accuracy : {accuracy*100:.2f}%")

with st.expander("📄 Classification Report"):
    # FIX 4: zero_division=0 removes the UndefinedMetricWarning
    st.text(classification_report(y_test,prediction,zero_division=0))

# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------
st.subheader("📌 Confusion Matrix")

cm = confusion_matrix(y_test,prediction,labels=["FAKE","REAL"])

fig2,ax2 = plt.subplots(figsize=(4,4))

ax2.imshow(cm,cmap="Blues")

ax2.set_xticks([0,1])
ax2.set_yticks([0,1])

ax2.set_xticklabels(["FAKE","REAL"])
ax2.set_yticklabels(["FAKE","REAL"])

for i in range(2):
    for j in range(2):
        ax2.text(j,i,str(cm[i][j]),ha="center",va="center",fontsize=12)

ax2.set_xlabel("Predicted")
ax2.set_ylabel("Actual")

st.pyplot(fig2)

# --------------------------------------------------
# PREDICT NEWS
# --------------------------------------------------
st.divider()
st.header("🔍 Detect Fake News")

news = st.text_area(
    "Paste News Headline or Article",
    height=180,
    placeholder="Enter any news article..."
)

if st.button("Predict News"):

    if news.strip()=="":

        st.warning("Please enter some news text.")

    else:

        cleaned = clean_text(news)

        vector = vectorizer.transform([cleaned])

        result = model.predict(vector)[0]

        score = model.decision_function(vector)[0]
        confidence = min(abs(score)*20,100)

        st.subheader("Prediction Result")

        if result=="REAL":
            st.success("✅ REAL NEWS")
        else:
            st.error("🚨 FAKE NEWS")

        st.info(f"Confidence Score : {confidence:.2f}%")

        st.progress(int(confidence))

# --------------------------------------------------
# TOP IMPORTANT WORDS
# --------------------------------------------------
st.divider()
st.header("📚 Top TF-IDF Keywords")

feature_names = vectorizer.get_feature_names_out()

weights = np.asarray(tfidf_train.mean(axis=0)).ravel()

top = np.argsort(weights)[::-1][:15]

keywords = pd.DataFrame({
    "Keyword":feature_names[top],
    "Importance Score":weights[top]
})

st.dataframe(keywords)

fig3,ax3 = plt.subplots(figsize=(7,4))
ax3.barh(keywords["Keyword"],keywords["Importance Score"])
ax3.invert_yaxis()
ax3.set_title("Top Important Words in Dataset")
st.pyplot(fig3)

# --------------------------------------------------
# PROJECT INFORMATION
# --------------------------------------------------
st.divider()
st.header("📚 About This Project")

st.write("""
### Project Title
**Fake News Detection using Machine Learning**

### Objective
To classify a news article as **REAL** or **FAKE** using Natural Language Processing (NLP) and Machine Learning.

### Machine Learning Workflow
1. Text Cleaning and Preprocessing.
2. TF-IDF Vectorization.
3. Train/Test Split.
4. Passive Aggressive Classifier Training.
5. Accuracy Evaluation.
6. Fake/Real Prediction.

### Technologies Used
- Python
- Streamlit
- Pandas
- Scikit-learn
- Matplotlib

### Algorithm Used
**Passive Aggressive Classifier**

This algorithm is commonly used for text classification problems and is the same classifier demonstrated in the GeeksforGeeks Fake News Detection project.
""")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.success("🎉 Fake News Detection System is Ready!")
