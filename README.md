# news_DE
# 📰 Fake News Detection using Machine Learning

## Project Description

Fake News Detection is a Machine Learning web application developed using **Python** and **Streamlit**. The application predicts whether a news article or headline is **REAL** or **FAKE** by analyzing its text using Natural Language Processing (NLP) and a Logistic Regression machine learning model.

The project uses **TF-IDF (Term Frequency–Inverse Document Frequency)** for text feature extraction and **Logistic Regression** for classification. Users can upload their own dataset or use the built-in sample dataset to test the model.

---

## Features

- Upload a CSV dataset containing fake and real news.
- Built-in sample dataset for testing.
- Automatic text preprocessing and cleaning.
- TF-IDF feature extraction.
- Logistic Regression classification model.
- Dataset preview and statistics.
- Fake vs Real news visualization.
- Model accuracy and classification report.
- Confusion matrix visualization.
- Predict whether any news headline or article is Fake or Real.
- Displays confidence score for predictions.

---

## Technologies Used

- Python
- Streamlit
- Pandas
- Scikit-learn
- Matplotlib

---

## Machine Learning Algorithm

- **Feature Extraction:** TF-IDF Vectorizer
- **Classification Algorithm:** Logistic Regression

---

## Dataset Format

The dataset must contain two columns:

| Column | Description |
|--------|-------------|
| text | News headline or article text |
| label | FAKE or REAL |

Example:

| text | label |
|------|-------|
| Government launches a new policy. | REAL |
| Aliens have taken control of Earth. | FAKE |

---

## Installation

1. Clone or download the project.
2. Install the required libraries:

```bash
pip install -r requirements.txt
