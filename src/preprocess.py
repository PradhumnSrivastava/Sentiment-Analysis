import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

STOPWORDS = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize_lemmatize(text):
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOPWORDS]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)

def preprocess_series(series):
    return series.fillna("").astype(str).map(clean_text).map(tokenize_lemmatize)

if __name__ == "__main__":
    print("Loading data...")
    df = pd.read_csv("data/train.csv")
    print("Cleaning text...")
    df["text_clean"] = preprocess_series(df["text"])
    df.to_csv("data/train_clean.csv", index=False)
    print("Saved data/train_clean.csv")
