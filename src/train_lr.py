import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import joblib

print("Loading cleaned dataset...")
df = pd.read_csv("data/train_clean.csv")

X = df["text_clean"]
y = df["label"]

print("Splitting data...")
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Vectorizing with TF-IDF...")
tfidf = TfidfVectorizer(max_features=30000, ngram_range=(1,2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)

print("Training Logistic Regression...")
model = LogisticRegression(max_iter=2000)
model.fit(X_train_tfidf, y_train)

print("Evaluating...")
preds = model.predict(X_val_tfidf)
print("Accuracy:", accuracy_score(y_val, preds))
print("F1 score:", f1_score(y_val, preds))

print("Saving model & TF-IDF...")
joblib.dump(model, "models/lr_tfidf.joblib")
joblib.dump(tfidf, "models/tfidf_vectorizer.joblib")

print("Training complete ✔")
