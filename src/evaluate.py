import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix

print("Loading test data...")
df_test = pd.read_csv("data/test.csv")

print("Loading model...")
model = joblib.load("models/lr_tfidf.joblib")
tfidf = joblib.load("models/tfidf_vectorizer.joblib")

print("Vectorizing test data...")
X_test = tfidf.transform(df_test["text"])
y_test = df_test["label"]

print("Predicting...")
preds = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, preds))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, preds))
