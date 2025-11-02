# src/evaluate_model.py
import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
import matplotlib.pyplot as plt
from preprocess import preprocess_text

df = pd.read_csv("data/chatgpt_reviews.csv")
df["clean_text"] = df["review"].apply(preprocess_text)

X = df["clean_text"]
y_true = df["sentiment"]

model = joblib.load("models/sentiment_model.joblib")

y_pred = model.predict(X)
acc = accuracy_score(y_true, y_pred)
print(f"✅ Model Accuracy on full data: {acc:.3f}")

cm = confusion_matrix(y_true, y_pred, labels=model.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix for ChatGPT Reviews Sentiment Model")
plt.show()
