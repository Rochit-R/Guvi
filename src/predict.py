# src/predict.py
import joblib
from preprocess import preprocess_text

model = joblib.load("models/sentiment_model.joblib")

def predict_sentiment(text: str):
    cleaned = preprocess_text(text)
    prediction = model.predict([cleaned])[0]
    proba = model.predict_proba([cleaned]).max()
    return prediction, proba

if __name__ == "__main__":
    review = input("Enter ChatGPT review text: ")
    sentiment, confidence = predict_sentiment(review)
    print(f"\nPredicted Sentiment: {sentiment} (Confidence: {confidence:.2f})")
