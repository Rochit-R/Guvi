# # # src/train_model.py
# # import pandas as pd
# # import joblib
# # from sklearn.model_selection import train_test_split, GridSearchCV
# # from sklearn.feature_extraction.text import TfidfVectorizer
# # from sklearn.linear_model import LogisticRegression
# # from sklearn.pipeline import Pipeline
# # from sklearn.metrics import accuracy_score, classification_report
# # from preprocess import preprocess_text

# # # Load dataset
# # df = pd.read_csv("data/chatgpt_reviews.csv")

# # # Assume columns are "review" and "sentiment"
# # df = df.dropna(subset=["review", "sentiment"])
# # df["clean_text"] = df["review"].apply(preprocess_text)

# # X = df["clean_text"]
# # y = df["sentiment"]

# # # Split dataset
# # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# # # Build pipeline
# # pipeline = Pipeline([
# #     ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1,2))),
# #     ("clf", LogisticRegression(max_iter=2000, random_state=42))
# # ])

# # # Parameter tuning
# # param_grid = {
# #     "clf__C": [0.1, 1, 5],
# # }
# # grid = GridSearchCV(pipeline, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
# # grid.fit(X_train, y_train)

# # print("✅ Best Parameters:", grid.best_params_)

# # best_model = grid.best_estimator_
# # y_pred = best_model.predict(X_test)

# # print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
# # print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

# # # Save model & vectorizer
# # joblib.dump(best_model, "models/sentiment_model.joblib")
# # joblib.dump(best_model.named_steps["tfidf"], "models/vectorizer.joblib")

# # print("\n💾 Model and vectorizer saved in 'models/' folder.")
# import pandas as pd
# import numpy as np
# import joblib
# import re
# from sklearn.model_selection import train_test_split, GridSearchCV
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.linear_model import LogisticRegression
# from sklearn.pipeline import Pipeline
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# from sklearn.utils.class_weight import compute_class_weight
# import seaborn as sns
# import matplotlib.pyplot as plt

# # -----------------------------------------------
# # 🧹 STEP 1: Text Preprocessing
# # -----------------------------------------------
# def clean_text(text):
#     """Cleans and normalizes input text"""
#     text = str(text).lower()  # lowercase
#     text = re.sub(r"http\S+", "", text)  # remove URLs
#     text = re.sub(r"[^a-z\s]", "", text)  # keep only letters
#     text = re.sub(r"(.)\1{2,}", r"\1", text)  # reduce long repetitions: coool -> cool
#     text = re.sub(r"\s+", " ", text).strip()  # remove extra spaces
#     return text


# # -----------------------------------------------
# # 📥 STEP 2: Load Dataset
# # -----------------------------------------------
# df = pd.read_csv("data/chatgpt_reviews.csv")

# if "review" not in df.columns or "sentiment" not in df.columns:
#     raise ValueError("CSV must contain 'review' and 'sentiment' columns")

# df = df.dropna(subset=["review", "sentiment"])
# df["clean_text"] = df["review"].apply(clean_text)

# X = df["clean_text"]
# y = df["sentiment"]

# # -----------------------------------------------
# # 📊 STEP 3: Handle Imbalanced Data
# # -----------------------------------------------
# classes = np.unique(y)
# class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
# class_weights_dict = {cls: weight for cls, weight in zip(classes, class_weights)}

# # -----------------------------------------------
# # 🧠 STEP 4: Split Data
# # -----------------------------------------------
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.25, random_state=42, stratify=y
# )

# # -----------------------------------------------
# # ⚙️ STEP 5: Build & Tune Model Pipeline
# # -----------------------------------------------
# pipeline = Pipeline([
#     ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2))),
#     ("clf", LogisticRegression(max_iter=3000, random_state=42, class_weight=class_weights_dict))
# ])

# param_grid = {
#     "clf__C": [0.1, 1, 3, 5],
#     "tfidf__ngram_range": [(1,1), (1,2)]
# }

# grid = GridSearchCV(pipeline, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
# grid.fit(X_train, y_train)

# best_model = grid.best_estimator_

# # -----------------------------------------------
# # 📈 STEP 6: Evaluate Model
# # -----------------------------------------------
# y_pred = best_model.predict(X_test)
# acc = accuracy_score(y_test, y_pred)

# print(f"\n✅ Best Parameters: {grid.best_params_}")
# print(f"✅ Accuracy: {acc:.2f}\n")
# print("📊 Classification Report:\n", classification_report(y_test, y_pred))

# # -----------------------------------------------
# # 🔍 STEP 7: Confusion Matrix
# # -----------------------------------------------
# cm = confusion_matrix(y_test, y_pred, labels=classes)
# cm_df = pd.DataFrame(cm, index=classes, columns=classes)
# sns.heatmap(cm_df, annot=True, cmap="Blues", fmt="d")
# plt.title("Confusion Matrix")
# plt.ylabel("True Label")
# plt.xlabel("Predicted Label")
# plt.show()

# # -----------------------------------------------
# # 💾 STEP 8: Save Model & Vectorizer
# # -----------------------------------------------
# joblib.dump(best_model, "models/sentiment_model.joblib")
# joblib.dump(best_model.named_steps["tfidf"], "models/vectorizer.joblib")

# print("\n💾 Model and vectorizer successfully saved in 'models/' folder.")
# print("🚀 Training completed! Your model is now smarter and more accurate.")
import streamlit as st
import joblib
import time
import re

# 🧠 Clean text function (same as training)
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"(.)\1{2,}", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# 🎨 Streamlit page config
st.set_page_config(page_title="Super30 Sentiment Analyzer", layout="wide")

# Title and description
st.markdown(
    """
    <div style='text-align:center; padding:20px; background:linear-gradient(90deg,#6a11cb,#2575fc); border-radius:15px;'>
        <h1 style='color:white;'>🤖 Super30 — AI Sentiment Analyzer</h1>
        <p style='color:white; font-size:18px;'>Analyze ChatGPT Reviews using NLP & Machine Learning 🚀</p>
    </div>
    """,
    unsafe_allow_html=True
)

# Load trained model (Pipeline includes TF-IDF)
model = joblib.load("models/sentiment_model.joblib")

# User input
review = st.text_area("🗣 Enter a ChatGPT Review", height=150, placeholder="Type your honest feedback about ChatGPT here...")

# Analyze button
if st.button("🔍 Analyze Sentiment"):
    if review.strip():
        with st.spinner("Analyzing sentiment... Please wait ⏳"):
            time.sleep(1)
            cleaned = clean_text(review)
            pred = model.predict([cleaned])[0]
            prob = model.predict_proba([cleaned]).max()

        # Display animated result
        st.markdown("<hr>", unsafe_allow_html=True)
        if pred.lower() == "positive":
            st.markdown(
                f"""
                <div style='text-align:center; background:linear-gradient(135deg,#00b09b,#96c93d); padding:30px; border-radius:15px; color:white;'>
                    <h2>😊 Positive Sentiment Detected!</h2>
                    <p style='font-size:18px;'>Confidence Score: {prob:.2f}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
        elif pred.lower() == "negative":
            st.markdown(
                f"""
                <div style='text-align:center; background:linear-gradient(135deg,#ff4b1f,#ff9068); padding:30px; border-radius:15px; color:white;'>
                    <h2>😞 Negative Sentiment Detected!</h2>
                    <p style='font-size:18px;'>Confidence Score: {prob:.2f}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"""
                <div style='text-align:center; background:linear-gradient(135deg,#667db6,#0082c8,#0082c8,#667db6); padding:30px; border-radius:15px; color:white;'>
                    <h2>😐 Neutral Sentiment Detected!</h2>
                    <p style='font-size:18px;'>Confidence Score: {prob:.2f}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("<hr>", unsafe_allow_html=True)
    else:
        st.warning("⚠️ Please enter a review to analyze.")

# Footer
st.caption("Built with ❤️ using Scikit-learn & Streamlit | Designed by Rochit")
