import streamlit as st
import joblib
import time
from src.preprocess import preprocess_text

# Page config
st.set_page_config(page_title="Super30 AI Sentiment Analyzer", page_icon="🤖", layout="wide")

# ==========================
# 🎨 CSS Styling + Animations
# ==========================
st.markdown("""
    <style>
        /* Background gradient animation */
        @keyframes gradientShift {
            0% {background-position: 0% 50%;}
            50% {background-position: 100% 50%;}
            100% {background-position: 0% 50%;}
        }

        [data-testid="stAppViewContainer"] {
            background: linear-gradient(-45deg, #e3f2fd, #fce4ec, #e8f5e9, #fff3e0);
            background-size: 400% 400%;
            animation: gradientShift 10s ease infinite;
        }

        /* Title */
        .title {
            text-align: center;
            color: #1E88E5;
            font-size: 40px;
            font-weight: 900;
            margin-bottom: 5px;
            animation: fadeIn 1.5s ease;
        }

        /* Subtitle */
        .subtitle {
            text-align: center;
            color: #424949;
            font-size: 18px;
            margin-bottom: 40px;
            animation: fadeIn 2s ease;
        }

        /* Text Area */
        textarea {
            border-radius: 15px !important;
            border: 2px solid #42A5F5 !important;
            font-size: 16px !important;
            background-color: #f9fbfd !important;
            transition: all 0.3s ease;
        }
        textarea:focus {
            border-color: #1E88E5 !important;
            box-shadow: 0 0 10px rgba(30,136,229,0.3) !important;
            transform: scale(1.01);
        }

        /* Analyze Button */
        div.stButton > button:first-child {
            background: linear-gradient(90deg, #42A5F5, #7E57C2);
            color: white;
            border-radius: 12px;
            height: 3em;
            width: 100%;
            font-size: 18px;
            font-weight: bold;
            border: none;
            transition: all 0.3s ease;
            box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        }
        div.stButton > button:first-child:hover {
            transform: scale(1.05);
            background: linear-gradient(90deg, #7E57C2, #42A5F5);
        }

        /* Result Card Animation */
        @keyframes fadeIn {
            from {opacity: 0; transform: translateY(10px);}
            to {opacity: 1; transform: translateY(0);}
        }

        .result-box {
            padding: 25px;
            border-radius: 16px;
            text-align: center;
            font-size: 22px;
            font-weight: 700;
            margin-top: 20px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            animation: fadeIn 1s ease;
        }

        .positive {
            background: linear-gradient(to right, #A5D6A7, #66BB6A);
            color: white;
        }
        .negative {
            background: linear-gradient(to right, #EF9A9A, #E53935);
            color: white;
        }
        .neutral {
            background: linear-gradient(to right, #FFF59D, #FBC02D);
            color: #424242;
        }

        /* Confidence progress */
        .confidence {
            text-align: center;
            font-size: 18px;
            color: #2E4053;
            margin-top: 10px;
        }

        /* Footer */
        .footer {
            text-align: center;
            margin-top: 50px;
            font-size: 15px;
            color: #616A6B;
            animation: fadeIn 3s ease;
        }
    </style>
""", unsafe_allow_html=True)

# ==========================
# 🧠 App Header
# ==========================
st.markdown('<h1 class="title">🤖 Super30 — AI Sentiment Analyzer</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Analyze ChatGPT Reviews using NLP & Machine Learning 🚀</p>', unsafe_allow_html=True)

# Load model
model = joblib.load("models/sentiment_model.joblib")

# ==========================
# 🗣 Input Section
# ==========================
review = st.text_area("🗣 Enter a ChatGPT Review", height=150, placeholder="Type your feedback here...")

if st.button("🔍 Analyze Sentiment"):
    if review.strip():
        with st.spinner("Analyzing sentiment... 💭"):
            time.sleep(1.5)  # smooth animation feel
            cleaned = preprocess_text(review)
            pred = model.predict([cleaned])[0]
            prob = model.predict_proba([cleaned]).max()

        # ==========================
        # 🎯 Animated Result Section
        # ==========================
        if pred == "positive":
            st.markdown('<div class="result-box positive">😊 Positive Sentiment Detected!</div>', unsafe_allow_html=True)
        elif pred == "negative":
            st.markdown('<div class="result-box negative">😞 Negative Sentiment Detected!</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-box neutral">😐 Neutral Sentiment Detected!</div>', unsafe_allow_html=True)

        st.markdown(f"<p class='confidence'>Confidence Score: <b>{prob:.2f}</b></p>", unsafe_allow_html=True)
        st.progress(float(prob))
    else:
        st.warning("⚠️ Please enter a review before analyzing!")

# ==========================
# 🌈 Footer
# ==========================
st.markdown('<p class="footer">Built with ❤️ using Scikit-learn & Streamlit | Designed by Rochit</p>', unsafe_allow_html=True)
