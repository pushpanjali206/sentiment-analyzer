import streamlit as st
import pandas as pd
import requests
from streamlit_lottie import st_lottie
from model import predict_sentiment

# 🔹 Load Lottie animation from URL
def load_lottie_url(url):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

# 🔥 Animations
fire_anim = load_lottie_url("https://assets9.lottiefiles.com/packages/lf20_jmBauI.json")
scary_anim = load_lottie_url("https://assets2.lottiefiles.com/packages/lf20_kkflmtur.json")
happy_anim = load_lottie_url("https://assets9.lottiefiles.com/packages/lf20_touohxv0.json")

# 🎨 Custom UI (Dark Mode + Pink Button)
st.markdown("""
    <style>
    .stApp {
        background-color: #0e1117;
        color: white;
    }

    div.stButton > button {
        background-color: #ff4b8b;
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
        font-size: 18px;
    }

    div.stButton > button:hover {
        background-color: #ff1f6b;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# 💗 Title
st.markdown("<h1 style='text-align: center; color: #ff4b8b;'>Sentiment & Emotion Analyzer 💗</h1>", unsafe_allow_html=True)

# 🧠 Text Input
st.subheader("Analyze Single Text")
user_input = st.text_area("Enter your text:")

# 🔥 Analyze Button
if st.button("Analyze"):
    if user_input.strip() != "":
        result = predict_sentiment(user_input)

        if result == "happy":
            st.success("😊 Happy")
            st_lottie(happy_anim, height=200)
            st.balloovenvns()

        elif result == "sad":
            st.error("😢 Sad")
            st.snow()

        elif result == "angry":
            st.error("😡 Angry")
            st_lottie(fire_anim, height=250)

        elif result == "fear":
            st.warning("😨 Fear")
            st_lottie(scary_anim, height=250)

    else:
        st.warning("Please enter some text!")

# 📁 CSV Upload Feature
st.header("📁 Upload CSV for Bulk Analysis")

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    if 'text' in df.columns:
        st.write("Preview of Data:")
        st.write(df.head())

        if st.button("Analyze CSV"):
            df['sentiment'] = df['text'].apply(predict_sentiment)

            st.write("Result:")
            st.write(df)

            # 📊 Chart
            st.subheader("Sentiment Distribution")
            st.bar_chart(df['sentiment'].value_counts())

            # 📥 Download
            csv = df.to_csv(index=False)
            st.download_button("Download Result", csv, "result.csv", "text/csv")

    else:
        st.error("CSV must contain a 'text' column")