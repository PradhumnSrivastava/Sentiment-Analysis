import streamlit as st
import joblib
import base64

st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="PKS",
    layout="centered",
)


st.markdown("""
<style>

html, body, [class*="css"] {
    font-family: 'Segoe UI', sans-serif;
    background-color: #f5f7fa;
}

.main-title {
    font-size: 40px;
    font-weight: 700;
    color: #2b5876;
    text-align: center;
    padding-top: 10px;
}

.subtext {
    font-size: 16px;
    text-align: center;
    color: #555;
    margin-bottom: 20px;
}

.card {
    background: white;
    padding: 20px 30px;
    border-radius: 14px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.08);
    margin-top: 10px;
}

.predict-btn {
    background-color: #2b5876;
    color: white;
    padding: 12px 25px;
    border-radius: 8px;
    width: 100%;
    font-size: 18px;
}

.result-positive {
    background-color: #e8f8ef;
    color: #2e7d32;
    font-size: 22px;
    padding: 15px;
    border-radius: 10px;
    text-align: center;
    font-weight: 600;
}

.result-negative {
    background-color: #fdecea;
    color: #c62828;
    font-size: 22px;
    padding: 15px;
    border-radius: 10px;
    text-align: center;
    font-weight: 600;
}

.footer {
    text-align: center;
    padding-top: 25px;
    color: #777;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)
#loding model
model = joblib.load("models/lr_tfidf.joblib")
tfidf = joblib.load("models/tfidf_vectorizer.joblib")
#Ui
st.markdown('<div class="main-title"> Sentiment Analysis </div>', unsafe_allow_html=True)
st.markdown('<div class="subtext">Analyze the emotional tone of any text instantly.</div>', unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)

text = st.text_area("Enter your text below:", height=150)

submit = st.button("Analyze Sentiment", key="predict", use_container_width=True)

if submit:
    if len(text.strip()) == 0:
        st.warning("Please enter some text for analysis.")
    else:
        X = tfidf.transform([text])
        pred = model.predict(X)[0]

        if pred == 1:
            st.markdown('<div class="result-positive"> Positive Sentiment</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-negative">Negative Sentiment</div>', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="footer">Built By Pradhumn Srivastava</div>', unsafe_allow_html=True)
