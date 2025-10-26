import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download resources (only first time)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Load model and vectorizer
model = joblib.load('spam_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Preprocessing function
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

# Streamlit UI
st.set_page_config(page_title="📩 Spam Detection App", layout="centered")

st.title("📧 SMS Spam Detection using Machine Learning")
st.markdown("""
This app predicts whether a given SMS message is **Spam** or **Ham (Not Spam)** using a trained **Naive Bayes classifier** and **TF-IDF vectorization**.
""")

# Input box
user_input = st.text_area("✉️ Enter your message below:", height=150)

if st.button("🔍 Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a message to analyze.")
    else:
        clean_msg = clean_text(user_input)
        msg_vec = vectorizer.transform([clean_msg])
        prediction = model.predict(msg_vec)[0]
        confidence = model.predict_proba(msg_vec).max() * 100

        if prediction == 'spam':
            st.error(f"🚨 This message is **SPAM**! (Confidence: {confidence:.2f}%)")
        else:
            st.success(f"✅ This message is **HAM (Not Spam)**. (Confidence: {confidence:.2f}%)")

# Footer
st.markdown("---")
st.caption("Developed by Dhinoop | Powered by Streamlit & Scikit-learn")
