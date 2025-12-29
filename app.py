import streamlit as st
import pickle

# Load saved model and vectorizer
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.set_page_config(page_title="Email Spam Detector", page_icon="📧")

st.title("📧 Email Spam Detection App")
st.write("Enter an email message below to check whether it is Spam or Not Spam.")

email_text = st.text_area("✉️ Enter Email Text Here")

if st.button("Predict"):
    if email_text.strip() == "":
        st.warning("Please enter some email text.")
    else:
        email_vector = vectorizer.transform([email_text])
        probs = model.predict_proba(email_vector)[0]

        spam_prob = probs[1] * 100
        ham_prob = probs[0] * 100

        if spam_prob > 50:
            st.error(f"🚨 Spam Email\n\nSpam Probability: {spam_prob:.2f}%")
        else:
            st.success(f"✅ Not Spam Email\n\nSpam Probability: {spam_prob:.2f}%")
