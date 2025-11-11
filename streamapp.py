# app.py
# Streamlit App for Spam/Ham prediction

import streamlit as st
import joblib

# Load model + vectorizer
model = joblib.load("output/spam_classifier.pkl")
vectorizer = joblib.load("output/tfidf_vectorizer.pkl")

st.set_page_config(page_title="Spam Mail Detector", page_icon="⏳")

st.title("✉ Spam vs Ham Email/SMS Classifier ✉")
st.markdown("Enter a message to check if it's Spam or  Not Spam.")

# Input text
user_input = st.text_area("✉️ Enter your mail here:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a message to classify.")
    else:
        text_vector = vectorizer.transform([user_input])
        prediction = model.predict(text_vector)[0]
        try:
            le = joblib.load("output/label_encoder.pkl")
            label = le.inverse_transform([prediction])[0]
        except:
            label = str(prediction)

        # Display result
        if label.lower() == "spam" or prediction == 1:
            st.error("🚨 This message is classified as **SPAM**!")
        else:
            st.success("✅ This message is NOT A SPAM.")

st.markdown("---")
st.info("Model: Logistic Regression | Features: TF-IDF | Dataset: spam_ham_dataset.csv")
