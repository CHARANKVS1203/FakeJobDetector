import streamlit as st
import pickle
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Load model and vectorizer
with open("models/fake_job_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    words = [word for word in words if word not in ENGLISH_STOP_WORDS]
    return " ".join(words)


# UI
st.set_page_config(page_title="Fake Job Detector", layout="centered")
st.title("🕵️ Fake Job Posting Detector")
st.write("Enter **Job Title + Job Description** to check if the job is Real or Fake.")

job_title = st.text_input("Job Title")
job_desc = st.text_area("Job Description", height=200)

if st.button("Predict"):
    if job_title.strip() == "" or job_desc.strip() == "":
        st.warning("Please enter both job title and job description.")
    else:
        input_text = job_title + " " + job_desc
        cleaned_text = clean_text(input_text)
        vectorized_text = vectorizer.transform([cleaned_text])

        prediction = model.predict(vectorized_text)[0]
        probability = model.predict_proba(vectorized_text)[0][prediction]

        if prediction == 1:
            st.error(f"🚨 Fake Job Detected! (Confidence: {probability*100:.2f}%)")
        else:
            st.success(f"✅ This job looks Real (Confidence: {probability*100:.2f}%)")

st.markdown("---")
st.caption("⚠️ This tool provides AI-based predictions and should not replace human judgment.")
