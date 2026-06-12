
import streamlit as st
st.set_page_config(layout="wide")
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("AI Powered Resume Scanner")

uploaded_file = st.file_uploader("Upload Resume", type=["pdf"])
job_description = st.text_area("Paste Job Description")

if uploaded_file and job_description:

    reader = PdfReader(uploaded_file)

    resume_text = ""

    for page in reader.pages:
        resume_text += page.extract_text()

    texts = [resume_text, job_description]

    cv = CountVectorizer()
    matrix = cv.fit_transform(texts)

    score = cosine_similarity(matrix)[0][1]

    st.success("Analysis Completed")

    skills = [
        "python",
        "sql",
        "machine learning",
        "data analysis",
        "power bi",
        "excel"
    ]

    found = []
    missing = []

    for skill in skills:
        if skill in resume_text.lower():
            found.append(skill)
        else:
            missing.append(skill)

    st.subheader("Skills Found")
    st.write("Skills Found:", ", ".join(found))

    st.subheader("Missing Skills")
    st.write("Missing Skills:", ", ".join(missing))

    st.write("ATS Score:", round(score * 100, 2), "%")

    st.progress(int(score * 100))
    ats_score = score * 100

    if ats_score >= 80:
        st.success("Excellent Match ⭐")
    elif ats_score >= 60:
        st.warning("Good Match 👍")
    else:
        st.error("Needs Improvement ⚠️")
    st.subheader("Resume Statistics")

    word_count = len(resume_text.split())
    char_count = len(resume_text)

    st.write("📄 Total Words:", word_count)
    st.write("🔤 Total Characters:", char_count)
    st.subheader("Recommendations")

    if missing:
        for skill in missing:
            st.write(f"✅ Add '{skill}' to improve your ATS score")
    else:
        st.success("🎉 Great! All required skills are present.")
    with st.expander("📄 View Extracted Resume Text"):
        st.write(resume_text)
