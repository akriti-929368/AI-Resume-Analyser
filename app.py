import streamlit as st
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2
import re
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk import pos_tag

# Download NLTK resources
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('averaged_perceptron_tagger')

# Page Setup
st.set_page_config(page_title="Resume Job Matcher", page_icon="📋", layout="wide")

st.title("📋 AI Resume Job Matcher")

st.markdown("""
Upload your **Resume (PDF)** and paste a **Job Description** to see how well they match.
This tool uses **TF-IDF** and **Cosine Similarity** to simulate an ATS Resume Scanner.
""")

# Sidebar
with st.sidebar:

    st.header("About")

    st.info("""
This tool helps you:

• Measure resume-job similarity  
• Identify important keywords  
• Detect missing skills  
• Improve your resume
""")

    st.header("How it Works")

    st.write("""
1️⃣ Upload Resume  
2️⃣ Paste Job Description  
3️⃣ Click Analyze  
4️⃣ View Match Score & Suggestions
""")

# ---------------- HELPER FUNCTIONS ---------------- #

def extract_text_from_pdf(uploaded_file):

    try:

        pdf_reader = PyPDF2.PdfReader(uploaded_file)

        text = ""

        for page in pdf_reader.pages:

            page_text = page.extract_text()

            if page_text:
                text += page_text

        return text

    except Exception as e:

        st.error(f"Error reading PDF: {e}")

        return ""


def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    text = re.sub(r'\s+', ' ', text).strip()

    return text


def remove_stopwords(text):

    stop_words = set(stopwords.words('english'))

    words = word_tokenize(text)

    return " ".join([word for word in words if word not in stop_words])


def calculate_similarity(resume_text, job_text):

    resume_processed = remove_stopwords(clean_text(resume_text))

    job_processed = remove_stopwords(clean_text(job_text))

    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform([resume_processed, job_processed])

    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0] * 100

    return round(score,2), resume_processed, job_processed


def extract_keywords(text, num_keywords=10):

    words = word_tokenize(text)

    words = [w for w in words if len(w) > 2]

    tagged_words = pos_tag(words)

    nouns = [w for w,pos in tagged_words if pos.startswith('NN') or pos.startswith('JJ')]

    freq = Counter(nouns)

    return freq.most_common(num_keywords)


def find_missing_keywords(resume_text, job_text):

    resume_words = set(word_tokenize(resume_text))

    job_words = set(word_tokenize(job_text))

    missing = job_words - resume_words

    return list(missing)[:10]

# ---------------- MAIN APP ---------------- #

uploaded_file = st.file_uploader("Upload Resume (PDF)", type=['pdf'])

job_description = st.text_area("Paste Job Description", height=200)

if st.button("Analyze Resume"):

    if not uploaded_file:

        st.warning("Please upload your resume.")

    elif not job_description:

        st.warning("Please paste the job description.")

    else:

        with st.spinner("Analyzing Resume..."):

            resume_text = extract_text_from_pdf(uploaded_file)

            similarity_score, resume_processed, job_processed = calculate_similarity(
                resume_text,
                job_description
            )

            # Match Score
            st.subheader("📊 Match Score")

            st.metric("ATS Match Score", f"{similarity_score}%")

            # Gauge Chart
            fig, ax = plt.subplots(figsize=(6,1))

            colors = ['red','orange','green']

            color_index = min(int(similarity_score // 33),2)

            ax.barh(0, similarity_score, color=colors[color_index])

            ax.set_xlim(0,100)

            ax.set_xlabel("Match Score (%)")

            ax.set_yticks([])

            ax.set_title("Resume vs Job Description")

            st.pyplot(fig)

            # Top Keywords
            st.subheader("🔑 Top Job Keywords")

            keywords = extract_keywords(job_processed)

            for word,count in keywords:

                st.write(f"{word} ({count})")

            # Missing Keywords
            st.subheader("⚠ Missing Keywords")

            missing_keywords = find_missing_keywords(resume_processed, job_processed)

            if missing_keywords:

                st.write(", ".join(missing_keywords))

            else:

                st.write("No important keywords missing.")

            # Suggestions
            st.subheader("💡 Resume Suggestions")

            if similarity_score < 40:

                st.warning("Low match score. Add more relevant skills from the job description.")

            elif similarity_score < 70:

                st.info("Moderate match. Try including more job-specific technologies.")

            else:

                st.success("Great! Your resume matches well with the job description.")