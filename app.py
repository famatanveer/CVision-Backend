
import os
import re
import tempfile

import fitz
import nltk
from nltk.corpus import stopwords
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))

app = FastAPI(title="CVision API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

skills_dictionary = {
    "python": ["python"],
    "c++": ["c++", "cpp"],
    "java": ["java"],
    "javascript": ["javascript", "js"],
    "sql": ["sql"],
    "html": ["html"],
    "css": ["css"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning"],
    "artificial intelligence": ["artificial intelligence", "ai"],
    "natural language processing": ["natural language processing", "nlp"],
    "data science": ["data science"],
    "data analysis": ["data analysis", "data analytics"],
    "data visualization": ["data visualization"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "matplotlib": ["matplotlib"],
    "seaborn": ["seaborn"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch", "torch"],
    "keras": ["keras"],
    "computer vision": ["computer vision"],
    "opencv": ["opencv"],
    "statistics": ["statistics", "statistical analysis"],
    "probability": ["probability"],
    "excel": ["excel", "microsoft excel"],
    "power bi": ["power bi"],
    "tableau": ["tableau"],
    "git": ["git"],
    "github": ["github"],
    "linux": ["linux"],
    "problem solving": ["problem solving", "problem-solving"],
    "communication": ["communication", "communication skills"],
    "teamwork": ["teamwork", "team work", "collaboration"],
    "leadership": ["leadership"],
    "project management": ["project management"],
    "critical thinking": ["critical thinking"],
    "fastapi": ["fastapi"],
    "flask": ["flask"],
    "django": ["django"],
    "react": ["react", "react.js"],
    "node.js": ["node.js", "nodejs"],
    "rest api": ["rest api", "restful api"],
    "database management": ["database management"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb"],
    "data structures": ["data structures", "dsa"],
    "algorithms": ["algorithms"],
    "oop": ["oop", "object oriented programming"],
    "web development": ["web development"],
    "cloud computing": ["cloud computing"],
    "aws": ["aws", "amazon web services"],
    "cybersecurity": ["cybersecurity", "cyber security"],
    "agile": ["agile"],
    "scrum": ["scrum"]
}

def extract_resume_text(pdf_path):
    text_parts = []
    with fitz.open(pdf_path) as document:
        for page in document:
            text_parts.append(page.get_text())
    return "\n".join(text_parts).strip()

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [word for word in text.split() if word not in stop_words]
    return " ".join(tokens)

def extract_skills(text):
    text = str(text).lower()
    found_skills = []

    for skill, aliases in skills_dictionary.items():
        for alias in aliases:
            pattern = r"(?<![a-zA-Z0-9])" + re.escape(alias.lower()) + r"(?![a-zA-Z0-9])"
            if re.search(pattern, text):
                found_skills.append(skill)
                break

    return sorted(set(found_skills))

def calculate_text_similarity(resume_text, job_description):
    clean_resume = preprocess_text(resume_text)
    clean_jd = preprocess_text(job_description)

    if not clean_resume or not clean_jd:
        return 0.0

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([clean_resume, clean_jd])
    score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0] * 100

    return round(float(score), 2)

def compare_resume(resume_text, job_description):
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(job_description)

    matched_skills = sorted(set(resume_skills) & set(jd_skills))
    missing_skills = sorted(set(jd_skills) - set(resume_skills))

    skill_match_score = (
        len(matched_skills) / len(jd_skills) * 100 if jd_skills else 0.0
    )

    similarity_score = calculate_text_similarity(
        resume_text, job_description
    )

    return {
        "resume_skills": resume_skills,
        "job_skills": jd_skills,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "skill_match_score": round(skill_match_score, 2),
        "similarity_score": similarity_score
    }

def generate_recommendations(result):
    recommendations = []
    missing = result["missing_skills"]
    similarity = result["similarity_score"]

    if missing:
        recommendations.append(
            "Review these job-related skills: " +
            ", ".join(missing) +
            ". Add only those you genuinely possess."
        )

    if similarity < 30:
        recommendations.append(
            "Tailor your resume summary and project descriptions to the role."
        )
    elif similarity < 60:
        recommendations.append(
            "Improve alignment by highlighting relevant experience and projects."
        )
    else:
        recommendations.append(
            "Your resume has good textual alignment. Keep relevant skills and projects easy to find."
        )

    if not result["resume_skills"]:
        recommendations.append(
            "Add a clearly organized skills section."
        )

    recommendations.append(
        "Do not claim skills or experience that you cannot demonstrate."
    )

    return recommendations

def run_cvision_from_text(resume_text, job_description):
    if not str(resume_text).strip():
        return {"error": "Could not extract readable text from the resume."}

    result = compare_resume(resume_text, job_description)
    result["recommendations"] = generate_recommendations(result)

    return result

@app.get("/")
def home():
    return {
        "status": "healthy",
        "message": "CVision API is running"
    }

@app.post("/analyze")
async def analyze(
    resume: UploadFile = File(...),
    job_description: str = Form(...)
):
    if not resume.filename or not resume.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF resume."
        )

    if not job_description.strip():
        raise HTTPException(
            status_code=400,
            detail="Please provide a job description."
        )

    content = await resume.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded PDF is empty."
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=".pdf"
        ) as temp:
            temp.write(content)
            temp_path = temp.name

        resume_text = extract_resume_text(temp_path)
        result = run_cvision_from_text(
            resume_text, job_description
        )

        if "error" in result:
            raise HTTPException(
                status_code=422,
                detail=result["error"]
            )

        return result

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Resume analysis failed. Please try another PDF."
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
