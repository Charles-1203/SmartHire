
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from app.services.resume_matcher import (
    calculate_similarity,
    compare_skills,
    generate_skill_recommendations
)


# ==========================================
# 1. LOAD TRANSFORMER MODEL
# ==========================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)


# ==========================================
# 2. GENERATE EMBEDDINGS
# ==========================================

def generate_embedding(text: str):

    if not text or not text.strip():
        raise ValueError("Input text cannot be empty.")

    return model.encode(
        text,
        convert_to_tensor=False,
        normalize_embeddings=True
    )


# ==========================================
# 3. SEMANTIC SIMILARITY
# ==========================================

def calculate_semantic_similarity(
    resume_text: str,
    job_description: str
):

    resume_embedding = generate_embedding(resume_text)
    job_embedding = generate_embedding(job_description)

    similarity = cosine_similarity(
        [resume_embedding],
        [job_embedding]
    )[0][0]

    similarity = max(0.0, min(1.0, float(similarity)))

    return round(similarity * 100, 2)


# ==========================================
# 4. HYBRID MATCHING ENGINE
# ==========================================

def analyze_hybrid_match(
    resume_text: str,
    job_description: str
):

    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")

    if not job_description or not job_description.strip():
        raise ValueError("Job description cannot be empty.")

    # TF-IDF matching
    tfidf_score = calculate_similarity(
        resume_text,
        job_description
    )

    # Transformer semantic matching
    semantic_score = calculate_semantic_similarity(
        resume_text,
        job_description
    )

    # Technical skill analysis
    skill_analysis = compare_skills(
        resume_text,
        job_description
    )

    # Recommendations for missing skills
    missing_skills = skill_analysis["missing_skills"]

    recommendations = generate_skill_recommendations(
        missing_skills
    )

    # Initial weighted combination
    hybrid_score = (
        tfidf_score * 0.30
        + semantic_score * 0.70
    )

    return {
        "tfidf_score": round(float(tfidf_score), 2),
        "semantic_score": semantic_score,
        "hybrid_score": round(float(hybrid_score), 2),
        "skill_analysis": skill_analysis,
        "recommendations": recommendations
    }
