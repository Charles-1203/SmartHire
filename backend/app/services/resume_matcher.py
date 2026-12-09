
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.services.nlp_processor import extract_skills


# Learning recommendations for commonly identified skills
SKILL_RECOMMENDATIONS = {
    "python": {
        "topics": ["Python fundamentals", "OOP", "File handling", "Exception handling"],
        "project": "Build a Python-based resume parser."
    },
    "machine learning": {
        "topics": ["Supervised learning", "Unsupervised learning", "Model evaluation"],
        "project": "Build a machine learning model to predict house prices."
    },
    "deep learning": {
        "topics": ["Neural networks", "Backpropagation", "Activation functions"],
        "project": "Build an image classification model."
    },
    "sql": {
        "topics": ["Joins", "Subqueries", "Aggregations", "Database design"],
        "project": "Build a database for an employee management system."
    },
    "docker": {
        "topics": ["Containers", "Images", "Dockerfiles", "Docker Compose"],
        "project": "Containerize a Python FastAPI application."
    },
    "tensorflow": {
        "topics": ["Tensors", "Keras", "Neural networks", "Model training"],
        "project": "Build a neural network for handwritten digit recognition."
    },
    "pytorch": {
        "topics": ["Tensors", "Autograd", "Neural networks", "Training loops"],
        "project": "Build an image classifier using PyTorch."
    },
    "fastapi": {
        "topics": ["REST APIs", "Routing", "Pydantic", "Dependency injection"],
        "project": "Build a REST API for a task management application."
    },
    "react": {
        "topics": ["Components", "Props", "State", "Hooks"],
        "project": "Build an interactive job application dashboard."
    },
    "react.js": {
        "topics": ["Components", "Props", "State", "Hooks"],
        "project": "Build an interactive job application dashboard."
    },
    "javascript": {
        "topics": ["ES6+", "DOM manipulation", "Promises", "Async/await"],
        "project": "Build a dynamic job search application."
    },
    "java": {
        "topics": ["OOP", "Collections", "Exception handling", "Multithreading"],
        "project": "Build a Java-based library management system."
    },
    "mongodb": {
        "topics": ["Documents", "Collections", "CRUD", "Aggregation"],
        "project": "Build a MongoDB-backed inventory management system."
    },
    "pandas": {
        "topics": ["DataFrames", "Data cleaning", "Grouping", "Data analysis"],
        "project": "Analyze a real-world sales dataset using Pandas."
    },
    "numpy": {
        "topics": ["Arrays", "Indexing", "Broadcasting", "Linear algebra"],
        "project": "Build a numerical data analysis application."
    },
    "scikit-learn": {
        "topics": ["Preprocessing", "Model selection", "Pipelines", "Evaluation"],
        "project": "Build an end-to-end classification pipeline."
    },
    "natural language processing": {
        "topics": ["Tokenization", "Text preprocessing", "Embeddings", "Text classification"],
        "project": "Build a resume skill extraction system."
    },
    "nlp": {
        "topics": ["Tokenization", "Text preprocessing", "Embeddings", "Text classification"],
        "project": "Build a resume skill extraction system."
    },
    "git": {
        "topics": ["Commits", "Branches", "Merging", "Conflict resolution"],
        "project": "Manage a collaborative software project using Git."
    },
    "github": {
        "topics": ["Repositories", "Pull requests", "Issues", "GitHub Actions"],
        "project": "Publish a portfolio project with a documented development workflow."
    },
    "aws": {
        "topics": ["EC2", "S3", "IAM", "Cloud deployment"],
        "project": "Deploy a simple web application on AWS."
    },
    "power bi": {
        "topics": ["Data modeling", "DAX", "Power Query", "Visualizations"],
        "project": "Create an interactive business sales dashboard."
    }
}


def generate_skill_recommendations(missing_skills: list) -> list:
    """Generate learning recommendations for missing skills."""

    recommendations = []

    for skill in missing_skills:

        recommendation = SKILL_RECOMMENDATIONS.get(
            skill,
            {
                "topics": [
                    f"{skill} fundamentals",
                    f"Practical applications of {skill}",
                    f"Advanced concepts in {skill}"
                ],
                "project": f"Build a practical project using {skill}."
            }
        )

        recommendations.append({
            "skill": skill,
            "recommended_topics": recommendation["topics"],
            "suggested_project": recommendation["project"]
        })

    return recommendations


def calculate_similarity(resume_text: str, job_description: str) -> float:
    """Calculate textual similarity using TF-IDF and cosine similarity."""

    if not resume_text.strip() or not job_description.strip():
        raise ValueError("Resume and job description cannot be empty.")

    documents = [resume_text, job_description]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000
    )

    tfidf_matrix = vectorizer.fit_transform(documents)

    similarity = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[1:2]
    )[0][0]

    return round(float(similarity) * 100, 2)


def compare_skills(resume_text: str, job_description: str) -> dict:
    """Compare skills found in the resume and job description."""

    resume_skills = set(extract_skills(resume_text))
    required_skills = set(extract_skills(job_description))

    matched_skills = sorted(resume_skills & required_skills)
    missing_skills = sorted(required_skills - resume_skills)
    extra_skills = sorted(resume_skills - required_skills)

    return {
        "resume_skills": sorted(resume_skills),
        "required_skills": sorted(required_skills),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "extra_skills": extra_skills,
        "total_required_skills": len(required_skills),
        "total_matched_skills": len(matched_skills)
    }


def analyze_job_match(resume_text: str, job_description: str) -> dict:
    """Perform matching, skill gap analysis and recommendations."""

    similarity_score = calculate_similarity(
        resume_text,
        job_description
    )

    skill_analysis = compare_skills(
        resume_text,
        job_description
    )

    total_required = skill_analysis["total_required_skills"]
    total_matched = skill_analysis["total_matched_skills"]

    skill_coverage = (
        round((total_matched / total_required) * 100, 2)
        if total_required > 0
        else 0.0
    )

    missing_skills = skill_analysis["missing_skills"]

    recommendations = generate_skill_recommendations(
        missing_skills
    )

    return {
        "similarity_score": similarity_score,
        "skill_coverage": skill_coverage,
        "skill_analysis": skill_analysis,
        "recommendations": recommendations
    }
