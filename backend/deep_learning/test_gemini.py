
from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.services.llm_service import generate_resume_feedback


resume_text = """
Python Developer

Technical Skills:
Python, FastAPI, React, SQL, Pandas, NumPy,
Scikit-learn, Git and GitHub.

Projects:
1. SmartHire AI - AI-powered resume analyzer
   using Python, FastAPI, NLP and Machine Learning.

2. E-commerce API - Developed REST APIs using
   FastAPI and PostgreSQL.

Education:
Bachelor's degree in Computer Science.
"""

job_description = """
We are hiring a Junior Python Developer.

Required Skills:
Python, Django, FastAPI, REST APIs, SQL,
PostgreSQL, React, Docker, AWS and Machine Learning.

Responsibilities:
Develop backend applications, build REST APIs,
manage databases and collaborate with frontend developers.
"""


print("Generating AI-powered resume feedback...\n")

feedback = generate_resume_feedback(
    resume_text,
    job_description
)

print("========== GEMINI AI RESUME FEEDBACK ==========\n")
print(feedback)
