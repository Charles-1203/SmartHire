
from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.services.llm_service import generate_interview_questions


resume_text = """
Python Developer

Technical Skills:
Python, FastAPI, React, SQL, Pandas, NumPy,
Scikit-learn, PyTorch, Git and GitHub.

Projects:

1. SmartHire AI:
Developed an AI-powered resume analyzer using
Python, FastAPI, NLP and Machine Learning.

2. E-commerce API:
Developed REST APIs using FastAPI and PostgreSQL.

Education:
Bachelor's degree in Computer Science.
"""

job_description = """
Junior Python Developer

Required Skills:
Python, Django, FastAPI, REST APIs, SQL,
PostgreSQL, React, Docker, AWS and Machine Learning.

Responsibilities:
Develop backend applications, build REST APIs,
manage databases and collaborate with frontend developers.
"""


print("Generating personalized interview questions...\n")

questions = generate_interview_questions(
    resume_text,
    job_description,
    number_of_questions=10
)

print("========== AI INTERVIEW QUESTIONS ==========\n")
print(questions)
