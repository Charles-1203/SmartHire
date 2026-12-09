
from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.services.llm_service import generate_career_guidance

resume = """
Python, FastAPI, SQL, React, Machine Learning,
NLP, PyTorch and Sentence Transformers.
Project: SmartHire AI Resume Analyzer.
Education: B.Tech Information Technology.
"""

question = "What skills should I learn next to become an AI Engineer?"

print("Generating career guidance...\n")

answer = generate_career_guidance(
    question=question,
    resume_text=resume
)

print("========== SMART HIRE AI CAREER ASSISTANT ==========\n")
print(answer)
