
from pathlib import Path
import sys

# Add the backend directory to Python's module search path
BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.services.semantic_matcher import (
    generate_embedding,
    calculate_semantic_similarity
)


resume_text = """
Developed web applications using Python, React,
FastAPI and SQL. Experienced in building REST APIs
and working with machine learning.
"""

job_description = """
Looking for a software developer with experience
in Python programming, React frontend development,
REST API development and database management.
"""


# Generate embeddings
resume_embedding = generate_embedding(resume_text)
job_embedding = generate_embedding(job_description)

print("Resume embedding dimensions:", resume_embedding.shape)
print("Job description embedding dimensions:", job_embedding.shape)


# Calculate semantic similarity
score = calculate_semantic_similarity(
    resume_text,
    job_description
)

print("\nSemantic Similarity Score:", score, "%")
