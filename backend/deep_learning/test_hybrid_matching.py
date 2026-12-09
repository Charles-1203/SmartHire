
from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.services.semantic_matcher import analyze_hybrid_match


resume_text = """
Python developer with experience in React, FastAPI,
SQL, machine learning, Pandas and NumPy.

Developed REST APIs and web applications.
Worked with Git and GitHub.
"""

job_description = """
We are looking for a Python developer skilled in
React, FastAPI, SQL, Docker, AWS and machine learning.

The candidate should have experience building
REST APIs and deploying applications.
"""


result = analyze_hybrid_match(
    resume_text,
    job_description
)


print("\n========== HYBRID MATCH RESULTS ==========")

print("\nTF-IDF Score:")
print(result["tfidf_score"], "%")

print("\nSemantic Similarity:")
print(result["semantic_score"], "%")

print("\nHybrid Matching Score:")
print(result["hybrid_score"], "%")

print("\nSkill Analysis:")
print(result["skill_analysis"])

print("\nRecommendations:")
for recommendation in result["recommendations"]:
    print(recommendation)
