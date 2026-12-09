
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

BACKEND_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BACKEND_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Current Gemini Flash model
GEMINI_MODEL = "gemini-3.8-flash"


# ==========================================
# 2. INITIALIZE GEMINI CLIENT
# ==========================================

def get_gemini_client():

    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing. "
            "Check your backend .env file."
        )

    return genai.Client(api_key=GEMINI_API_KEY)


# ==========================================
# 3. GENERATE AI RESPONSE
# ==========================================

def generate_ai_response(prompt: str):

    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    client = get_gemini_client()

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.4,
            max_output_tokens=2048
        )
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    return response.text.strip()


# ==========================================
# 4. GENERATE RESUME IMPROVEMENT SUGGESTIONS
# ==========================================

def generate_resume_feedback(
    resume_text: str,
    job_description: str
):

    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")

    if not job_description or not job_description.strip():
        raise ValueError("Job description cannot be empty.")

    prompt = f"""
You are an experienced technical resume reviewer
and career development assistant.

Analyze the following resume against the job description.

RESUME:
{resume_text[:15000]}

JOB DESCRIPTION:
{job_description[:10000]}

Provide your analysis using these sections:

1. RESUME STRENGTHS
Identify the strongest qualifications and relevant experience.

2. AREAS FOR IMPROVEMENT
Identify weaknesses, missing details, and unclear statements.

3. MISSING TECHNICAL SKILLS
Identify relevant skills from the job description
that are not evident in the resume.

4. RESUME IMPROVEMENT SUGGESTIONS
Give specific and actionable recommendations.

5. PROJECT RECOMMENDATIONS
Suggest practical projects that could help demonstrate
relevant technical skills.

6. OVERALL FEEDBACK
Provide a concise and constructive assessment.

Important rules:
- Do not invent qualifications or work experience.
- Do not claim the candidate possesses skills that
  are not demonstrated in the resume.
- Distinguish between missing evidence and lack of ability.
- Keep recommendations realistic and actionable.
"""

    return generate_ai_response(prompt)




# 5. GENERATE INTERVIEW QUESTIONS

def generate_interview_questions(
    resume_text: str,
    job_description: str,
    number_of_questions: int = 10
):

    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")

    if not job_description or not job_description.strip():
        raise ValueError("Job description cannot be empty.")

    if not 1 <= number_of_questions <= 20:
        raise ValueError(
            "Number of questions must be between 1 and 20."
        )

    prompt = f"""
You are an experienced technical interviewer
and recruitment specialist.

Generate {number_of_questions} personalized interview
questions based on the candidate's resume and the
target job description.

CANDIDATE RESUME:
{resume_text[:12000]}

JOB DESCRIPTION:
{job_description[:8000]}

For each question, provide:

1. Question number.
2. Interview question.
3. Category:
   - Technical
   - Project-based
   - Problem-solving
   - Behavioral
4. Difficulty:
   - Easy
   - Medium
   - Hard
5. What the interviewer expects in a good answer.
6. A sample answer or answer outline.

Requirements:
- Tailor questions to the candidate's actual resume.
- Cover important skills from the job description.
- Include questions about projects mentioned in the resume.
- Include practical, scenario-based technical questions.
- Include at least one behavioral question.
- Avoid repeating questions.
- Do not invent candidate experience.
- Keep sample answers technically accurate.
- Format the response clearly using numbered sections.
"""

    return generate_ai_response(prompt)


def generate_career_guidance(
    question: str,
    resume_text: str = "",
    job_description: str = ""
):
    if not question or not question.strip():
        raise ValueError("Career question cannot be empty.")

    prompt = f"""
You are SmartHire AI, an experienced career guidance assistant.

Answer the user's career-related question clearly and practically.

USER QUESTION:
{question[:3000]}

CANDIDATE RESUME:
{resume_text[:10000] if resume_text else "No resume provided."}

TARGET JOB DESCRIPTION:
{job_description[:5000] if job_description else "No job description provided."}

Instructions:
1. Personalize your answer using the resume when available.
2. Identify relevant skills and skill gaps.
3. Give practical, actionable recommendations.
4. Suggest a learning roadmap when appropriate.
5. Do not invent qualifications or work experience.
6. Use simple language and clear headings.
7. If information is insufficient, explain what is missing.
"""

    return generate_ai_response(prompt)
