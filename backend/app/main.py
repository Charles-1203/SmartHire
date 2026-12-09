from app.services.nlp_processor import analyze_resume_text
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from app.services.resume_parser import extract_resume_text
from app.services.resume_matcher import analyze_job_match
from app.services.semantic_matcher import analyze_hybrid_match
from app.services.llm_service import generate_resume_feedback
from app.services.llm_service import generate_interview_questions
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI(
    title="SmartHire AI",
    description="AI-powered Resume Analyzer and Job Matcher",
    version="1.0.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Root API
@app.get("/")
def home():
    return {
        "message": "Welcome to SmartHire AI!",
        "status": "Backend is running successfully"
    }


# Health check API
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "SmartHire AI"
    }


# Resume upload API
@app.post("/upload-resume")
async def upload_resume(file: UploadFile = File(...)):

    allowed_extensions = [".pdf", ".docx"]

    filename = file.filename or ""
    extension = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    if f".{extension}" not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and DOCX files are supported."
        )

    file_bytes = await file.read()

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    # Maximum file size: 5 MB
    if len(file_bytes) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="File size must not exceed 5 MB."
        )

    try:
        extracted_text = extract_resume_text(filename, file_bytes)

        if not extracted_text.strip():
            raise HTTPException(
                status_code=422,
                detail="No readable text found in the resume."
            )

        return {
            "message": "Resume uploaded and processed successfully!",
            "filename": filename,
            "file_type": extension,
            "character_count": len(extracted_text),
            "extracted_text": extracted_text
        }

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=422,
            detail="Unable to process this document. Please upload a valid PDF or DOCX file."
        )


# NLP Resume Analysis API
@app.post("/analyze-resume")
async def analyze_resume(file: UploadFile = File(...)):

    filename = file.filename or ""
    extension = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    if extension not in ["pdf", "docx"]:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and DOCX files are supported."
        )

    file_bytes = await file.read()

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    if len(file_bytes) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="File size must not exceed 5 MB."
        )

    try:
        # Extract original resume text
        extracted_text = extract_resume_text(
            filename,
            file_bytes
        )

        if not extracted_text.strip():
            raise HTTPException(
                status_code=422,
                detail="No readable text found in resume."
            )

        # Perform NLP analysis
        analysis = analyze_resume_text(extracted_text)

        return {
            "message": "Resume NLP analysis completed!",
            "filename": filename,
            "original_text": extracted_text,
            "analysis": analysis
        }

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=422,
            detail="Unable to analyze this resume."
        )


@app.post("/match-resume")
async def match_resume(
    file: UploadFile = File(...),
    job_description: str = Form(...)
):
    """Compare an uploaded resume against a job description."""

    filename = file.filename or ""
    extension = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    # Validate file type
    if extension not in ["pdf", "docx"]:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and DOCX files are supported."
        )

    # Validate job description
    if not job_description.strip():
        raise HTTPException(
            status_code=400,
            detail="Job description cannot be empty."
        )

    if len(job_description) > 20000:
        raise HTTPException(
            status_code=400,
            detail="Job description must not exceed 20,000 characters."
        )

    # Read uploaded resume
    file_bytes = await file.read()

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded resume is empty."
        )

    if len(file_bytes) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Resume file must not exceed 5 MB."
        )

    try:
        # Extract resume text
        resume_text = extract_resume_text(
            filename,
            file_bytes
        )

        if not resume_text.strip():
            raise HTTPException(
                status_code=422,
                detail="No readable text found in resume."
            )

        # Perform ML matching
        match_results = analyze_job_match(
            resume_text,
            job_description
        )

        return {
            "message": "Resume and job matching completed successfully!",
            "filename": filename,
            "match_results": match_results
        }

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=422,
            detail="Unable to process resume matching."
        )



@app.post("/hybrid-match")
async def hybrid_match_resume(
    file: UploadFile = File(...),
    job_description: str = Form(...)
):
    # Validate file type
    if not file.filename.lower().endswith((".pdf", ".docx")):
        raise HTTPException(
            status_code=400,
            detail="Only PDF and DOCX files are supported."
        )

    # Validate job description
    if not job_description.strip():
        raise HTTPException(
            status_code=400,
            detail="Job description cannot be empty."
        )

    # Read uploaded file
    file_bytes = await file.read()

    # Validate file size (5 MB)
    if len(file_bytes) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="File size must not exceed 5 MB."
        )

    try:
        # Extract resume text
        resume_text = extract_resume_text(
            file.filename,
            file_bytes
        )

        if not resume_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No readable text found in the resume."
            )

        # Perform hybrid analysis
        result = analyze_hybrid_match(
            resume_text,
            job_description
        )

        return {
            "filename": file.filename,
            "message": "Hybrid resume analysis completed successfully.",
            "results": result
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Hybrid analysis failed: {str(error)}"
        )



@app.post("/ai-resume-feedback")
async def ai_resume_feedback(
    file: UploadFile = File(...),
    job_description: str = Form(...)
):
    # Validate file type
    if not file.filename or not file.filename.lower().endswith((".pdf", ".docx")):
        raise HTTPException(
            status_code=400,
            detail="Only PDF and DOCX files are supported."
        )

    # Validate job description
    if not job_description.strip():
        raise HTTPException(
            status_code=400,
            detail="Job description cannot be empty."
        )

    # Read uploaded file
    file_bytes = await file.read()

    # Validate file size
    if len(file_bytes) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="File size must not exceed 5 MB."
        )

    try:
        # Extract resume text
        resume_text = extract_resume_text(
            file.filename,
            file_bytes
        )

        if not resume_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No readable text found in the resume."
            )

        # Generate Gemini feedback
        feedback = generate_resume_feedback(
            resume_text,
            job_description
        )

        return {
            "filename": file.filename,
            "message": "AI resume feedback generated successfully.",
            "ai_feedback": feedback
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        raise HTTPException(
            status_code=502,
            detail="AI resume feedback generation failed. Check the Gemini API configuration and try again."
        )


@app.post("/generate-interview-questions")
async def generate_interview_questions_api(
    file: UploadFile = File(...),
    job_description: str = Form(...),
    number_of_questions: int = Form(10)
):
    try:
        # Validate file type
        if not file.filename.lower().endswith((".pdf", ".docx")):
            raise HTTPException(
                status_code=400,
                detail="Only PDF and DOCX files are supported."
            )

        # Validate job description
        if not job_description.strip():
            raise HTTPException(
                status_code=400,
                detail="Job description cannot be empty."
            )

        # Validate number of questions
        if not 1 <= number_of_questions <= 20:
            raise HTTPException(
                status_code=400,
                detail="Number of questions must be between 1 and 20."
            )

        # Read uploaded resume
        file_bytes = await file.read()

        if not file_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        if len(file_bytes) > 5 * 1024 * 1024:
            raise HTTPException(
                status_code=400,
                detail="File size must not exceed 5 MB."
            )

        # Extract resume text
        resume_text = extract_resume_text   (
            file.filename,
            file_bytes
        )

        if not resume_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No readable text found in resume."
            )

        # Generate interview questions using Gemini
        questions = generate_interview_questions(
            resume_text,
            job_description,
            number_of_questions
        )

        return {
            "filename": file.filename,
            "message": "Interview questions generated successfully.",
            "number_of_questions": number_of_questions,
            "interview_questions": questions
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        raise HTTPException(
            status_code=502,
            detail="AI interview question generation failed. Check the backend logs."
        )
