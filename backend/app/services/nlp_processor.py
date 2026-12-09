
import re
import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# Initialize NLP tools
STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """Clean and normalize resume text."""

    # Convert to lowercase
    text = text.lower()

    # Remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Preserve letters, numbers, dots, +, # and spaces
    text = re.sub(r"[^a-z0-9\s.+#]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def tokenize_text(text: str) -> list:
    """Split text into individual tokens."""

    return word_tokenize(text)


def remove_stopwords(tokens: list) -> list:
    """Remove common English words."""

    return [
        token for token in tokens
        if token not in STOP_WORDS
    ]


def lemmatize_tokens(tokens: list) -> list:
    """Convert words into their dictionary forms."""

    return [
        LEMMATIZER.lemmatize(token)
        for token in tokens
    ]


def preprocess_text(text: str) -> dict:
    """Execute the complete NLP preprocessing pipeline."""

    cleaned_text = clean_text(text)

    tokens = tokenize_text(cleaned_text)

    filtered_tokens = remove_stopwords(tokens)

    lemmatized_tokens = lemmatize_tokens(filtered_tokens)

    return {
        "cleaned_text": cleaned_text,
        "tokens": tokens,
        "filtered_tokens": filtered_tokens,
        "lemmatized_tokens": lemmatized_tokens
    }


# Technical skill dictionary
SKILLS = [
    "python",
    "java",
    "javascript",
    "typescript",
    "c++",
    "c#",
    "sql",
    "mongodb",
    "mysql",
    "postgresql",
    "react",
    "react.js",
    "node.js",
    "express.js",
    "html",
    "css",
    "tailwind css",
    "bootstrap",
    "fastapi",
    "django",
    "flask",
    "machine learning",
    "deep learning",
    "natural language processing",
    "nlp",
    "artificial intelligence",
    "data science",
    "data analysis",
    "pandas",
    "numpy",
    "scikit-learn",
    "tensorflow",
    "pytorch",
    "keras",
    "computer vision",
    "opencv",
    "hugging face",
    "transformers",
    "llm",
    "large language models",
    "rag",
    "retrieval augmented generation",
    "langchain",
    "faiss",
    "git",
    "github",
    "docker",
    "aws",
    "azure",
    "power bi",
    "tableau"
]


def extract_skills(text: str) -> list:
    """Extract known technical skills from original resume text."""

    normalized_text = text.lower()
    normalized_text = re.sub(r"\s+", " ", normalized_text)

    found_skills = []

    for skill in SKILLS:
        pattern = (
            r"(?<![a-z0-9.])"
            + re.escape(skill)
            + r"(?![a-z0-9.])"
        )

        if re.search(pattern, normalized_text):
            found_skills.append(skill)

    return found_skills



def analyze_resume_text(text: str) -> dict:
    """Perform preprocessing and skill extraction."""

    processed_data = preprocess_text(text)

    skills = extract_skills(text)

    return {
        "preprocessing": processed_data,
        "extracted_skills": skills,
        "total_skills_found": len(skills)
    }
