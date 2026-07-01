import logging
import re
from io import BytesIO
import pypdf

logger = logging.getLogger(__name__)

# Basic ML/AI skills for naive extraction
COMMON_SKILLS = [
    "python", "java", "c++", "sql", "machine learning", "deep learning",
    "nlp", "natural language processing", "computer vision", "aws",
    "gcp", "azure", "docker", "kubernetes", "tensorflow", "pytorch",
    "scikit-learn", "pandas", "numpy", "matplotlib", "llm", "genai",
    "generative ai", "langchain", "vector database", "faiss", "milvus",
    "elasticsearch", "ranking systems", "recommendation systems",
    "data science", "data engineering", "spark", "hadoop", "airflow"
]

def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract all text from a PDF file."""
    try:
        reader = pypdf.PdfReader(BytesIO(pdf_bytes))
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    except Exception as e:
        logger.error(f"Failed to read PDF: {e}")
        return ""

def parse_resume_to_candidate(pdf_bytes: bytes, candidate_id: str) -> dict:
    """
    Parse a PDF resume into the JSON schema expected by the pipeline.
    This is a heuristic/regex-based offline parser.
    """
    text = extract_text_from_pdf(pdf_bytes)
    text_lower = text.lower()
    
    # 1. Extract basic info (naive)
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    name = lines[0] if lines else "Unknown Candidate"
    # Basic cleanup for name if it's too long
    if len(name) > 30:
        name = name[:30] + "..."
        
    # 2. Extract years of experience (naive search for "X years")
    yoe = 0.0
    yoe_match = re.search(r'(\d+)(?:\+)?\s*(?:years?|yrs?)(?:\s+of)?\s+experience', text_lower)
    if yoe_match:
        try:
            yoe = float(yoe_match.group(1))
        except ValueError:
            pass

    # 3. Detect skills
    found_skills = []
    for skill in COMMON_SKILLS:
        # Use word boundaries to avoid partial matches
        if re.search(r'\b' + re.escape(skill) + r'\b', text_lower):
            found_skills.append({
                "name": skill.title() if len(skill) > 3 else skill.upper(),
                "proficiency": "advanced", # default assumption
                "endorsements": 10, # mock
                "duration_months": int(yoe * 12) if yoe > 0 else 24
            })

    # 4. Detect title
    title = "Software Engineer" # Default
    if "machine learning" in text_lower or "ml engineer" in text_lower:
        title = "Machine Learning Engineer"
    elif "data scientist" in text_lower:
        title = "Data Scientist"
    elif "ai engineer" in text_lower:
        title = "AI Engineer"

    # 5. Extract Education (basic)
    education = []
    if "b.tech" in text_lower or "bachelor" in text_lower or "b.s" in text_lower:
        education.append({
            "institution": "University",
            "degree": "B.Tech",
            "field_of_study": "Computer Science",
            "tier": "tier_2"
        })

    # 6. Build Candidate Object
    candidate = {
        "candidate_id": candidate_id,
        "profile": {
            "anonymized_name": name,
            "headline": title,
            "summary": "Parsed from PDF",
            "location": "Unknown",
            "country": "Unknown",
            "years_of_experience": yoe,
            "current_title": title,
            "current_company": "Unknown",
            "current_company_size": "Unknown",
            "current_industry": "Technology"
        },
        "career_history": [
            {
                "company": "Previous Company",
                "title": title,
                "start_date": "2020-01-01",
                "end_date": "2023-01-01",
                "duration_months": 36,
                "is_current": True,
                "description": text[:500] # Use first 500 chars as description for TF-IDF
            }
        ],
        "education": education,
        "skills": found_skills,
        "redrob_signals": {
            # Provide neutral/decent defaults since offline PDFs lack these signals
            "recruiter_response_rate": 0.7,
            "open_to_work_flag": True,
            "notice_period_days": 30,
            "profile_completeness_score": 80.0,
            "github_activity_score": 50.0
        }
    }
    
    return candidate
