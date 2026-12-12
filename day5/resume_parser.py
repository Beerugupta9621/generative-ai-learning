
import os
import time
import json
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field
from pypdf import PdfReader
from docx import Document

# ==============================
# API SETUP
# ==============================

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("GROQ_API_KEY is missing in .env file")

client = Groq(api_key=my_api_key)
model = "openai/gpt-oss-120b"


# ==============================
# JOB DESCRIPTION
# ==============================

job_description = """
PASTE YOUR COMPLETE AMAZON SDE-I JOB DESCRIPTION HERE
"""


# ==============================
# PYDANTIC MODELS
# ==============================

class JobD(BaseModel):
    role: str
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    minimum_experience: float | None = None
    education_requirements: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)


class Experience(BaseModel):
    company: str | None = None
    role: str | None = None
    duration: str | None = None
    description: str | None = None
    skills_used: list[str] = Field(default_factory=list)


class Resume(BaseModel):
    name: str | None = None
    email: str | None = None
    phone: str | None = None

    total_experience_years: float | None = None

    skills: list[str] = Field(default_factory=list)
    experiences: list[Experience] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)


class MatchDetails(BaseModel):
    candidate_name: str | None = None
    matching_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    experience_requirement_met: bool | None = None
    final_verdict: str


class MatchResult(BaseModel):
    score: float
    details: MatchDetails


# ==============================
# LLM JSON RESPONSE FUNCTION
# ==============================

def get_json_response(messages):

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_object"}
    )

    raw_output = response.choices[0].message.content

    if not raw_output:
        raise ValueError("Empty response received from Groq")

    return json.loads(raw_output)


# ==============================
# PARSE JOB DESCRIPTION
# ==============================

def parse_job_description(job_description):

    system_prompt = f"""
    You are an expert HR assistant.

    Extract structured information from the job description.

    Return ONLY valid JSON matching this schema:

    {JobD.model_json_schema()}

    Rules:
    1. Do not invent information.
    2. If experience is not mentioned, return null.
    3. Missing lists should be empty.
    4. Extract actual job requirements.
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": job_description}
    ]

    data = get_json_response(messages)

    return JobD(**data)


# ==============================
# RESUME PARSER
# ==============================

def parse_resume(resume_text):

    system_prompt = f"""
    You are an expert resume parser.

    Extract information based on meaning,
    not just exact section headings.

    Experience can appear under:
    - Professional Experience
    - Work History
    - Employment
    - Internships

    Extract skills from the entire resume.

    Return ONLY JSON matching this schema:

    {Resume.model_json_schema()}

    Rules:
    1. Do not invent information.
    2. Missing values should be null.
    3. Missing lists should be empty.
    4. Include internships inside experiences.
    5. Extract projects and certifications.
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": resume_text}
    ]

    data = get_json_response(messages)

    return Resume(**data)


# ==============================
# COMPARE RESUME WITH JOB
# ==============================

def final_score(job, resume):

    prompt = f"""
    You are an expert technical recruiter.

    Compare the candidate's resume with the job description.

    JOB DESCRIPTION:
    {job.model_dump_json(indent=2)}

    CANDIDATE RESUME:
    {resume.model_dump_json(indent=2)}

    Return JSON matching this schema:

    {MatchResult.model_json_schema()}

    Evaluation requirements:

    1. Candidate name.
    2. Matching skills.
    3. Missing important skills.
    4. Whether experience requirement is met.
    5. Overall match score from 0 to 100.
    6. Short final verdict.

    Scoring guidelines:
    - Technical skills: 40%
    - DSA and problem solving: 20%
    - Projects and experience: 20%
    - Education: 10%
    - Preferred skills: 10%

    Only evaluate information supported by the resume.
    Do not assume missing information is present.

    Return ONLY valid JSON.
    """

    messages = [
        {"role": "user", "content": prompt}
    ]

    data = get_json_response(messages)

    result = MatchResult(**data)

    if not 0 <= result.score <= 100:
        raise ValueError("Score must be between 0 and 100")

    return result


# ==============================
# READ PDF
# ==============================

def read_pdf(file_path):

    reader = PdfReader(file_path)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# ==============================
# READ DOCX
# ==============================

def read_docx(file_path):

    document = Document(file_path)

    text = ""

    for paragraph in document.paragraphs:

        if paragraph.text.strip():
            text += paragraph.text + "\n"

    for table in document.tables:

        for row in table.rows:

            for cell in row.cells:

                if cell.text.strip():
                    text += cell.text + "\n"

    return text


# ==============================
# READ RESUME
# ==============================

def read_resume(file_path):

    if file_path.suffix.lower() == ".pdf":
        return read_pdf(file_path)

    elif file_path.suffix.lower() == ".docx":
        return read_docx(file_path)

    return ""


# ==============================
# MAIN PROGRAM
# ==============================

def main():

    resume_folder = Path("resumes")

    if not resume_folder.exists():
        raise FileNotFoundError("Resumes folder not found!")

    # Parse job description once
    print("Analyzing job description...")

    job = parse_job_description(job_description)

    print("Job Role:", job.role)
    print("Required Skills:", job.required_skills)

    all_results = []

    resume_files = [
        file for file in resume_folder.iterdir()
        if file.suffix.lower() in [".pdf", ".docx"]
    ]

    if not resume_files:
        print("No PDF or DOCX resumes found!")
        return

    # Process all resumes
    for file_path in resume_files:

        print("\nProcessing:", file_path.name)

        try:

            resume_text = read_resume(file_path)

            if not resume_text.strip():
                print("Resume is empty or text could not be extracted.")
                continue

            # LLM call 1: Parse resume
            parsed_resume = parse_resume(resume_text)

            time.sleep(5)

            # LLM call 2: Match resume with job
            result = final_score(job, parsed_resume)

            print("Candidate:", parsed_resume.name)
            print("Score:", result.score)

            all_results.append({
                "name": parsed_resume.name or file_path.stem,
                "score": result.score,
                "details": result.details.model_dump()
            })

            time.sleep(5)

        except Exception as e:

            print("Error processing", file_path.name, ":", e)

    # ==============================
    # SORT RESULTS
    # ==============================

    if not all_results:
        print("No resumes were successfully processed.")
        return

    all_results.sort(
        key=lambda candidate: candidate["score"],
        reverse=True
    )

    top_2 = all_results[:2]

    worst_2 = sorted(
        all_results,
        key=lambda candidate: candidate["score"]
    )[:2]

    # ==============================
    # TOP 2 CANDIDATES
    # ==============================

    print("\n========== TOP 2 CANDIDATES ==========")

    for candidate in top_2:

        print("\nName:", candidate["name"])
        print("Score:", candidate["score"], "%")
        print("Details:", candidate["details"])

    # ==============================
    # LOWEST 2 CANDIDATES
    # ==============================

    print("\n========== LOWEST 2 CANDIDATES ==========")

    for candidate in worst_2:

        print("\nName:", candidate["name"])
        print("Score:", candidate["score"], "%")
        print("Details:", candidate["details"])


if __name__ == "__main__":
    main()
