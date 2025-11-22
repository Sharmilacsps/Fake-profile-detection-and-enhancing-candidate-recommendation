import spacy
import re
import json
import fitz  # PyMuPDF
import docx2txt
from pathlib import Path

# ======================================
# Load NLP model
# ======================================
try:
    nlp = spacy.load("en_core_web_sm")
    print(" Loaded spaCy model for name extraction.")
except OSError:
    print("spaCy model not found. Name extraction will use a fallback method.")
    nlp = None

# ======================================
# Text Extraction Helpers
# ======================================
def extract_text_from_pdf(file_path):
    text = ""
    with fitz.open(file_path) as doc:
        for page in doc:
            text += page.get_text() + "\n"
    return text

def extract_text_from_docx(file_path):
    return docx2txt.process(file_path)

# ======================================
# Section Splitting Logic
# ======================================
SECTION_HEADERS = [
    "education", "skills", "projects", "experience", "work experience",
    "activities", "extracurricular", "volunteering", "publications", 
    "courses", "honors", "awards", "certifications", "licenses",
    "organizations", "interests", "languages", "summary", "profile", "about"
]

def normalize_header(s: str) -> str:
    """Removes non-alphabetic characters and converts to lowercase for matching."""
    return re.sub(r'[^a-z]', '', s.lower())

def split_into_sections(text: str) -> dict:
    """Splits resume text into logical sections based on common headers."""
    sections = {"header": []}
    current_section = "header"
    
    for line in text.split("\n"):
        cleaned_line = line.strip()
        if not cleaned_line:
            continue
            
        normalized_line = normalize_header(cleaned_line)
        matched = False
        
        # Check if the line is a section header
        if len(cleaned_line.split()) <= 3: # Headers are usually short
            for header in SECTION_HEADERS:
                if header in normalized_line:
                    # Map variations to a canonical key
                    if "experience" in header: current_section = "experience"
                    elif "education" in header: current_section = "education"
                    elif "skill" in header: current_section = "skills"
                    elif "project" in header: current_section = "projects"
                    elif "activit" in header or "curricular" in header: current_section = "activities"
                    elif "volunteer" in header: current_section = "volunteering"
                    elif "publication" in header: current_section = "publications"
                    elif "course" in header: current_section = "courses"
                    elif "honor" in header or "award" in header: current_section = "honors"
                    elif "license" in header or "cert" in header: current_section = "licenses"
                    elif "organiza" in header: current_section = "organizations"
                    elif "interest" in header: current_section = "interests"
                    elif "language" in header: current_section = "languages"
                    elif "summary" in header or "profile" in header or "about" in header: current_section = "summary"
                    else: current_section = header
                    
                    sections.setdefault(current_section, [])
                    matched = True
                    break
        
        if not matched:
            sections.setdefault(current_section, []).append(cleaned_line)
            
    return sections

# ======================================
# Specific Information Extractors
# ======================================
def extract_name(text):
    if nlp:
        doc = nlp(text.split("\n")[0])
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                return ent.text.strip()
    return " ".join(text.split("\n")[0].strip().split()[:2])

def clean_and_join(section_lines):
    """Joins a list of lines into a single string."""
    return "\n".join([line.strip() for line in section_lines if line.strip()])

# ======================================
# Main Parsing Function (This is called by your Flask app)
# ======================================
def parse_resume_to_full_schema(file_path):
    """
    Parses a resume and structures the output to match the 39-column schema.
    """
    if str(file_path).endswith(".pdf"):
        text = extract_text_from_pdf(file_path)
    elif str(file_path).endswith(".docx"):
        text = extract_text_from_docx(file_path)
    else:
        raise ValueError("Unsupported file format. Please upload PDF or DOCX.")

    sections = split_into_sections(text)

    # --- Extract text content for each relevant section ---
    experiences_text = clean_and_join(sections.get("experience", []))
    educations_text = clean_and_join(sections.get("education", []))
    skills_text = clean_and_join(sections.get("skills", []))
    projects_text = clean_and_join(sections.get("projects", []))
    licenses_text = clean_and_join(sections.get("licenses", []))
    volunteering_text = clean_and_join(sections.get("volunteering", []))
    publications_text = clean_and_join(sections.get("publications", []))
    courses_text = clean_and_join(sections.get("courses", []))
    honors_text = clean_and_join(sections.get("honors", []))
    languages_text = clean_and_join(sections.get("languages", []))
    organizations_text = clean_and_join(sections.get("organizations", []))
    interests_text = clean_and_join(sections.get("interests", []))
    activities_text = clean_and_join(sections.get("activities", []))
    about_text = clean_and_join(sections.get("summary", []))

    # --- Automatically calculate the 'Number of...' columns ---
    # A simple heuristic: count the number of non-empty lines in each section
    def count_entries(text_block):
        if not text_block: return 0
        return len([line for line in text_block.split('\n') if line.strip()])

    # --- Assemble the final dictionary with ALL 39 columns ---
    parsed_data = {
        # Text Columns
        'Full Name': extract_name(text),
        'Workplace': experiences_text.split('\n')[0] if experiences_text else "", # Approximation
        'Location': "", # Often hard to parse reliably, can be left blank
        'About': about_text,
        'Experiences': experiences_text,
        'Educations': educations_text,
        'Licenses': licenses_text,
        'Volunteering': volunteering_text,
        'Skills': skills_text,
        'Recommendations': "", # Cannot be parsed from a resume
        'Projects': projects_text,
        'Publications': publications_text,
        'Courses': courses_text,
        'Honors': honors_text,
        'Scores': "", # Often part of education, hard to isolate
        'Languages': languages_text,
        'Organizations': organizations_text,
        'Interests': interests_text,
        'Activities': activities_text,
        'Intro': "", # Placeholder
        'Photo': "Unknown", # Placeholder
        
        # Numeric Columns (Calculated + Default)
        'Connections': 0, # Cannot be parsed, default to 0
        'Followers': 0, # Cannot be parsed, default to 0
        'Number of Experiences': count_entries(experiences_text),
        'Number of Educations': count_entries(educations_text),
        'Number of Licenses': count_entries(licenses_text),
        'Number of Volunteering': count_entries(volunteering_text),
        'Number of Skills': len(re.split(r'[,|\n]', skills_text)) if skills_text else 0,
        'Number of Recommendations': 0,
        'Number of Projects': count_entries(projects_text),
        'Number of Publications': count_entries(publications_text),
        'Number of Courses': count_entries(courses_text),
        'Number of Honors': count_entries(honors_text),
        'Number of Scores': 0,
        'Number of Languages': count_entries(languages_text),
        'Number of Organizations': count_entries(organizations_text),
        'Number of Interests': count_entries(interests_text),
        'Number of Activities': count_entries(activities_text),
        
        'Label': 'Unknown' # Label is assigned by the AI model later
    }
    
    return parsed_data

# Example of how to run this script for testing (not used by the Flask app)
if __name__ == '__main__':
    # This part will not run when imported by app.py
    # You can place a test file path here to debug the parser directly
    try:
        test_resume_path = "path/to/your/test_resume.pdf" # <-- CHANGE THIS
        if Path(test_resume_path).exists():
            parsed = parse_resume_to_full_schema(test_resume_path)
            print(json.dumps(parsed, indent=4))
        else:
            print(f"Test file not found at: {test_resume_path}")
            print("To test, change the path in the if __name__ == '__main__': block.")
    except Exception as e:
        print(f"An error occurred during standalone test: {e}")

