import os
import pdfplumber
import nltk
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Download tokenizer (only first time)
nltk.download('punkt')

# Load Transformer Model
print("Loading AI Model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# Paths
RESUME_FOLDER = "resumes"
JOB_FILE = "job_description.txt"

# Read Job Description
with open(JOB_FILE, "r", encoding="utf-8") as file:
    job_description = file.read()

# Extract text from PDF
def extract_text_from_pdf(pdf_path):
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
    return text

# Extract candidate name (assumes name is in first non-empty line)
def extract_name(text):
    lines = text.split("\n")
    for line in lines:
        if line.strip():
            return line.strip()
    return "Unknown"

# Load Resumes
resumes = []
resume_names = []
candidate_names = []

for file in os.listdir(RESUME_FOLDER):
    path = os.path.join(RESUME_FOLDER, file)

    # PDF Resume
    if file.endswith(".pdf"):
        text = extract_text_from_pdf(path)

        if text.strip():
            resumes.append(text)
            resume_names.append(file)
            candidate_names.append(extract_name(text))

    # TXT Resume
    elif file.endswith(".txt"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()

            resumes.append(text)
            resume_names.append(file)
            candidate_names.append(extract_name(text))

        except Exception as e:
            print(f"Error reading {file}: {e}")

# Check if resumes exist
if not resumes:
    print("No valid resumes found!")
    exit()

# Generate Embeddings
print("Analyzing resumes...")
job_embedding = model.encode([job_description])
resume_embeddings = model.encode(resumes)

# Compute Similarity Scores
scores = cosine_similarity(job_embedding, resume_embeddings)[0]

# Rank Resumes
ranked_resumes = sorted(
    zip(resume_names, candidate_names, scores),
    key=lambda x: x[2],
    reverse=True
)

# Keywords for Explainability
keywords = [
    "python",
    "machine learning",
    "deep learning",
    "nlp",
    "tensorflow",
    "data",
    "git",
    "ai"
]

# Display Results
print("\n========== Resume Screening Results ==========\n")

for index, (file_name, candidate_name, score) in enumerate(ranked_resumes, start=1):

    resume_idx = resume_names.index(file_name)
    resume_text = resumes[resume_idx].lower()

    matched_skills = [
        kw for kw in keywords if kw.lower() in resume_text
    ]

    print(f"Rank #{index}")
    print(f"Candidate Name  : {candidate_name}")
    print(f"Resume File     : {file_name}")
    print(f"Similarity Score: {round(score * 100, 2)}%")
    print(f"Matched Skills  : {', '.join(matched_skills) if matched_skills else 'None'}")
    print("-" * 50)

print("\nScreening Complete!")