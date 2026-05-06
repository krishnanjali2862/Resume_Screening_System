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
                    text += page_text + " "
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
    return text

# Load Resumes
resumes = []
resume_names = []

for file in os.listdir(RESUME_FOLDER):
    path = os.path.join(RESUME_FOLDER, file)

    if file.endswith(".pdf"):
        text = extract_text_from_pdf(path)
        if text.strip():
            resumes.append(text)
            resume_names.append(file)

    elif file.endswith(".txt"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                resumes.append(f.read())
                resume_names.append(file)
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

# Compute Similarity
scores = cosine_similarity(job_embedding, resume_embeddings)[0]

# Rank Resumes
ranked_resumes = sorted(
    zip(resume_names, scores),
    key=lambda x: x[1],
    reverse=True
)

# Keywords for Explainability
keywords = [
    "python", "machine learning", "deep learning",
    "nlp", "tensorflow", "data", "git", "ai"
]

# Display Results
print("\nResume Screening Results\n")
for index, (name, score) in enumerate(ranked_resumes, start=1):
    resume_text = resumes[resume_names.index(name)].lower()
    matched_skills = [kw for kw in keywords if kw in resume_text]

    print(f"{index}. Resume: {name}")
    print(f"   Similarity Score: {round(score * 100, 2)}%")
    print(f"   Matched Skills: {matched_skills if matched_skills else 'None'}\n")

print("Screening Complete!")