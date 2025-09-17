# AI-Powered Resume Screening & Shortlisting Tool

Simple Flask app to parse resumes (PDF/DOCX/TXT), anonymize contact info, compute fit-scores against a job description, and produce a ranked CSV.

## Features
- Resume text extraction (.pdf, .docx, .txt)
- Anonymization of emails, phone numbers, URLs
- TF-IDF + cosine similarity matching between JD and each resume
- Skill matching using a skills list (`skills.txt`)
- Web UI to upload files and get results, and CSV download

## Requirements
Python 3.8+ recommended.

Install dependencies:
```bash
pip install -r requirements.txt
python -m nltk.downloader stopwords
