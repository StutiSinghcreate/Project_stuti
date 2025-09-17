import os
import re
import pdfplumber
import docx2txt

EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
PHONE_RE = re.compile(r"(\+?\d{1,3}[-.\s]?)?(\(?\d{2,4}\)?[-.\s]?)?[\d\-.\s]{5,15}")
URL_RE = re.compile(r"https?://\S+|www\.\S+")

def extract_text_from_pdf(path):
    text_chunks = []
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text_chunks.append(t)
    except Exception:
        # fallback: try reading binary and decode (rare)
        with open(path, 'rb') as f:
            try:
                raw = f.read()
                text_chunks.append(raw.decode('utf-8', errors='ignore'))
            except Exception:
                pass
    return "\n".join(text_chunks)

def extract_text_from_docx(path):
    try:
        text = docx2txt.process(path)
        return text or ""
    except Exception:
        return ""

def extract_text_from_txt(path):
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()

def extract_text(path):
    _, ext = os.path.splitext(path.lower())
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    elif ext in (".docx", ".doc"):
        return extract_text_from_docx(path)
    elif ext in (".txt",):
        return extract_text_from_txt(path)
    else:
        # try best-effort: treat as text
        return extract_text_from_txt(path)

def anonymize_text(text):
    """
    Remove emails, phones and urls from text to reduce bias/leakage.
    """
    t = EMAIL_RE.sub("[email_removed]", text)
    t = URL_RE.sub("[url_removed]", t)
    t = PHONE_RE.sub("[phone_removed]", t)
    # remove common labels like 'Name: John Doe' to reduce name leakage
    t = re.sub(r"(?im)^\s*name\s*[:\-]\s*.*$", "", t)
    return t
