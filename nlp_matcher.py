from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import re

def normalize_text(s):
    if not s:
        return ""
    # basic normalization
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s

def compute_fit_scores(job_description, resumes_texts, filenames, skills_list):
    """
    job_description: str
    resumes_texts: list of str (same order as filenames)
    filenames: list of str
    skills_list: list of skills (strings)
    
    Returns: pandas.DataFrame with columns:
      filename, score (0-100), matched_skills (comma separated), top_skill_matches_count
    """
    docs = [job_description] + resumes_texts
    docs_norm = [normalize_text(d) for d in docs]

    # TF-IDF
    vectorizer = TfidfVectorizer(stop_words='english', max_features=20000)
    X = vectorizer.fit_transform(docs_norm)  # shape (n_docs, n_features)
    job_vec = X[0]
    resume_vecs = X[1:]

    sims = cosine_similarity(job_vec, resume_vecs).flatten()  # length = n_resumes

    # Normalize similarity to 0-100
    # cosine_similarity returns in [0,1] for non-negative vectors, but allow for small rounding negatives
    import numpy as np
    sims = np.clip(sims, 0, 1)
    scores = (sims * 100).round(2)

    # skill matching (simple substring match)
    skill_matches = []
    for text in resumes_texts:
        txt = text.lower()
        matched = []
        for skill in skills_list:
            skill_norm = skill.strip().lower()
            # match whole words or common variants
            if skill_norm and re.search(r"\b" + re.escape(skill_norm) + r"\b", txt):
                matched.append(skill_norm)
        skill_matches.append(matched)

    rows = []
    for fname, score, matched in zip(filenames, scores, skill_matches):
        rows.append({
            "filename": fname,
            "score": float(score),
            "matched_skills": ", ".join(sorted(set(matched))),
            "top_skill_matches_count": len(set(matched))
        })

    df = pd.DataFrame(rows)
    df = df.sort_values(by=["score", "top_skill_matches_count"], ascending=False).reset_index(drop=True)
    return df
