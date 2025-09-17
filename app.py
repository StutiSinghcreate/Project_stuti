import os
from flask import Flask, request, render_template, send_file, redirect, url_for, flash
from werkzeug.utils import secure_filename
import tempfile
import pandas as pd
from resume_parser import extract_text, anonymize_text
from nlp_matcher import compute_fit_scores
import io

# load skills
SKILLS_FILE = "skills.txt"
if os.path.exists(SKILLS_FILE):
    with open(SKILLS_FILE, 'r', encoding='utf-8') as f:
        SKILLS = [line.strip() for line in f if line.strip()]
else:
    SKILLS = []

ALLOWED_EXT = {".pdf", ".docx", ".doc", ".txt"}

app = Flask(__name__)
app.config['SECRET_KEY'] = 'dev_secret_for_demo'  # change in production

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/process", methods=["POST"])
def process():
    job_desc = request.form.get("job_description", "").strip()
    files = request.files.getlist("resumes")
    if not job_desc:
        flash("Please paste a job description.", "danger")
        return redirect(url_for("index"))
    if not files or len(files) == 0:
        flash("Please upload at least one resume file.", "danger")
        return redirect(url_for("index"))

    tmpdir = tempfile.mkdtemp(prefix="resumes_")
    filenames = []
    texts = []
    for f in files:
        if f.filename == "":
            continue
        fn = secure_filename(f.filename)
        _, ext = os.path.splitext(fn.lower())
        if ext not in ALLOWED_EXT:
            flash(f"Skipping unsupported file type: {fn}", "warning")
            continue
        path = os.path.join(tmpdir, fn)
        f.save(path)
        raw = extract_text(path)
        anon = anonymize_text(raw)
        filenames.append(fn)
        texts.append(anon)

    if len(texts) == 0:
        flash("No valid resumes uploaded.", "danger")
        return redirect(url_for("index"))

    df = compute_fit_scores(job_desc, texts, filenames, SKILLS)

    # store df in session-like temp file for download (simple approach)
    csv_bytes = df.to_csv(index=False).encode('utf-8')
    request_id = os.path.basename(tmpdir)
    csv_path = os.path.join(tmpdir, "result.csv")
    with open(csv_path, "wb") as fh:
        fh.write(csv_bytes)

    # render results
    table_html = df.to_html(classes="table table-striped", index=False, justify="left")
    return render_template("index.html", results_table=table_html, download_path=csv_path)

@app.route("/download")
def download():
    csv_path = request.args.get("path")
    if not csv_path or not os.path.exists(csv_path):
        flash("CSV not available or expired.", "danger")
        return redirect(url_for("index"))
    # send file
    return send_file(csv_path, as_attachment=True, download_name="ranked_resumes.csv")

if __name__ == "__main__":
    # ensure templates folder exists with index.html (see template below)
    app.run(debug=True)
