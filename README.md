# MediTrace AI

**PS-20: Clinical Timeline Reconstruction & Medical Record Conflict Auditor**

A modern Liquid Glass clinical SaaS dashboard built with **Streamlit**, **Google Gemini 2.5 Flash** (structured Pydantic outputs), **SQLite auth**, and **Plotly** benchmarks.

> **Advisory Prototype Only:** Uses fictional/synthetic medical records. Do not upload real Protected Health Information (PHI).

## Features
- **2.6s Animated Splash Screen** with custom SVG MediTrace AI emblem (plays once per session)
- **Authentication Gate** (`Sign In` / `Create Account` via SQLite + salted PBKDF2-SHA256 hashing) + **One-Click Demo Login (For Judges)**
- **3-Step Guided Wizard:** Load Records → Run AI Audit → Review Timeline & Conflicts
- **2 Built-in Fictional Patients** (4 heterogeneous notes each with planted duplicates, conflicts, date paradoxes, and missing/smudged dates)
- **Custom Upload Mode** supporting `.txt` and `.pdf` files (`pypdf` extraction)
- **Smart Fallback Cache** so live judging never breaks if an API key is missing or rate-limited
- **Dynamic Baseline Benchmark** comparing a real `regex_baseline_parser()` against MediTrace AI with interactive Plotly grouped bar chart

## Deploy to Streamlit Community Cloud (Free Live Link)

1. **Create a new GitHub repository** (e.g., `meditrace-ai`).
2. **Upload these files** to the repository (via GitHub's *Add file → Upload files*, or `git push`):
   - `app.py`
   - `requirements.txt`
   - `.gitignore`
   - `README.md`
   - `.streamlit/config.toml`
   *(Do **not** upload `users.db` or any real `.streamlit/secrets.toml`.)*
3. **Deploy on Streamlit Community Cloud:**
   - Visit https://share.streamlit.io and sign in with GitHub.
   - Click **Create app** → choose your repository → branch `main` → Main file path **`app.py`**.
   - *(Optional, for live Gemini AI on custom uploads)* Open **Advanced settings → Secrets** and paste:
     ```toml
     GEMINI_API_KEY = "your-actual-gemini-api-key"
     ```
   - Click **Deploy**. You'll get a permanent public URL like `https://<your-app>.streamlit.app` in ~1–2 minutes!

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
