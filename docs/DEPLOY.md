# Deploying SentinelDock (Public Live URL)

FlytBase requires a **live deployed app link** (not a GitHub repo link) that stays up during review with zero login walls.

## Option 1: Streamlit Community Cloud (Recommended — Free, ~3 Minutes)

1. Create a **public GitHub repository** containing everything inside `e:\FlytBase\sentineldock\` (ensure `.venv/` and `__pycache__/` are excluded via `.gitignore`).
   ```bash
   cd e:\FlytBase\sentineldock
   git init
   git add .
   git commit -m "SentinelDock: Two-speed Drone Security Analyst Agent"
   git branch -M main
   git remote add origin https://github.com/<your-username>/sentineldock.git
   git push -u origin main
   ```
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app** → select your repo, branch `main`, main file path `app.py`.
4. *(Optional)* Under **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your-key-here"
   ```
   *(Not required — the app runs completely out of the box with zero API keys using cached/local telemetry-fused analysis, offline CV heuristics, and hybrid SQLite + TF-IDF/ontology retrieval.)*
5. Click **Deploy** and test the resulting `https://<app>.streamlit.app` URL in an **incognito browser window**.

## Option 2: Hugging Face Spaces (Docker — Free Alternative)

1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces) → SDK: **Docker**.
2. Push this folder (including the provided `Dockerfile`). Note: adjust `EXPOSE 8501` / `--server.port=7860` if your Space config uses port `7860`.
3. Test the public Space URL in an incognito window.

## Pre-Submission QA Checklist

- [ ] Deployed URL opens cleanly in **incognito mode** (no auth prompt, fast load)
- [ ] All 3 preloaded scenarios switch cleanly and show rendered HUD images
- [ ] **Frame Index & Search** works in both Hybrid Semantic and Keyword SQL modes
- [ ] **Follow-Up Q&A** returns grounded answers with cited frame previews
- [ ] **Dynamic Input** injects a custom midnight event and raises an alert immediately
- [ ] Report (PDF / Google Doc) shared on Google Drive as **"Anyone with the link can view"**
- [ ] Video walkthrough (5–8 min, **in your own voice**, ~80% demo / ~20% process) shared publicly (Drive / unlisted YouTube / Loom)
