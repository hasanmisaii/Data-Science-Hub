# Data Science Reference & Knowledge Hub

A production-ready static documentation site built with **Material for MkDocs** and configured for automated deployment to **GitHub Pages**.

## What's Inside
- **7 Core Data Science Pillars** (`docs/01-*` through `docs/07-*`) + **Playbooks** (`docs/playbooks/`)
- **5 Dedicated ML Task Cheat Sheets** under `docs/05-statistical-modeling-ml/`:
  - `classification.md`
  - `regression.md`
  - `clustering.md`
  - `dimensionality-reduction.md`
  - `anomaly-detection.md`
- **Deep Learning & Neural Networks Cheat Sheet** under `docs/06-deep-learning-ai/`:
  - `neural-networks.md`
- **6 Runnable Jupyter Notebooks** under `docs/notebooks/` ready for Google Colab or JupyterLite
- **MathJax v3** LaTeX equation rendering, full-text search, dark/light mode, and global tag filtering (`docs/tags.md`)

---

## Option 1: Upload Directly via GitHub Web Interface
1. Create a new **public** repository on GitHub (e.g., `data-science-hub`).
2. Extract `data-science-hub-v2.zip` on your computer so you see the `data-science-hub/` folder.
3. On your empty GitHub repository page, click **uploading an existing file**.
4. Drag and drop **all contents inside** `data-science-hub/` (including `.github`, `docs`, `.gitignore`, `mkdocs.yml`, `README.md`, and `requirements.txt`) into the upload box, then click **Commit changes**.
   > **Important:** Browser drag-and-drop sometimes skips hidden folders starting with a dot (like `.github/`). After committing, check that `.github/workflows/deploy.yml` exists in your repo; if not, click **Add file -> Create new file**, name it `.github/workflows/deploy.yml`, and paste its contents.

## Option 2: Run Locally & Push via Git
```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdocs serve                     # Preview at http://127.0.0.1:8000
```

Push to GitHub:
```bash
git init
git add .
git commit -m "Update Data Science Reference Hub with Neural Networks cheat sheet"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/data-science-hub.git
git push -u origin main
```

## Enable GitHub Pages
1. Open the **Actions** tab in your GitHub repository and wait for **Deploy MkDocs to GitHub Pages** to finish (green checkmark).
2. Go to **Settings** -> **Pages**.
3. Under **Build and deployment**, set **Source** to **Deploy from a branch**, select the **`gh-pages`** branch and **`/ (root)`**, and click **Save**.
4. Your site will be live at `https://<YOUR_USERNAME>.github.io/data-science-hub/`.
