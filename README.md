# KnowGap — public deployment package

Flask application for an English diagnostic test. The app serves a 40-question main test and may offer up to 5 additional questions. The Random Forest model is trained automatically on first startup if the model file is absent.

## Deploy on Render

1. Upload the contents of this folder to a GitHub repository (keep the folder structure).
2. In Render, choose **New → Blueprint** and connect the repository, or create a Web Service with:
   - Runtime: Python
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn app:app --workers 1 --threads 4 --timeout 600 --bind 0.0.0.0:$PORT`
3. The first startup trains the Random Forest model from the included synthetic training generator. This can take several minutes; wait for the service to become Live.
4. Check `/health` after deployment.

## Local run on Windows

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`.

## Notes

- The 33–45 MB prebuilt `.pkl` model is intentionally not included: GitHub's browser uploader has a 25 MB per-file limit. `app.py` detects its absence and trains a compatible model on first startup using `train_model.py`.
- Training data and labels are synthetic. Model probabilities are estimates from that simulation, not validated probabilities for real learners.
- SQLite is stored in `knowgap.sqlite3`. On Render's free service, local filesystem data is ephemeral and may be lost after redeploy/restart. The test flow itself works without preserving attempt history. For durable history, attach persistent storage or migrate to managed PostgreSQL.
