# KnowGap v6 — fixed 40 + optional 5 test

## Test logic
- Main stage: exactly 40 questions, 10 for each of Grammar, Vocabulary, Reading and Functional English.
- Each domain's 10 questions are sampled across its four subtopic groups.
- If a domain scores 8/10 or 9/10, the app may offer exactly five additional questions for one selected domain only.
- Domains scoring 7/10 or below are reported directly; a perfect 10/10 does not trigger extra questions.
- Maximum test length: 45 questions.
- The four domain scores always show the main 10-question result. If extra questions were asked, the selected domain also shows the 5-question clarification score.
- Random Forest analyzes every subtopic and returns a model-estimated gap probability. The ML window displays all subtopics, including lower probabilities; recommendations highlight the strongest signals.

## Run on Windows
```powershell
python -m pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000

On first launch, `app.py` automatically trains a model using the locally installed scikit-learn version and creates `ml/subtopic_random_forest.pkl`. No prebuilt pickle file is required.

## Important research limitation
Training labels and evaluation data are synthetic. The probabilities are model estimates from a simulation, not validated probabilities for real learners. A real pilot study is needed before claiming diagnostic accuracy.


## Deploy to Render
1. Upload the contents of this archive to your GitHub repository.
2. In Render, create a **Web Service** connected to that repository.
3. Set **Root Directory** to `KnowGap_web_v2` (the folder containing `app.py`).
4. Set Build Command to `pip install -r requirements.txt`.
5. Set Start Command to `gunicorn app:app --workers 2 --threads 4 --bind 0.0.0.0:$PORT`.
6. For persistence across deploys/restarts, attach a Render Persistent Disk mounted at `/var/data` and add environment variable `KNOWGAP_DB_PATH=/var/data/knowgap.sqlite3`.

Active test sessions are now stored in SQLite rather than process memory, so they are shared between Gunicorn workers. They expire after 12 hours. The database is initialized automatically when Gunicorn imports the app. Without a Persistent Disk, SQLite data may be lost when Render replaces the instance.
