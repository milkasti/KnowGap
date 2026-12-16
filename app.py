from pathlib import Path
import json
import random
import sqlite3
import uuid

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
QUESTIONS_PATH = DATA_DIR / "questions.csv"
SYNTHETIC_DATA_PATH = DATA_DIR / "synthetic_model_dataset.csv"
MODEL_PATH = BASE_DIR / "ml" / "random_forest_local.pkl"
DB_PATH = BASE_DIR / "knowgap.sqlite3"

app = Flask(__name__)
questions_df = pd.read_csv(QUESTIONS_PATH).fillna("")
TOPICS = ["Grammar", "Vocabulary", "Reading", "Functional English"]
LEVEL_COUNTS = {"A1-A2": 3, "B1-B1+": 4, "B2-C1": 3}
FEATURES = [
    "total_questions", "correct_total", "accuracy",
    "a1_correct", "a1_answered", "a1_accuracy",
    "b1_correct", "b1_answered", "b1_accuracy",
    "b2_correct", "b2_answered", "b2_accuracy",
    "overall_accuracy", "overall_correct"
]
LEVEL_FEATURES = {
    "A1-A2": ("a1_correct", "a1_answered", "a1_accuracy"),
    "B1-B1+": ("b1_correct", "b1_answered", "b1_accuracy"),
    "B2-C1": ("b2_correct", "b2_answered", "b2_accuracy"),
}


def load_or_train_model():
    """Use a model trained with the same 40-question sampling design as the live test."""
    if MODEL_PATH.exists():
        try:
            bundle = joblib.load(MODEL_PATH)
            if bundle.get("feature_columns") == FEATURES and bundle.get("training_data", "").startswith("synthetic stratified 40-question"):
                return bundle["model"]
        except Exception:
            pass
    data = pd.read_csv(SYNTHETIC_DATA_PATH)
    model = RandomForestClassifier(
        n_estimators=120, max_depth=9, min_samples_leaf=8,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    model.fit(data[FEATURES].fillna(0), data["target_gap"].astype(int))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "feature_columns": FEATURES,
        "training_data": "synthetic stratified 40-question attempts",
        "random_state": 42,
    }, MODEL_PATH)
    return model


model = load_or_train_model()


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS attempts (
            attempt_id TEXT PRIMARY KEY,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            total_questions INTEGER NOT NULL,
            correct_answers INTEGER NOT NULL,
            percentage REAL NOT NULL,
            estimated_level TEXT NOT NULL
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS responses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            attempt_id TEXT NOT NULL,
            question_id TEXT NOT NULL,
            selected_option TEXT,
            is_correct INTEGER NOT NULL,
            FOREIGN KEY(attempt_id) REFERENCES attempts(attempt_id)
        )""")
        # Active test state is stored in SQLite rather than process memory.
        # This allows a test started by one Gunicorn worker to be submitted
        # to another worker on the same Render instance.
        conn.execute("""CREATE TABLE IF NOT EXISTS active_tests (
            test_id TEXT PRIMARY KEY,
            answers_json TEXT NOT NULL,
            meta_json TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_active_tests_created_at ON active_tests(created_at)")


# Render commonly imports the Flask app through Gunicorn, so database
# initialization must happen at import time, not only inside __main__.
init_db()


def choose_questions():
    """Pick 10 per topic with a fixed 3/4/3 level mix; avoid repeating last full set."""
    rng = random.SystemRandom()
    chosen = []
    for topic in TOPICS:
        pool = questions_df[questions_df.topic == topic]
        for level, count in LEVEL_COUNTS.items():
            candidates = pool[pool.level == level].to_dict("records")
            if len(candidates) < count:
                raise RuntimeError(f"Недостаточно вопросов: {topic}, {level}")
            chosen.extend(rng.sample(candidates, count))
    rng.shuffle(chosen)

    current_ids = {str(q["id"]) for q in chosen}
    # Retry a few times if the exact same 40-question set was used most recently.
    with get_db() as conn:
        last = conn.execute("""SELECT question_id FROM responses
            WHERE attempt_id=(SELECT attempt_id FROM attempts ORDER BY created_at DESC LIMIT 1)""").fetchall()
    if last and current_ids == {r["question_id"] for r in last}:
        return choose_questions()

    public_questions = []
    for q in chosen:
        options = [
            {"value": "A", "label": str(q["option_A"])},
            {"value": "B", "label": str(q["option_B"])},
            {"value": "C", "label": str(q["option_C"])},
            {"value": "D", "label": str(q["option_D"])},
        ]
        rng.shuffle(options)
        # Correct option is translated to its newly shuffled display key.
        original_correct = str(q["correct_option"]).upper()
        original_labels = {"A": str(q["option_A"]), "B": str(q["option_B"]), "C": str(q["option_C"]), "D": str(q["option_D"])}
        correct_label = original_labels[original_correct]
        correct_display = next(o["value"] for o in options if o["label"] == correct_label)
        public_questions.append({
            "id": str(q["id"]), "level": str(q["level"]), "topic": str(q["topic"]),
            "question": str(q["question"]), "options": options,
            # Keep metadata server-side for personalized recommendations.
            "_subtopic": str(q.get("recommendation_topic", q.get("subtopic", ""))).strip(),
            "_skill": str(q.get("skill", "")).strip(),
            "_correct_display": correct_display,
        })
    return public_questions


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/questions")
def api_questions():
    selected = choose_questions()
    # Keep answer keys server-side and persist the session in SQLite.
    # Do not keep active test state in app.config: Gunicorn workers do not
    # share Python memory, which caused "session not found" on deployment.
    test_id = str(uuid.uuid4())
    answer_key = {q["id"]: q["_correct_display"] for q in selected}
    question_meta = {q["id"]: {
        "topic": q["topic"], "level": q["level"],
        "subtopic": q.get("_subtopic", ""), "skill": q.get("_skill", "")
    } for q in selected}
    with get_db() as conn:
        # Remove stale unfinished tests after 12 hours.
        conn.execute("DELETE FROM active_tests WHERE created_at < datetime('now', '-12 hours')")
        conn.execute(
            "INSERT INTO active_tests(test_id, answers_json, meta_json) VALUES (?, ?, ?)",
            (test_id, json.dumps(answer_key), json.dumps(question_meta))
        )
    response = [{k: v for k, v in q.items() if not k.startswith("_")} for q in selected]
    return jsonify({"test_id": test_id, "questions": response})



@app.route("/api/submit", methods=["POST"])
def api_submit():
    payload = request.get_json(silent=True) or {}
    test_id = str(payload.get("test_id", ""))
    answers = payload.get("answers", {})
    if not isinstance(answers, dict):
        return jsonify({"error": "Некорректный формат ответов."}), 400
    with get_db() as conn:
        saved_test = conn.execute(
            "SELECT answers_json, meta_json FROM active_tests WHERE test_id = ? AND created_at >= datetime('now', '-12 hours')",
            (test_id,)
        ).fetchone()
    if not saved_test:
        return jsonify({"error": "Сессия тестирования не найдена или истекла. Начните тест заново."}), 400
    answer_key = json.loads(saved_test["answers_json"])
    meta = json.loads(saved_test["meta_json"])
    if set(answers) != set(answer_key):
        return jsonify({"error": "Ответьте на все 40 вопросов."}), 400
    if any(str(v).upper() not in {"A", "B", "C", "D"} for v in answers.values()):
        return jsonify({"error": "Некорректный вариант ответа."}), 400

    normalized = {str(k): str(v).upper() for k, v in answers.items()}
    correct_by_topic = {topic: 0 for topic in TOPICS}
    subtopic_stats = {}
    count_by_topic = {topic: 0 for topic in TOPICS}
    correct_by_level = {topic: {lvl: 0 for lvl in LEVEL_COUNTS} for topic in TOPICS}
    count_by_level = {topic: {lvl: 0 for lvl in LEVEL_COUNTS} for topic in TOPICS}
    for qid, ans in normalized.items():
        topic, level = meta[qid]["topic"], meta[qid]["level"]
        count_by_topic[topic] += 1
        count_by_level[topic][level] += 1
        ok = int(ans == answer_key[qid])
        correct_by_topic[topic] += ok
        correct_by_level[topic][level] += ok
        subtopic = str(meta[qid].get("subtopic", "")).strip()
        if subtopic:
            key = (topic, subtopic)
            if key not in subtopic_stats:
                subtopic_stats[key] = {"topic": topic, "subtopic": subtopic, "answered": 0, "correct": 0, "wrong": 0}
            subtopic_stats[key]["answered"] += 1
            subtopic_stats[key]["correct"] += ok
            subtopic_stats[key]["wrong"] += 1 - ok

    total_correct = sum(correct_by_topic.values())
    overall_accuracy = total_correct / 40
    topic_results = []
    for topic in TOPICS:
        correct = correct_by_topic[topic]
        row = {"total_questions": 10, "correct_total": correct, "accuracy": correct / 10,
               "overall_accuracy": overall_accuracy, "overall_correct": total_correct}
        for level, (correct_key, count_key, accuracy_key) in LEVEL_FEATURES.items():
            n = count_by_level[topic][level]
            c = correct_by_level[topic][level]
            row[correct_key] = c
            row[count_key] = n
            row[accuracy_key] = c / n if n else 0
        X = pd.DataFrame([[row[c] for c in FEATURES]], columns=FEATURES)
        gap_probability = float(model.predict_proba(X)[0][list(model.classes_).index(1)])
        accuracy = correct / 10
        # Blend model probability with a modest evidence-based accuracy signal.
        blended = .75 * gap_probability + .25 * (1 - accuracy)
        # User-facing study recommendations are grounded in the observed test score.
        # The model remains an additional signal, not a gate that can hide low scores.
        if accuracy < .60:
            status = "Тему рекомендуется повторить в первую очередь"
        elif accuracy < .70:
            status = "Есть пробелы — стоит повторить тему"
        elif accuracy < .85:
            status = "Полезно дополнительно закрепить тему"
        else:
            status = "Хороший результат — продолжай практиковаться"
        confidence = "выше средней" if abs(blended - .5) >= .25 else "умеренная"
        topic_results.append({
            "topic": topic, "answered": 10, "correct": correct,
            "accuracy": round(accuracy * 100),
            "gap_probability": round(blended * 100),
            "has_gap": accuracy < .70,
            "review_priority": ("high" if accuracy < .60 else "medium" if accuracy < .70 else "practice" if accuracy < .85 else "none"),
            "status": status, "confidence": confidence,
        })

    # Level estimate is a rough in-app indicator, not an official CEFR assessment.
    rates = {lvl: sum(correct_by_level[t][lvl] for t in TOPICS) / (sum(count_by_level[t][lvl] for t in TOPICS)) for lvl in LEVEL_COUNTS}
    if rates["B2-C1"] >= .70 and rates["B1-B1+"] >= .70:
        estimated_level = "B2–C1"
    elif rates["B1-B1+"] >= .60 and rates["A1-A2"] >= .60:
        estimated_level = "B1–B1+"
    else:
        estimated_level = "A1–A2"

    # Recommend concrete skills directly from the subtopics of incorrectly answered items.
    # This is transparent rule-based feedback; Random Forest remains the topic-level predictor.
    recommendations = []
    for item in subtopic_stats.values():
        if item["wrong"] > 0:
            recommendations.append({
                "topic": item["topic"],
                "subtopic": item["subtopic"],
                "wrong": item["wrong"],
                "answered": item["answered"],
                "message": f"{item['topic']} — {item['subtopic']}"
            })
    recommendations.sort(key=lambda x: (-x["wrong"], -x["answered"], x["topic"], x["subtopic"]))
    recommendations = recommendations[:5]
    # Safety fallback: low topic scores must never be presented as an excellent result
    # merely because a question's subtopic metadata is missing.
    if not recommendations:
        for topic in TOPICS:
            if count_by_topic[topic] and correct_by_topic[topic] / count_by_topic[topic] < .85:
                recommendations.append({
                    "topic": topic,
                    "subtopic": "Повтори задания по этому направлению",
                    "wrong": count_by_topic[topic] - correct_by_topic[topic],
                    "answered": count_by_topic[topic],
                    "message": f"{topic} — Повтори задания по этому направлению"
                })
        recommendations = recommendations[:5]

    attempt_id = str(uuid.uuid4())
    with get_db() as conn:
        conn.execute("INSERT INTO attempts(attempt_id,total_questions,correct_answers,percentage,estimated_level) VALUES(?,?,?,?,?)",
                     (attempt_id, 40, total_correct, overall_accuracy * 100, estimated_level))
        for qid, ans in normalized.items():
            conn.execute("INSERT INTO responses(attempt_id,question_id,selected_option,is_correct) VALUES(?,?,?,?)",
                         (attempt_id, qid, ans, int(ans == answer_key[qid])))

    # Delete the active session only after the result has been calculated
    # and saved successfully. Invalid submissions remain retryable.
    with get_db() as conn:
        conn.execute("DELETE FROM active_tests WHERE test_id = ?", (test_id,))
    gaps = [x["topic"] for x in topic_results if x["has_gap"]]
    review_topics = [x["topic"] for x in topic_results if x["accuracy"] < 85]
    return jsonify({
        "attempt_id": attempt_id, "total": 40, "correct": total_correct,
        "percentage": round(overall_accuracy * 100), "estimated_level": estimated_level,
        "topics": topic_results, "gap_topics": gaps, "review_topics": review_topics,
        "recommendations": recommendations,
        "note": "Предварительная учебная оценка. Random Forest обучен на синтетических данных, сформированных под формат теста из 40 вопросов. Метрики синтетического эксперимента не подтверждают точность на реальных пользователях; оценка уровня не является сертификатом CEFR."
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok", "questions": len(questions_df), "questions_per_test": 40,
                    "topics": {topic: int((questions_df.topic == topic).sum()) for topic in TOPICS},
                    "model": "RandomForest / synthetic 40-question design"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
