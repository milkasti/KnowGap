from pathlib import Path
import json, os, random, sqlite3, uuid
import joblib, numpy as np, pandas as pd, sklearn
from flask import Flask, jsonify, render_template, request

BASE=Path(__file__).resolve().parent
DATA=BASE/"data"; MODEL_DIR=BASE/"ml"; MODEL_PATH=MODEL_DIR/"subtopic_random_forest.pkl"
QUESTIONS=pd.read_csv(DATA/"questions.csv").fillna("")
TOPICS=["Grammar","Vocabulary","Reading","Functional English"]
SKILLS={t:sorted(QUESTIONS.loc[QUESTIONS.topic==t,"skill_group"].unique().tolist()) for t in TOPICS}
DB=Path(os.environ.get("KNOWGAP_DB_PATH", str(BASE/"knowgap.sqlite3")))
app=Flask(__name__)

def db_conn():
    DB.parent.mkdir(parents=True, exist_ok=True)
    c=sqlite3.connect(DB, timeout=30); c.row_factory=sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    return c

def init_db():
    with db_conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS attempts(
        attempt_id TEXT PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        total_questions INTEGER NOT NULL, correct_answers INTEGER NOT NULL,
        percentage REAL NOT NULL, estimated_level TEXT NOT NULL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS responses(
        id INTEGER PRIMARY KEY AUTOINCREMENT, attempt_id TEXT NOT NULL,
        question_id TEXT NOT NULL, selected_option TEXT, is_correct INTEGER NOT NULL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS active_tests(
        test_id TEXT PRIMARY KEY, test_data TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        c.execute("DELETE FROM active_tests WHERE updated_at < datetime('now', '-12 hours')")

def save_active_test(test_id, test):
    payload=json.dumps(test, ensure_ascii=False)
    with db_conn() as c:
        c.execute("""INSERT INTO active_tests(test_id,test_data) VALUES(?,?)
        ON CONFLICT(test_id) DO UPDATE SET test_data=excluded.test_data, updated_at=CURRENT_TIMESTAMP""",
        (test_id,payload))

def get_active_test(test_id):
    with db_conn() as c:
        row=c.execute("SELECT test_data FROM active_tests WHERE test_id=? AND updated_at >= datetime('now', '-12 hours')", (test_id,)).fetchone()
    return json.loads(row["test_data"]) if row else None

def delete_active_test(test_id):
    with db_conn() as c:
        c.execute("DELETE FROM active_tests WHERE test_id=?", (test_id,))

# Initialize the database when imported by Gunicorn as well as when run directly.
init_db()

def load_model():
    MODEL_DIR.mkdir(exist_ok=True)
    bundle=None
    if MODEL_PATH.exists():
        try:
            candidate=joblib.load(MODEL_PATH)
            if candidate.get("version")=="KnowGap-v6-topic-profile" and candidate.get("sklearn_version")==sklearn.__version__:
                bundle=candidate
        except Exception as e:
            print("Старая модель несовместима, обучаю заново:",e)
    if bundle is None:
        print("Первый запуск: обучаю ML-модель для scikit-learn",sklearn.__version__)
        from train_model import train_model
        train_model()
        bundle=joblib.load(MODEL_PATH)
    return bundle

BUNDLE=load_model(); MODEL=BUNDLE["model"]; FEATURES=BUNDLE["features"]

def sample(topic,n,exclude=None,skill=None):
    exclude=set(str(x) for x in (exclude or []))
    pool=QUESTIONS[QUESTIONS.topic==topic]
    if skill is not None: pool=pool[pool.skill_group==skill]
    pool=pool[~pool.id.astype(str).isin(exclude)]
    rows=pool.to_dict("records")
    if len(rows)<n: raise RuntimeError(f"Недостаточно вопросов: {topic}/{skill or 'all'}")
    return random.SystemRandom().sample(rows,n)

def public_q(row):
    labels={k:str(row["option_"+k]) for k in "ABCD"}
    opts=[{"value":k,"label":v} for k,v in labels.items()]
    random.SystemRandom().shuffle(opts)
    correct_label=labels[str(row["correct_option"]).upper()]
    correct_display=next(o["value"] for o in opts if o["label"]==correct_label)
    return {"id":str(row["id"]),"level":str(row["level"]),"topic":str(row["topic"]),
      "subtopic":str(row["skill_group"]),"question":str(row["question"]),"options":opts,
      "_correct":correct_display,"_meta":{"topic":str(row["topic"]),"subtopic":str(row["skill_group"]),"level":str(row["level"])}}

def initial_questions():
    chosen=[]
    for topic in TOPICS:
        quotas=[3,3,2,2]; random.SystemRandom().shuffle(quotas)
        for skill,n in zip(SKILLS[topic],quotas): chosen.extend(sample(topic,n,skill=skill))
    random.SystemRandom().shuffle(chosen)
    return [public_q(r) for r in chosen]

def grade(test,answers,ids,extra=False):
    for qid in ids:
        test["graded"].append({**test["meta"][qid],"correct":int(str(answers[qid]).upper()==test["key"][qid]),
          "question_id":qid,"extra":extra})

def features(items):
    ix={"A1-A2":0,"B1-B1+":1,"B2-C1":2}
    y=np.array([x["correct"] for x in items],dtype=float)
    lv=np.array([ix.get(x["level"],1) for x in items])
    acc=float(y.mean()) if len(y) else 0
    by=[]
    for i in range(3):
        m=lv==i; by.append(float(y[m].mean()) if m.any() else acc)
    return {"n_answered":len(y),"n_correct":int(y.sum()),"accuracy":acc,
      "a1_accuracy":by[0],"b1_accuracy":by[1],"b2_accuracy":by[2],
      "mean_difficulty":float(lv.mean()/2) if len(lv) else .5,
      "accuracy_low_high_gap":by[0]-by[2],
      "error_rate_high":1-by[2],
      "difficulty_weighted_accuracy":float(np.average(y,weights=1+lv*.35)) if len(y) else 0}

def ml_analysis(test):
    out=[]
    for topic in TOPICS:
      for skill in SKILLS[topic]:
        items=[x for x in test["graded"] if x["topic"]==topic and x["subtopic"]==skill]
        if not items: continue
        f=features(items); X=pd.DataFrame([[f[k] for k in FEATURES]],columns=FEATURES)
        p=float(MODEL.predict_proba(X)[0][list(MODEL.classes_).index(1)])
        if p>=.70: status="Выраженный вероятный пробел"; severity="high"
        elif p>=.45: status="Возможная зона затруднений"; severity="medium"
        else: status="Относительно сильная сторона"; severity="low"
        out.append({"topic":topic,"subtopic":skill,"answered":f["n_answered"],"correct":f["n_correct"],
          "accuracy":round(f["accuracy"]*100),"gap_probability":round(p*100),"status":status,"severity":severity})
    return out

def topic_stats(test):
    result=[]
    for topic in TOPICS:
        main=[x for x in test["graded"] if x["topic"]==topic and not x["extra"]]
        extra=[x for x in test["graded"] if x["topic"]==topic and x["extra"]]
        n=len(main); c=sum(x["correct"] for x in main)
        result.append({"topic":topic,"answered":n,"correct":c,"accuracy":round(c/n*100) if n else 0,
          "extra_answered":len(extra),"extra_correct":sum(x["correct"] for x in extra)})
    return result

def select_extra_topic(test,ml):
    candidates=[x for x in topic_stats(test) if x["answered"]==10 and x["correct"] in (8,9)]
    if not candidates: return None
    ranked=[]
    for t in candidates:
        ps=[x["gap_probability"] for x in ml if x["topic"]==t["topic"]]
        ranked.append((max(ps or [0]),10-t["correct"],t["topic"]))
    return sorted(ranked,reverse=True)[0][2]

def extra_questions(test,topic,ml):
    used=[x["question_id"] for x in test["graded"]]
    groups=sorted([x for x in ml if x["topic"]==topic],key=lambda x:(x["gap_probability"],-x["accuracy"]),reverse=True)
    chosen=[]
    for g in groups:
        if len(chosen)>=5: break
        remaining=5-len(chosen)
        available=QUESTIONS[(QUESTIONS.topic==topic)&(QUESTIONS.skill_group==g["subtopic"])&(~QUESTIONS.id.astype(str).isin(set(used+[q["id"] for q in chosen])))]
        take=min(remaining,len(available))
        if take: chosen.extend(random.SystemRandom().sample(available.to_dict("records"),take))
    if len(chosen)<5:
        chosen.extend(sample(topic,5-len(chosen),exclude=used+[q["id"] for q in chosen]))
    return [public_q(r) for r in chosen]

def final_result(test):
    ml=ml_analysis(test); topics=topic_stats(test)
    total=len(test["graded"]); correct=sum(x["correct"] for x in test["graded"])
    pct=round(correct/total*100) if total else 0
    initial=[x for x in test["graded"] if not x["extra"]]
    initial_pct=sum(x["correct"] for x in initial)/len(initial)
    level="B2–C1" if initial_pct>=.82 else "B1–B1+" if initial_pct>=.60 else "A1–A2"
    ml_sorted=sorted(ml,key=lambda x:x["gap_probability"],reverse=True)
    recommendations=[x for x in ml_sorted if x["severity"] in ("high","medium")]
    attempt=str(uuid.uuid4())
    with db_conn() as c:
      c.execute("INSERT INTO attempts(attempt_id,total_questions,correct_answers,percentage,estimated_level) VALUES(?,?,?,?,?)",
        (attempt,total,correct,pct,level))
      for x in test["graded"]:
        c.execute("INSERT INTO responses(attempt_id,question_id,selected_option,is_correct) VALUES(?,?,?,?)",
          (attempt,x["question_id"],"",x["correct"]))
    return {"attempt_id":attempt,"total":total,"correct":correct,"percentage":pct,"estimated_level":level,
      "topics":topics,"skills":ml,"ml_findings":ml_sorted,"recommendations":recommendations,
      "followup_topic":test.get("extra_topic"),"followup_total":len(test.get("extra_ids",[])),
      "note":"Проценты по четырём направлениям — фактические ответы. Проценты в окне ML — оценённая Random Forest вероятность пробела по подтеме. Модель обучена на синтетической симуляции; точность на реальных учащихся требует отдельной проверки."}

@app.route("/")
def index(): return render_template("index.html")

@app.route("/api/questions")
def api_questions():
    qs=initial_questions(); tid=str(uuid.uuid4())
    test={"key":{q["id"]:q["_correct"] for q in qs},"meta":{q["id"]:q["_meta"] for q in qs},
      "graded":[],"initial_ids":[q["id"] for q in qs],"extra_ids":[],"stage":"initial","extra_topic":None}
    save_active_test(tid, test)
    return jsonify({"test_id":tid,"questions":[{k:v for k,v in q.items() if not k.startswith("_")} for q in qs],"total":40,"stage":"initial"})

@app.route("/api/submit",methods=["POST"])
def api_submit():
    p=request.get_json(silent=True) or {}; tid=str(p.get("test_id","")); test=get_active_test(tid); answers=p.get("answers",{})
    if not test or test["stage"]!="initial" or not isinstance(answers,dict): return jsonify({"error":"Сессия не найдена. Начните тест заново."}),400
    if set(answers)!=set(test["initial_ids"]): return jsonify({"error":"Ответьте на все 40 вопросов."}),400
    grade(test,answers,test["initial_ids"])
    ml=ml_analysis(test); topic=select_extra_topic(test,ml)
    if topic is None:
        result=final_result(test)
        delete_active_test(tid)
        return jsonify({"followup_required":False,"result":result})
    qs=extra_questions(test,topic,ml)
    for q in qs: test["key"][q["id"]]=q["_correct"]; test["meta"][q["id"]]=q["_meta"]
    test["extra_ids"]=[q["id"] for q in qs]; test["extra_topic"]=topic; test["stage"]="extra"
    save_active_test(tid, test)
    return jsonify({"followup_required":True,"topic":topic,"questions":[{k:v for k,v in q.items() if not k.startswith("_")} for q in qs],"total":5})

@app.route("/api/complete",methods=["POST"])
def api_complete():
    p=request.get_json(silent=True) or {}; tid=str(p.get("test_id","")); test=get_active_test(tid); answers=p.get("answers",{})
    if not test or test["stage"]!="extra" or not isinstance(answers,dict): return jsonify({"error":"Сессия дополнительной проверки не найдена."}),400
    if set(answers)!=set(test["extra_ids"]): return jsonify({"error":"Ответьте на все 5 дополнительных вопросов."}),400
    grade(test,answers,test["extra_ids"],extra=True)
    result=final_result(test); delete_active_test(tid)
    return jsonify(result)

@app.route("/health")
def health():
    return jsonify({"status":"ok","questions_in_bank":len(QUESTIONS),"questions_first_stage":40,"max_questions":45,"sklearn_version":sklearn.__version__})

if __name__=="__main__":
    init_db(); app.run(debug=False)
