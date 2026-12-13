"""Generate a synthetic learner dataset and train the KnowGap Random Forest.
The target is simulated latent mastery below a threshold; it is not validated clinical/educational truth.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"; MODEL_DIR=ROOT/"ml"; MODEL_PATH=MODEL_DIR/"subtopic_random_forest.pkl"
FEATURES=["n_answered","n_correct","accuracy","a1_accuracy","b1_accuracy","b2_accuracy",
          "mean_difficulty","accuracy_low_high_gap","error_rate_high","difficulty_weighted_accuracy"]

def train_model():
    DATA.mkdir(exist_ok=True); MODEL_DIR.mkdir(exist_ok=True)
    rng=np.random.default_rng(20261212); learners=8000; rows=[]
    for learner in range(learners):
        general=rng.beta(4.0,2.1)
        # 16 separate latent subtopic masteries; profiles may be uneven.
        mastery=np.clip(.45*general+.55*rng.beta(2.2,2.2,16),.04,.99)
        for skill_id in range(16):
            n=int(rng.integers(2,9))
            levels=rng.choice([0,1,2],size=n,p=[.32,.38,.30])
            difficulty=np.array([.18,.43,.70])[levels]
            p_correct=np.clip(mastery[skill_id]+.22-difficulty,.04,.98)
            y=rng.binomial(1,p_correct)
            acc=float(y.mean()); by=[]
            for level in range(3):
                mask=levels==level; by.append(float(y[mask].mean()) if mask.any() else acc)
            weights=1+levels*.35
            rows.append({"learner_id":learner,"skill_id":skill_id,
              "target_gap":int(mastery[skill_id]<.56),"n_answered":n,"n_correct":int(y.sum()),
              "accuracy":acc,"a1_accuracy":by[0],"b1_accuracy":by[1],"b2_accuracy":by[2],
              "mean_difficulty":float(levels.mean()/2),"accuracy_low_high_gap":by[0]-by[2],
              "error_rate_high":1-by[2],"difficulty_weighted_accuracy":float(np.average(y,weights=weights))})
    df=pd.DataFrame(rows)
    split=GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42)
    tr,te=next(split.split(df[FEATURES],df.target_gap,groups=df.learner_id))
    train,test=df.iloc[tr],df.iloc[te]
    model=RandomForestClassifier(n_estimators=260,max_depth=12,min_samples_leaf=10,
      class_weight="balanced_subsample",random_state=42,n_jobs=-1)
    model.fit(train[FEATURES],train.target_gap)
    prob=model.predict_proba(test[FEATURES])[:,list(model.classes_).index(1)]
    pred=(prob>=.5).astype(int); baseline=(test.accuracy<=.60).astype(int)
    metrics={}
    for name,predicted in [("Random Forest",pred),("Simple accuracy threshold",baseline)]:
        metrics[name]={"accuracy":round(float(accuracy_score(test.target_gap,predicted)),4),
          "precision":round(float(precision_score(test.target_gap,predicted,zero_division=0)),4),
          "recall":round(float(recall_score(test.target_gap,predicted,zero_division=0)),4),
          "f1":round(float(f1_score(test.target_gap,predicted,zero_division=0)),4)}
    metrics["Random Forest"]["roc_auc"]=round(float(roc_auc_score(test.target_gap,prob)),4)
    metrics["experiment"]={"synthetic_learners":learners,"observations":len(df),
      "train_learners":int(train.learner_id.nunique()),"test_learners":int(test.learner_id.nunique()),
      "features":FEATURES,"split":"GroupShuffleSplit by learner; no learner in both sets",
      "target":"simulated latent subtopic mastery below 0.56",
      "warning":"Synthetic simulation only; does not establish accuracy on real English learners."}
    joblib.dump({"model":model,"features":FEATURES,"version":"KnowGap-v6-topic-profile",
      "sklearn_version":sklearn.__version__},MODEL_PATH)
    (DATA/"synthetic_metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
    df.sample(min(12000,len(df)),random_state=42).to_csv(DATA/"synthetic_training_sample.csv",index=False,encoding="utf-8-sig")
    print(json.dumps(metrics,ensure_ascii=False,indent=2))
    print("Модель сохранена:",MODEL_PATH)
    return metrics

if __name__=="__main__": train_model()
