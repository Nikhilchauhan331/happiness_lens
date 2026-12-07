"""Train a leakage-safe common Activity model on synthetic bootstrap data.

Users are deterministically partitioned (70/15/15); no user appears in more
than one split. Validation chooses the model; test is reported once.
"""
from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix, f1_score)
from activity.model import ACTIVITY_TARGET, train, save, _clean
from activity.features import ActivityFeatureBuilder
from config import TRAINING_DATA_DIR, COMMON_MODELS_DIR, RANDOM_STATE

def split_by_user(df):
    bucket=df.user_id.astype(str).map(lambda u: hashlib.sha256(f"{RANDOM_STATE}:{u}".encode()).digest()[0]%100)
    return df[bucket<70].copy(),df[(bucket>=70)&(bucket<85)].copy(),df[bucket>=85].copy()
def metrics(y,pred):
    p,r,f,_=precision_recall_fscore_support(y,pred,average="macro",zero_division=0)
    return {"accuracy":float(accuracy_score(y,pred)),"balanced_accuracy":float(balanced_accuracy_score(y,pred)),"macro_precision":float(p),"macro_recall":float(r),"macro_f1":float(f),"weighted_f1":float(f1_score(y,pred,average="weighted",zero_division=0))}
def report(name,y,pred):
    out=metrics(y,pred); print(name+": "+", ".join(f"{k}={v:.4f}" for k,v in out.items())); print(classification_report(y,pred,zero_division=0)); labels=sorted(set(y)|set(pred)); print("Confusion labels:",labels); print(confusion_matrix(y,pred,labels=labels)); return out


def evaluate(name, model, frame):
    actual = frame[ACTIVITY_TARGET].astype(str).to_numpy()
    x = _clean(frame)
    out = report(name, actual, model.predict(x))
    probabilities = model.predict_proba(x)
    classes = model.named_steps["model"].classes_
    top_k = min(3, len(classes))
    top = classes[np.argsort(-probabilities, axis=1, kind="stable")[:, :top_k]]
    out["top_3_accuracy"] = float((top == actual[:, None]).any(axis=1).mean())
    print(f"{name} top-three accuracy: {out['top_3_accuracy']:.4f}")
    return out


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",default=str(TRAINING_DATA_DIR/"activity_training.csv")); ap.add_argument("--out",default=str(COMMON_MODELS_DIR/"activity_common.joblib")); args=ap.parse_args()
    path=Path(args.data)
    if not path.exists(): raise FileNotFoundError(f"Activity training file not found: {path}")
    df=pd.read_csv(path); ActivityFeatureBuilder.validate_frame(df,require_target=True)
    if "user_id" not in df: raise ValueError("Activity training data needs user_id for leakage-safe split")
    if df.duplicated().any(): print(f"Dropping {int(df.duplicated().sum())} duplicate rows"); df=df.drop_duplicates()
    print(f"Rows={len(df)}, users={df.user_id.nunique()}, classes={df[ACTIVITY_TARGET].nunique()}"); print(df[ACTIVITY_TARGET].value_counts().to_string())
    tr,va,te=split_by_user(df)
    if min(len(tr),len(va),len(te))==0: raise ValueError("User split produced an empty partition")
    print(f"User-held-out split: train={len(tr)}, validation={len(va)}, test={len(te)}")
    majority=tr[ACTIVITY_TARGET].mode().iat[0]
    report("majority baseline",va[ACTIVITY_TARGET],[majority]*len(va))
    candidates={}
    for name,weight in [("lightgbm",None),("lightgbm_balanced","balanced")]:
        model=train(tr,class_weight=weight); candidates[name]=evaluate(name,model,va)
    winner=max(candidates,key=lambda n:candidates[n]["macro_f1"]); print("Selected on validation macro-F1:",winner)
    final=train(pd.concat([tr,va],ignore_index=True),class_weight="balanced" if winner.endswith("balanced") else None)
    test=evaluate("final test",final,te)
    fallback_source = "synthetic_bootstrap" if path.resolve() == (TRAINING_DATA_DIR / "activity_training.csv").resolve() else "unspecified"
    sources = sorted(df["data_source"].dropna().astype(str).unique()) if "data_source" in df else []
    source = sources[0] if len(sources) == 1 else (sources or fallback_source)
    frequent = pd.concat([tr, va])[ACTIVITY_TARGET].value_counts().index[:3]
    test_baseline = {
        "accuracy": float(te[ACTIVITY_TARGET].eq(frequent[0]).mean()),
        "top_3_accuracy": float(te[ACTIVITY_TARGET].isin(frequent).mean()),
    }
    meta={"model_name":winner,"model_version":"activity-v2","source_data":source,"training_rows":len(tr)+len(va),"validation_metrics":candidates[winner],"test_metrics":test,"test_frequency_baseline":test_baseline,"feature_schema":list(ActivityFeatureBuilder.transform(df.head(1)).columns)}
    save(final,Path(args.out),meta); Path(args.out).with_suffix(".metrics.json").write_text(json.dumps(meta,indent=2),encoding="utf-8"); print("Saved",args.out)
if __name__=="__main__": main()
