"""Train PERMA models with user-held-out selection and untouched test reporting."""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from config import TRAINING_DATA_DIR,COMMON_MODELS_DIR,RANDOM_STATE
from perma.model import TARGETS,train,save,prepare
from perma.features import PermaFeatureBuilder
def split_by_user(df):
    b=df.user_id.astype(str).map(lambda u:hashlib.sha256(f"{RANDOM_STATE}:{u}".encode()).digest()[0]%100); return df[b<70].copy(),df[(b>=70)&(b<85)].copy(),df[b>=85].copy()
def score(y,p):
    within_half = np.abs(y - p) <= 0.5
    return {
        "mae": float(mean_absolute_error(y,p)),
        "rmse": float(mean_squared_error(y,p)**.5),
        "r2": float(r2_score(y,p)),
        "per_dimension_mae": dict(zip(TARGETS, mean_absolute_error(y,p,multioutput="raw_values").tolist())),
        "per_dimension_rmse": dict(zip(TARGETS, np.sqrt(mean_squared_error(y,p,multioutput="raw_values")).tolist())),
        "per_dimension_r2": dict(zip(TARGETS, r2_score(y,p,multioutput="raw_values").tolist())),
        "per_dimension_within_half_point": dict(zip(TARGETS, within_half.mean(axis=0).tolist())),
    }
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",default=str(TRAINING_DATA_DIR/"perma_training.csv")); ap.add_argument("--out",default=str(COMMON_MODELS_DIR/"perma_common.joblib")); args=ap.parse_args()
    df=pd.read_csv(args.data); PermaFeatureBuilder.validate_frame(df,require_targets=True)
    if "user_id" not in df:raise ValueError("PERMA training data needs user_id for leakage-safe split")
    tr,va,te=split_by_user(df); print(f"Rows={len(df)}, users={df.user_id.nunique()}; train={len(tr)}, validation={len(va)}, test={len(te)}")
    yv=va[TARGETS].to_numpy(float); yt=te[TARGETS].to_numpy(float); base=score(yv,np.tile(tr[TARGETS].mean().to_numpy(float),(len(va),1))); print("mean baseline validation",base)
    candidates={}
    for kind in ("ridge","lightgbm"):
        model=train(tr,kind); candidates[kind]=score(yv,model.predict(prepare(va))); print(kind,"validation",candidates[kind])
    winner=min(candidates,key=lambda k:candidates[k]["mae"]); print("Selected on validation MAE:",winner)
    final=train(pd.concat([tr,va],ignore_index=True),winner); test=score(yt,final.predict(prepare(te))); print("final test",test)
    fit_rows = pd.concat([tr, va], ignore_index=True)
    test_baseline = score(yt, np.tile(fit_rows[TARGETS].mean().to_numpy(float), (len(te), 1)))
    bundled = Path(args.data).resolve() == (TRAINING_DATA_DIR / "perma_training.csv").resolve()
    sources = sorted(df["data_source"].dropna().astype(str).unique()) if "data_source" in df else []
    source = sources[0] if len(sources) == 1 else (sources or ("synthetic_bootstrap" if bundled else "unspecified"))
    meta={"model_name":winner,"model_version":"perma-v2","source_data":source,"training_rows":len(tr)+len(va),"validation_metrics":candidates[winner],"test_metrics":test,"test_mean_baseline":test_baseline,"feature_schema":list(prepare(df.head(1)).columns)}
    save(final,Path(args.out),meta); Path(args.out).with_suffix(".metrics.json").write_text(json.dumps(meta,indent=2),encoding="utf-8"); print("Saved",args.out)
if __name__=="__main__":main()
