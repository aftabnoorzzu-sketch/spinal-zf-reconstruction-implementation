"""Recompute verified metrics directly from genuine saved masks or probability maps.

This route can recover the paper's actual values without retraining IF the original
test predictions, exact ground truth, and test manifest are available.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score,roc_auc_score,roc_curve,precision_recall_curve
from spinalzf.data import load_manifest,load_pair,file_sha
from spinalzf.metrics import binary_metrics,macro_summary,group_bootstrap

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",required=True);p.add_argument("--manifest",required=True)
    p.add_argument("--dataset",required=True);p.add_argument("--prediction-root",required=True)
    p.add_argument("--prediction-manifest",required=True,help="CSV with image,prediction (relative paths)")
    p.add_argument("--model-name",required=True)
    p.add_argument("--kind",choices=["mask","probability"],required=True)
    p.add_argument("--size",type=int,default=256);p.add_argument("--threshold",type=float,default=.5)
    p.add_argument("--output",required=True);p.add_argument("--bootstrap",type=int,default=1000)
    p.add_argument("--allow-image-level",action="store_true")
    a=p.parse_args()
    if not 0<a.threshold<1:raise ValueError("Threshold must be between 0 and 1")
    df=load_manifest(a.manifest,a.data_root)
    df=df[(df.dataset==a.dataset)&(df.split=="test")].reset_index(drop=True)
    if df.empty:raise ValueError("No test rows in selected dataset.")
    if "image_level_unverified" in set(df.group_source) and not a.allow_image_level:
        raise ValueError("Explicitly acknowledge image-level split if groups are unverified.")
    csv=pd.read_csv(a.prediction_manifest,dtype=str,keep_default_na=False)
    if not {"image","prediction"}<=set(csv):raise ValueError("Need image,prediction columns")
    if csv.image.duplicated().any() or csv.prediction.duplicated().any():
        raise ValueError("Duplicate images or prediction paths")
    if set(csv.image)!=set(df.image):raise ValueError("Predictions must cover exactly the test images.")
    pmap=dict(zip(csv.image,csv.prediction));root=Path(a.prediction_root).resolve()
    rows=[];scores=[];targets=[]
    for _,row in df.iterrows():
        path=(root/pmap[row.image]).resolve()
        if not path.is_relative_to(root) or not path.is_file():raise ValueError("Missing/invalid prediction: "+str(path))
        _,gt=load_pair(a.data_root,row,a.size)
        gt=gt[...,0].astype(bool)
        if a.kind=="mask":
            with Image.open(path) as im:arr=np.asarray(im.convert("L"))
            if not np.isin(np.unique(arr),[0,1,255]).all():raise ValueError(f"Non-binary mask: {path}")
            pred=arr>0
        else:
            arr=np.asarray(np.load(path,allow_pickle=False),dtype="float32")
            if arr.ndim==3 and arr.shape[-1]==1:arr=arr[...,0]
            if not np.isfinite(arr).all() or arr.min()<0 or arr.max()>1:
                raise ValueError(f"Probability map invalid: {path}")
            pred=arr>=a.threshold
        if gt.shape!=pred.shape:raise ValueError(f"Prediction/ground truth size mismatch {path}: {pred.shape} / {gt.shape}")
        rows.append(dict(image=row.image,mask=row["mask"],group=row.group,group_source=row.group_source,
                         prediction=pmap[row.image],prediction_sha256=file_sha(path),
                         image_sha256=file_sha(Path(a.data_root)/row.image),
                         mask_sha256=file_sha(Path(a.data_root)/row["mask"]),
                         **binary_metrics(gt,pred)))
        if a.kind=="probability":scores.append(arr.ravel());targets.append(gt.astype("uint8").ravel())
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    s=macro_summary(rows);s.update(group_bootstrap(rows,a.bootstrap))
    s.update(dataset=a.dataset,model_name=a.model_name,n_test_images=len(rows),
             n_test_groups=len({r["group"] for r in rows}),kind=a.kind,
             threshold=a.threshold if a.kind=="probability" else None,
             manifest_sha256=file_sha(a.manifest),prediction_manifest_sha256=file_sha(a.prediction_manifest),
             note="Recomputed from user-provided predictions; provenance of the original training run must be independently established. No FPS inferred.")
    if a.kind=="probability":
        y=np.concatenate(targets);sc=np.concatenate(scores)
        s["pooled_prevalence"]=float(y.mean())
        if len(np.unique(y))==2:
            s["pooled_roc_auc"]=float(roc_auc_score(y,sc));s["pooled_average_precision"]=float(average_precision_score(y,sc))
            fpr,tpr,thr=roc_curve(y,sc);pr,re,th=precision_recall_curve(y,sc,drop_intermediate=True)
            np.savez_compressed(out/"curves.npz",fpr=fpr,tpr=tpr,roc_threshold=thr,pr_precision=pr,pr_recall=re,pr_threshold=th)
    pd.DataFrame(rows).to_csv(out/"per_image_metrics.csv",index=False,float_format="%.10g")
    pd.DataFrame([s]).to_csv(out/"summary.csv",index=False,float_format="%.10g")
    (out/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False))
    print("Measured from saved predictions:", {k:s[k] for k in ("dice","iou","recall","precision")})
if __name__=="__main__":main()
