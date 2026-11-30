"""Real mask evaluation, synchronized inference timing and evidence export."""
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve, roc_auc_score
from .data import load_pair
from .metrics import binary_metrics, macro_summary, group_bootstrap

def evaluate(model,df,root,out,size=256,threshold=.5,bootstrap=1000,seed=42,save_prob=True):
    import tensorflow as tf
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pred_dir=out/"predictions";pred_dir.mkdir(exist_ok=True)
    records=[];probs=[];targets=[]
    @tf.function(reduce_retracing=True)
    def infer(x):return model(x,training=False)
    first_x,_=load_pair(root,df.iloc[0],size)
    for _ in range(5):infer(tf.convert_to_tensor(first_x[None])).numpy()
    for idx,(_,row) in enumerate(df.iterrows()):
        start=time.perf_counter()
        x,gt=load_pair(root,row,size)
        prob=infer(tf.convert_to_tensor(x[None])).numpy()[0,:,:,0]
        if not np.isfinite(prob).all() or prob.min()<0 or prob.max()>1:
            raise ValueError("Invalid probability map.")
        gt=gt[:,:,0].astype(bool);pred=prob>=threshold
        elapsed=(time.perf_counter()-start)*1000
        uid=f"{idx:05d}"
        Image.fromarray((pred*255).astype("uint8")).save(pred_dir/f"{uid}_pred.png")
        Image.fromarray((gt*255).astype("uint8")).save(pred_dir/f"{uid}_gt.png")
        if save_prob:np.save(pred_dir/f"{uid}_prob.npy",prob.astype("float32"))
        records.append(dict(sample_id=uid,dataset=row["dataset"],image=row["image"],mask=row["mask"],
                            group=row["group"],group_source=row["group_source"],preprocess_infer_threshold_ms=elapsed,
                            **binary_metrics(gt,pred)))
        probs.append(prob.astype("float32").ravel());targets.append(gt.astype("uint8").ravel())
    pd.DataFrame(records).to_csv(out/"per_image_metrics.csv",index=False,float_format="%.10g")
    result=macro_summary(records)
    result.update(group_bootstrap(records,bootstrap,seed))
    result["n_test_images"]=len(records);result["n_test_groups"]=len({r["group"] for r in records})
    result["threshold"]=threshold
    result["preprocess_infer_threshold_mean_ms"]=float(np.mean([r["preprocess_infer_threshold_ms"] for r in records]))
    result["preprocess_infer_threshold_fps"]=1000/result["preprocess_infer_threshold_mean_ms"]
    # Pooled-pixel PR/ROC uses continuous probabilities, distinct from macro-mask metrics.
    y=np.concatenate(targets);s=np.concatenate(probs)
    result["pooled_prevalence"]=float(y.mean())
    if len(np.unique(y))==2:
        fpr,tpr,thr=roc_curve(y,s,drop_intermediate=True)
        precision,recall,prthr=precision_recall_curve(y,s,drop_intermediate=True)
        result["pooled_roc_auc"]=float(roc_auc_score(y,s))
        result["pooled_average_precision"]=float(average_precision_score(y,s))
        np.savez_compressed(out/"curves.npz",fpr=fpr,tpr=tpr,roc_threshold=thr,
                            pr_precision=precision,pr_recall=recall,pr_threshold=prthr)
    else:
        result["pooled_roc_auc"]=None;result["pooled_average_precision"]=None
    return result,records

def benchmark(model,df,root,out,size=256,passes=1000,warmup=25):
    """Batch=1 model-only benchmark using real test inputs, synchronized via .numpy()."""
    import tensorflow as tf
    if passes<1 or warmup<0:raise ValueError("Invalid benchmark passes/warmup.")
    samples=[tf.convert_to_tensor(load_pair(root,df.iloc[i],size)[0][None])
             for i in range(min(len(df),8))]
    @tf.function(reduce_retracing=True)
    def forward(x):return model(x,training=False)
    # Exclude tracing and warmup from reported measured samples.
    forward(samples[0]).numpy()
    for i in range(warmup):forward(samples[i%len(samples)]).numpy()
    lat=[]
    for i in range(passes):
        t=time.perf_counter();forward(samples[i%len(samples)]).numpy()
        lat.append((time.perf_counter()-t)*1000)
    pd.DataFrame({"pass":range(1,passes+1),"latency_ms":lat}).to_csv(Path(out)/"latency.csv",index=False)
    return dict(model_only_fps=1000/float(np.mean(lat)),model_only_mean_ms=float(np.mean(lat)),
                model_only_median_ms=float(np.median(lat)),model_only_p95_ms=float(np.percentile(lat,95)),
                benchmark_passes=passes,benchmark_warmup=warmup,
                timing_note="Batch=1 compiled forward pass + host transfer/sync; excludes decoding, resize, threshold and I/O. Measured on recorded device.")
