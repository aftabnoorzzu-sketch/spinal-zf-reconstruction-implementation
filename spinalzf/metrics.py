"""Metrics from matching binary masks. One canonical definition for tables and plots."""
from __future__ import annotations
import numpy as np

def binary_metrics(gt, pred):
    gt = np.asarray(gt, dtype=bool)
    pred = np.asarray(pred, dtype=bool)
    if gt.shape != pred.shape:
        raise ValueError(f"Mask shapes differ: {gt.shape}, {pred.shape}")
    tp = int(np.count_nonzero(gt & pred))
    fp = int(np.count_nonzero(~gt & pred))
    fn = int(np.count_nonzero(gt & ~pred))
    tn = int(np.count_nonzero(~gt & ~pred))
    if tp + fp + fn == 0:
        # Both masks empty: all four overlap metrics equal one.
        dice = iou = precision = recall = 1.0
    else:
        # One empty mask: missing/false foreground is penalized.
        precision = tp/(tp+fp) if tp+fp else 0.0
        recall = tp/(tp+fn) if tp+fn else 0.0
        dice = 2*tp/(2*tp+fp+fn)
        iou = tp/(tp+fp+fn)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, dice=dice, iou=iou,
                recall=recall, precision=precision,
                accuracy=(tp+tn)/gt.size)

def harmonic(p, r):
    return 2*p*r/(p+r) if p+r else 0.0

def dice_ceiling(iou):
    return 2*iou/(1+iou)

def pooled_iou(p, r):
    return p*r/(p+r-p*r) if p+r-p*r else 0.0

def macro_bounds(d, j, r, p, tol=1e-10):
    """Return failed necessary constraints for same-image, equally weighted means."""
    failures = []
    if d + tol < j: failures.append("dice_below_iou")
    if d > dice_ceiling(j)+tol: failures.append("dice_above_iou_ceiling")
    if d > harmonic(p,r)+tol: failures.append("dice_above_precision_recall_ceiling")
    if j > min(p,r)+tol: failures.append("iou_above_precision_or_recall")
    if j + tol < max(0,p+r-1): failures.append("iou_below_precision_recall_floor")
    return failures

def rounded_bounds(d,j,r,p, decimals=2):
    """Detect a violation despite nearest rounding of reported means."""
    e = 0.5*10**(-decimals)
    lo=lambda x:max(0,x-e); hi=lambda x:min(1,x+e)
    failed=[]
    # Monotonic rounding preserves inequalities.
    if d<j: failed.append("dice_below_iou")
    if lo(d)>dice_ceiling(hi(j))+1e-10: failed.append("dice_above_iou_ceiling")
    if lo(d)>harmonic(hi(p),hi(r))+1e-10: failed.append("dice_above_precision_recall_ceiling")
    if j>min(p,r): failed.append("iou_above_precision_or_recall")
    if hi(j)<max(0,lo(p)+lo(r)-1)-1e-10: failed.append("iou_below_precision_recall_floor")
    return failed

def macro_summary(rows):
    if not rows:
        raise ValueError("No test masks.")
    m={}
    for k in ("dice","iou","recall","precision","accuracy"):
        v=np.array([x[k] for x in rows],dtype=float)
        m[k]=float(v.mean())
        m[k+"_image_sd"]=float(v.std(ddof=1)) if len(v)>1 else None
    failures=macro_bounds(m["dice"],m["iou"],m["recall"],m["precision"])
    if failures: raise ValueError("Inconsistent computed metrics: "+", ".join(failures))
    return m

def group_bootstrap(rows, reps=1000, seed=42):
    """Cluster bootstrap by declared patient/video group, with image-weighted means."""
    groups={}
    for row in rows:
        groups.setdefault(str(row["group"]),[]).append(row)
    if reps<=0 or len(groups)<2:
        return {}
    keys=list(groups)
    rng=np.random.default_rng(seed)
    # Mean metric for each resample of clusters, retaining all images per cluster.
    a=np.array([[sum(r[k] for r in groups[g]) for k in ("dice","iou","recall","precision")]
                for g in keys],float)
    sizes=np.array([len(groups[g]) for g in keys])
    draws=rng.integers(0,len(keys),size=(reps,len(keys)))
    vals=a[draws].sum(axis=1)/sizes[draws].sum(axis=1)[:,None]
    ret={}
    for i,k in enumerate(("dice","iou","recall","precision")):
        ret[k+"_cluster_ci_low"],ret[k+"_cluster_ci_high"] = map(float,np.percentile(vals[:,i],[2.5,97.5]))
    return ret
