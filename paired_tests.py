"""Optional paired exploratory comparison on matched image IDs and seeds."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

def holm(p):
    p=np.asarray(p);order=np.argsort(p);result=np.empty_like(p)
    vals=np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order])
    result[order]=np.minimum(1,vals);return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--runs",default="runs");ap.add_argument("--output",default="paper_outputs/paired_dice_tests.csv");a=ap.parse_args()
    runs=[]
    for f in Path(a.runs).rglob("summary.json"):
        s=json.loads(f.read_text())
        if s["data_label"]=="user_data" and s["protocol"]=="within_dataset":
            s["path"]=str(f.parent);runs.append(s)
    if not runs:raise ValueError("No measured real-data runs")
    df=pd.DataFrame(runs);out=[]
    for ds,g in df.groupby("dataset"):
        for c in ("manifest_sha256","used_data_sha256","input_size","base","baseline_base","batch","learning_rate","max_epochs","patience","lr_patience","threshold"):
            if g[c].nunique()!=1:raise ValueError(f"Mixed {c}: {ds}")
        full=g[g.model=="full"]
        if full.empty:continue
        for name,b in g[g.model!="full"].groupby("model"):
            if sorted(full.seed.tolist())!=sorted(b.seed.tolist()):raise ValueError(f"Unmatched seeds: {ds} {name}")
            diffs=[]
            for seed in full.seed:
                x=pd.read_csv(Path(full[full.seed==seed].iloc[0].path)/"per_image_metrics.csv",dtype={"image":str,"group":str})
                y=pd.read_csv(Path(b[b.seed==seed].iloc[0].path)/"per_image_metrics.csv",dtype={"image":str,"group":str})
                z=x[["image","group","group_source","dice"]].merge(y[["image","group","dice"]],on=["image","group"],validate="one_to_one",suffixes=("_full","_other"))
                if len(z)!=len(x) or len(z)!=len(y):raise ValueError("Mismatched evaluation samples")
                z["diff"]=z.dice_full-z.dice_other;diffs.append(z[["image","group","group_source","diff"]])
            z=pd.concat(diffs).groupby(["image","group","group_source"],as_index=False)["diff"].mean()
            dif=z.groupby("group")["diff"].mean().to_numpy()
            # A group-weighted paired comparison (not a pixel-level or seed-level independent test).
            if len(dif)<2:continue
            p=1.0 if np.allclose(dif,0) else float(wilcoxon(dif,alternative="two-sided").pvalue)
            rng=np.random.default_rng(42);bs=dif[rng.integers(0,len(dif),(2000,len(dif)))].mean(axis=1)
            out.append(dict(dataset=ds,comparison=name,n_groups=len(dif),n_matched_seeds=len(full),
                            group_mean_dice_difference=dif.mean(),ci_low=np.percentile(bs,2.5),ci_high=np.percentile(bs,97.5),
                            p_raw=p,group_source=";".join(sorted(z.group_source.unique()))))
    result=pd.DataFrame(out)
    if not result.empty:result["p_holm_all_comparisons"]=holm(result.p_raw)
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True);result.to_csv(path,index=False)
    print("Exploratory paired group comparisons:",path,"; only infer patient-level effects if groups are verified.")
if __name__=="__main__":main()
