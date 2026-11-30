"""Build tables and plots only from completed, traceable runs. No hard-coded performance."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from spinalzf.metrics import macro_bounds
MODEL_LABELS={"full":"Spinal ZF (reconstructed)","no_hierarchy":"No hierarchy (M1)",
              "no_spinal":"No spinal (M2)","no_fusion":"No fusion (M3)","no_zf":"No ZF (M4)",
              "unet":"U-Net adaptation","attention_unet":"Attention U-Net adaptation",
              "resunet":"ResU-Net adaptation","deeplabv3plus":"DeepLabV3+ adaptation"}
ABLATIONS=["no_hierarchy","no_spinal","no_fusion","no_zf","full"]
MAIN=["unet","attention_unet","resunet","deeplabv3plus","full"]
METRICS=["dice","iou","recall","precision","accuracy","model_only_fps",
         "pooled_roc_auc","pooled_average_precision","parameters_m","conv_dense_gflops",
         "weight_mib_float32","activation_sum_mib_float32"]

def validate_settings(df):
    for c in ["manifest_sha256","input_size","base","baseline_base","batch","learning_rate","max_epochs",
              "patience","lr_patience","threshold"]:
        if df[c].nunique(dropna=False)>1:
            raise ValueError(f"Mixed {c}; use a single fixed-protocol experiment collection.")
    if df.duplicated(["dataset","model","seed"]).any():raise ValueError("Duplicate dataset/model/seed runs.")
    for dataset,g in df.groupby("dataset"):
        sets=g.groupby("model").seed.apply(lambda x:tuple(sorted(x)))
        if sets.nunique()>1:raise ValueError(f"{dataset}: models have unequal seed sets")
        if g.used_data_sha256.nunique()!=1:raise ValueError("Different source data manifests for "+str(dataset))
        if g.n_test_images.nunique()!=1:raise ValueError("Different test sizes")
    if df.device.nunique()>1:print("WARNING: mixed timing devices; do not compare FPS as matched-hardware.")

def summarize(df):
    rows=[]
    for (dataset,model),g in df.groupby(["dataset","model"]):
        r=dict(dataset=dataset,model=model,model_label=MODEL_LABELS.get(model,model),
               n_runs=len(g),n_test_images=int(g.n_test_images.iloc[0]))
        for k in METRICS:
            v=pd.to_numeric(g[k],errors="coerce").dropna()
            r[k]=v.mean() if len(v) else np.nan
            r[k+"_seed_sd"]=v.std(ddof=1) if len(v)>1 else np.nan
        failures=macro_bounds(r["dice"],r["iou"],r["recall"],r["precision"])
        if failures:raise ValueError("Inconsistent aggregate: "+str(failures))
        rows.append(r)
    return pd.DataFrame(rows)

def save(fig,out,name):
    fig.tight_layout();fig.savefig(out/name,dpi=200,bbox_inches="tight");plt.close(fig)

def plot_performance(g,out,tag):
    g=g.set_index("model").reindex([m for m in MAIN if m in set(g.model)]).reset_index()
    if g.empty:return
    x=np.arange(len(g));w=.19
    fig,ax=plt.subplots(figsize=(max(7,len(g)*1.6),5))
    for i,k in enumerate(["dice","iou","recall","precision"]):
        err=g[k+"_seed_sd"].to_numpy()
        ax.bar(x+(i-1.5)*w,g[k],width=w,label=k.capitalize(),
               yerr=None if np.isnan(err).all() else np.nan_to_num(err),capsize=2)
    ax.set(xticks=x,xticklabels=g.model_label,ylim=(0,1.05),ylabel="Mean foreground score",
           title=f"{g.dataset.iloc[0]} — measured segmentation metrics{tag}")
    plt.setp(ax.get_xticklabels(),rotation=25,ha="right")
    ax.legend(ncol=4,loc="lower center");ax.grid(axis="y",alpha=.25)
    save(fig,out,f"comparison_{g.dataset.iloc[0]}.png")

def plot_heatmap(s,out,tag):
    p=s[s.model.isin(MAIN)].pivot(index="dataset",columns="model",values="dice")
    p=p.reindex(columns=[m for m in MAIN if m in p])
    if p.empty:return
    fig,ax=plt.subplots(figsize=(max(6,1.5*len(p.columns)),max(2.8,.7*len(p.index)+1.5)))
    im=ax.imshow(np.ma.masked_invalid(p),vmin=0,vmax=1,cmap="viridis",aspect="auto")
    ax.set_xticks(range(len(p.columns)),[MODEL_LABELS[m] for m in p.columns],rotation=25,ha="right")
    ax.set_yticks(range(len(p.index)),p.index)
    for i in range(len(p.index)):
        for j in range(len(p.columns)):
            if np.isfinite(p.iloc[i,j]):ax.text(j,i,f"{p.iloc[i,j]:.3f}",ha="center",va="center",color="black" if p.iloc[i,j]>.65 else "white")
    fig.colorbar(im,ax=ax,label="Mean Dice")
    ax.set_title("Measured Dice comparison"+tag);save(fig,out,"dice_heatmap.png")

def plot_ablation(s,out,tag):
    for metric in ["dice","iou"]:
        fig,ax=plt.subplots(figsize=(10,5))
        datasets=list(s.dataset.unique());width=.75/max(len(datasets),1)
        any_data=False
        for i,ds in enumerate(datasets):
            g=s[s.dataset==ds].set_index("model").reindex(ABLATIONS)
            if g[metric].notna().sum()<2:continue
            x=np.arange(len(ABLATIONS))+(i-(len(datasets)-1)/2)*width
            err=g[metric+"_seed_sd"].to_numpy();any_data=True
            ax.bar(x,g[metric],width=width,label=ds,yerr=None if np.isnan(err).all() else np.nan_to_num(err),capsize=2)
        if any_data:
            ax.set_xticks(range(len(ABLATIONS)),[MODEL_LABELS[x] for x in ABLATIONS],rotation=20,ha="right")
            ax.set(ylim=(0,1.05),ylabel="Mean "+metric.capitalize(),title="Independent component removals"+tag)
            ax.legend();ax.grid(axis="y",alpha=.2);save(fig,out,f"ablation_{metric}.png")
        else:plt.close(fig)

def history_plot(run,out,ds,seed,tag):
    path=run/"history.csv";curves=run/"curves.npz"
    if not path.exists():return
    h=pd.read_csv(path);ep=h.epoch+1
    fig,ax=plt.subplots(2,2,figsize=(12,8))
    for key,label in [("loss","Training"),("val_loss","Validation")]:
        if key in h:ax[0,0].plot(ep,h[key],marker=".",label=label)
    ax[0,0].set(xlabel="Epoch",ylabel="BCE + soft Dice loss",title="Actual training history");ax[0,0].legend()
    for key,label in [("pixel_accuracy","Training"),("val_pixel_accuracy","Validation")]:
        if key in h:ax[0,1].plot(ep,h[key],marker=".",label=label)
    ax[0,1].set(xlabel="Epoch",ylabel="Pixel accuracy",title="Pixel accuracy (not Dice)");ax[0,1].legend()
    if curves.exists():
        a=np.load(curves);s=json.loads((run/"summary.json").read_text())
        ax[1,0].plot(a["pr_recall"],a["pr_precision"],label=f"AP={s['pooled_average_precision']:.4f}")
        ax[1,0].axhline(s["pooled_prevalence"],ls="--",color="gray",label="Foreground prevalence")
        ax[1,0].set(xlabel="Recall",ylabel="Precision",title="Held-out pooled-pixel PR",xlim=(0,1),ylim=(0,1.03))
        ax[1,0].legend()
        ax[1,1].plot(a["fpr"],a["tpr"],label=f"AUC={s['pooled_roc_auc']:.4f}")
        ax[1,1].plot([0,1],[0,1],"--",color="gray")
        ax[1,1].set(xlabel="False positive rate",ylabel="True positive rate",title="Held-out pooled-pixel ROC",xlim=(0,1),ylim=(0,1.03))
        ax[1,1].legend()
    else:
        for a in ax[1]:a.text(.5,.5,"Undefined: test contains one pixel class",ha="center");a.axis("off")
    for a in ax.ravel():a.grid(alpha=.2)
    fig.suptitle(f"{ds} — full reconstruction, seed {seed}{tag}")
    save(fig,out,f"training_curves_{ds}.png")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs",default="runs");p.add_argument("--output",default="paper_outputs")
    p.add_argument("--protocol",choices=["within_dataset","external_zero_shot"],default="within_dataset")
    p.add_argument("--allow-smoke",action="store_true",help="Only for software test; outputs visibly labeled")
    a=p.parse_args()
    data=[]
    for f in sorted(Path(a.runs).rglob("summary.json")):
        s=json.loads(f.read_text())
        if s["protocol"]!=a.protocol:continue
        if s["data_label"]!="user_data" and not a.allow_smoke:continue
        s["run_dir"]=str(f.parent)
        if a.protocol=="external_zero_shot":s["dataset"]=s["train_dataset"]+"__to__"+s["dataset"]
        data.append(s)
    if not data:raise ValueError("No eligible completed runs; train and evaluate first.")
    df=pd.DataFrame(data)
    if df.data_label.nunique()!=1:raise ValueError("Never mix synthetic and real runs.")
    tag=" [SYNTHETIC SMOKE ONLY]" if df.data_label.iloc[0]=="synthetic_smoke" else ""
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    validate_settings(df);s=summarize(df)
    df.to_csv(out/"all_measured_runs.csv",index=False)
    s.to_csv(out/"aggregated_results.csv",index=False,float_format="%.8g")
    s[s.model.isin(MAIN)].to_csv(out/"main_performance.csv",index=False,float_format="%.8g")
    for k in ("dice","iou"):
        ss=s[s.model.isin(ABLATIONS)].pivot(index="dataset",columns="model",values=k).reindex(columns=ABLATIONS)
        ss.to_csv(out/f"ablation_{k}.csv",float_format="%.8g")
    # Full model is shared between ablation and main outputs (same checkpoint/run).
    cols=["dataset","model_label","parameters_m","conv_dense_gflops","weight_mib_float32","activation_sum_mib_float32","model_only_fps"]
    s[s.model.isin(MAIN)][cols].to_csv(out/"model_complexity.csv",index=False,float_format="%.8g")
    full=s[s.model=="full"]
    if not full.empty:
        (out/"headline_means.json").write_text(json.dumps({"note":"Unweighted mean of available dataset means; not pooled-image mean.",
             "datasets":full.dataset.tolist(),"n_datasets":len(full),
             **{k:float(full[k].mean()) for k in ["dice","iou","precision","recall"]},
             "max_dataset_model_only_fps":float(full.model_only_fps.max()),"data_label":df.data_label.iloc[0]},indent=2))
    for ds,g in s.groupby("dataset"):plot_performance(g,out,tag)
    plot_heatmap(s,out,tag);plot_ablation(s,out,tag)
    for ds,g in df[df.model=="full"].groupby("dataset"):
        row=g.sort_values("seed").iloc[0];history_plot(Path(row.run_dir),out,ds,row.seed,tag)
    print("Measured results and figures written:",out)
if __name__=="__main__":main()
