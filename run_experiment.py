#!/usr/bin/env python3
"""Train/evaluate one fixed-manifest model, save evidence and reproducible metrics."""
import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("MPLBACKEND","Agg")
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from spinalzf.data import load_manifest,tf_dataset,file_sha
from spinalzf.models import build_model,MODEL_NAMES,bce_dice_loss,soft_dice
from spinalzf.metrics import macro_bounds
from spinalzf.complexity import model_complexity
from spinalzf.evaluation import evaluate,benchmark
from spinalzf.visualize import plot_examples

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",required=True)
    p.add_argument("--manifest",required=True)
    p.add_argument("--dataset",required=True)
    p.add_argument("--model",choices=MODEL_NAMES,default="full")
    p.add_argument("--output-root",default="runs")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--size",type=int,default=256)
    p.add_argument("--base",type=int,default=64)
    p.add_argument("--baseline-base",type=int,default=32)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--patience",type=int,default=10)
    p.add_argument("--lr-patience",type=int,default=4)
    p.add_argument("--threshold",type=float,default=.5)
    p.add_argument("--benchmark-passes",type=int,default=1000)
    p.add_argument("--bootstrap",type=int,default=1000)
    p.add_argument("--external-test",help="Optional: test entire other dataset without tuning")
    p.add_argument("--data-label",choices=["user_data","synthetic_smoke"],default="user_data")
    p.add_argument("--allow-image-level",action="store_true",
                   help="Explicit acknowledgement of potential group leakage")
    p.add_argument("--skip-probability-files",action="store_true",help="Not recommended: keep probability maps for audit")
    p.add_argument("--no-visualizations",action="store_true")
    p.add_argument("--threads",type=int,default=0,help="CPU threads (0: TensorFlow default)")
    return p.parse_args()

def main():
    a=arguments()
    if not 0<a.threshold<1 or a.batch<1 or a.epochs<1:raise ValueError("Invalid training settings")
    if a.threads:
        tf.config.threading.set_inter_op_parallelism_threads(a.threads)
        tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    for gpu in tf.config.list_physical_devices("GPU"):
        try:tf.config.experimental.set_memory_growth(gpu,True)
        except RuntimeError:pass
    keras.utils.set_random_seed(a.seed)
    try:tf.config.experimental.enable_op_determinism()
    except Exception as e:print("Determinism could not be enabled:",e)
    df=load_manifest(a.manifest,a.data_root,check_hashes=True)
    if a.dataset not in set(df.dataset):raise ValueError("Dataset absent from manifest")
    sub=df[df.dataset==a.dataset]
    tr=sub[sub.split=="train"].reset_index(drop=True)
    va=sub[sub.split=="val"].reset_index(drop=True)
    if a.external_test:
        if a.external_test==a.dataset or a.external_test not in set(df.dataset):
            raise ValueError("External test must be a different available dataset.")
        te=df[df.dataset==a.external_test].reset_index(drop=True)
        run_name=a.dataset+"__to__"+a.external_test
    else:
        te=sub[sub.split=="test"].reset_index(drop=True);run_name=a.dataset
    combined=pd.concat([tr,va,te])
    if "image_level_unverified" in set(combined.group_source) and not a.allow_image_level:
        raise ValueError("Manifest includes unverified singleton groups. Explicitly acknowledge --allow-image-level; do not claim patient-level independence.")
    if not len(tr) or not len(va) or not len(te):raise ValueError("Empty split")
    out=Path(a.output_root)/run_name/a.model/f"seed-{a.seed}"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists. Select a new --output-root or seed; cannot mix runs.")
    out.mkdir(parents=True,exist_ok=True)
    manifest_hash=file_sha(a.manifest)
    combo=combined.copy()
    combo["image_sha256"]=[file_sha(Path(a.data_root)/x) for x in combo.image]
    combo["mask_sha256"]=[file_sha(Path(a.data_root)/x) for x in combo["mask"]]
    combo.loc[combo.dataset!=a.dataset,"split"]="external_test"
    combo.to_csv(out/"used_manifest.csv",index=False)
    data_digest=hashlib.sha256(combo.to_csv(index=False).encode()).hexdigest()
    devices=tf.config.list_physical_devices()
    device_details=[]
    for x in devices:
        info=tf.config.experimental.get_device_details(x)
        device_details.append({"name":x.name,"type":x.device_type,"details":str(info)})
    metadata=dict(vars(a),manifest_sha256=manifest_hash,used_data_sha256=data_digest,python=sys.version,tensorflow=tf.__version__,
                  keras=getattr(keras,"__version__","unknown"),numpy=np.__version__,platform=platform.platform(),
                  physical_devices=device_details,tf_build=str(tf.sysconfig.get_build_info()),
                  evaluation_protocol="external_zero_shot" if a.external_test else "within_dataset",
                  n_train=len(tr),n_val=len(va),n_test=len(te),
                  reconstruction="Spatial Spinal ZF-inspired reconstruction; not original author code.",
                  group_source=sorted(set(combined.group_source)))
    (out/"config.json").write_text(json.dumps(metadata,indent=2))
    model=build_model(a.model,a.size,a.base,a.baseline_base)
    with (out/"model_summary.txt").open("w") as f:model.summary(print_fn=lambda x:f.write(x+"\n"),expand_nested=True)
    complexity=model_complexity(model)
    (out/"complexity.json").write_text(json.dumps(complexity,indent=2))
    model.compile(optimizer=keras.optimizers.Adam(a.lr),loss=bce_dice_loss,
                  metrics=[keras.metrics.BinaryAccuracy(name="pixel_accuracy",threshold=a.threshold),soft_dice])
    callbacks=[
        keras.callbacks.ModelCheckpoint(str(out/"best.keras"),monitor="val_loss",save_best_only=True,verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_loss",patience=a.patience,restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss",factor=.5,patience=a.lr_patience,min_lr=1e-7),
        keras.callbacks.CSVLogger(str(out/"history.csv"))]
    train=tf_dataset(tr,a.data_root,a.size,a.batch,a.seed,True)
    val=tf_dataset(va,a.data_root,a.size,a.batch,a.seed,False)
    model.fit(train,validation_data=val,epochs=a.epochs,callbacks=callbacks,verbose=2,shuffle=False)
    model=keras.models.load_model(out/"best.keras",compile=False)
    summary,records=evaluate(model,te,a.data_root,out,a.size,a.threshold,a.bootstrap,a.seed,not a.skip_probability_files)
    summary.update(benchmark(model,te,a.data_root,out,a.size,a.benchmark_passes))
    if not a.no_visualizations:plot_examples(model,te,records,a.data_root,out,a.size,a.threshold)
    summary.update(complexity)
    summary.update(dataset=a.external_test or a.dataset,train_dataset=a.dataset,model=a.model,seed=a.seed,
                   protocol=metadata["evaluation_protocol"],manifest_sha256=manifest_hash,used_data_sha256=data_digest,
                   group_source=";".join(metadata["group_source"]),data_label=a.data_label,
                   n_train=len(tr),n_val=len(va),checkpoint_sha256=file_sha(out/"best.keras"),
                   input_size=a.size,base=a.base,baseline_base=a.baseline_base,batch=a.batch,
                   learning_rate=a.lr,max_epochs=a.epochs,patience=a.patience,lr_patience=a.lr_patience,
                   device=str(device_details),tensorflow=tf.__version__)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    pd.DataFrame([summary]).to_csv(out/"summary.csv",index=False,float_format="%.10g")
    print("EVALUATED (not hard-coded):")
    print({k:summary[k] for k in ["dice","iou","precision","recall","model_only_fps","parameters"]})
    print("Run evidence:",out)
if __name__=="__main__":main()
