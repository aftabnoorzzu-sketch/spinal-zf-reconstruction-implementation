"""Run main model, independent single-removal ablations, and 4 local baseline adaptations."""
import argparse, subprocess, sys
from pathlib import Path
from spinalzf.data import DATASETS
NAMES=["full","no_hierarchy","no_spinal","no_fusion","no_zf","unet","attention_unet","resunet","deeplabv3plus"]
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",required=True);p.add_argument("--manifest",required=True)
    p.add_argument("--datasets",nargs="+",default=list(DATASETS))
    p.add_argument("--models",nargs="+",choices=NAMES,default=NAMES)
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    p.add_argument("--output-root",default="runs")
    p.add_argument("--epochs",type=int,default=50);p.add_argument("--batch",type=int,default=16)
    p.add_argument("--size",type=int,default=256);p.add_argument("--base",type=int,default=64)
    p.add_argument("--baseline-base",type=int,default=32);p.add_argument("--benchmark-passes",type=int,default=1000)
    p.add_argument("--allow-image-level",action="store_true");p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    for ds in a.datasets:
        for mod in a.models:
            for seed in a.seeds:
                target=Path(a.output_root)/ds/mod/f"seed-{seed}"/"summary.json"
                if a.resume and target.is_file():
                    import json
                    from spinalzf.data import file_sha
                    existing=json.loads(target.read_text())
                    if existing.get("manifest_sha256")!=file_sha(a.manifest) or existing.get("input_size")!=a.size or existing.get("base")!=a.base or existing.get("baseline_base")!=a.baseline_base or existing.get("max_epochs")!=a.epochs or existing.get("batch")!=a.batch or existing.get("benchmark_passes")!=a.benchmark_passes or existing.get("data_label")!="user_data":
                        raise ValueError(f"Cannot resume mismatched settings: {target}")
                    import pandas as pd
                    used=pd.read_csv(target.parent/"used_manifest.csv",dtype=str)
                    for r in used.itertuples(index=False):
                        if file_sha(Path(a.data_root)/r.image)!=r.image_sha256 or file_sha(Path(a.data_root)/r.mask)!=r.mask_sha256:
                            raise ValueError(f"Cannot resume with changed input files: {r.image}")
                    print("Skipping completed run", target);continue
                cmd=[sys.executable,str(Path(__file__).with_name("run_experiment.py")),"--data-root",a.data_root,
                     "--manifest",a.manifest,"--dataset",ds,"--model",mod,"--seed",str(seed),
                     "--output-root",a.output_root,"--epochs",str(a.epochs),"--batch",str(a.batch),
                     "--size",str(a.size),"--base",str(a.base),"--baseline-base",str(a.baseline_base),
                     "--benchmark-passes",str(a.benchmark_passes)]
                if a.allow_image_level:cmd.append("--allow-image-level")
                subprocess.run(cmd,check=True)
if __name__=="__main__":main()
