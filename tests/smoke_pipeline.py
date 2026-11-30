"""Smoke test on artificial shapes only. NEVER use these test outputs in a research paper."""
from pathlib import Path
import subprocess,sys,tempfile,os
import numpy as np
import pandas as pd
from PIL import Image

def main():
    project=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="spinalzf_artificial_") as tmp:
        path=Path(tmp);root=path/"data";name="ARTIFICIAL_SMOKE_ONLY"
        for sub in ("images","masks"):(root/name/sub).mkdir(parents=True)
        rng=np.random.default_rng(700);records=[]
        xx,yy=np.meshgrid(np.arange(32),np.arange(32))
        for i in range(20):
            mask=((xx-rng.integers(9,24))**2+(yy-rng.integers(9,24))**2)<rng.integers(16,50)
            im=np.clip(rng.normal(40,10,(32,32,3))+mask[...,None]*140,0,255).astype("uint8")
            image=f"{name}/images/{i:03d}.png";ma=f"{name}/masks/{i:03d}.png"
            Image.fromarray(im).save(root/image);Image.fromarray((mask*255).astype("uint8")).save(root/ma)
            records.append(dict(image=image,group=f"artificial_group_{i//2}"))
        groups=path/"groups.csv";pd.DataFrame(records).to_csv(groups,index=False)
        manifest=path/"manifest.csv";runs=path/"runs"
        env=dict(os.environ,TF_NUM_INTEROP_THREADS="1",TF_NUM_INTRAOP_THREADS="1")
        def run(script,*args):subprocess.run([sys.executable,str(project/script),*map(str,args)],check=True,cwd=project,env=env)
        run("prepare_manifest.py","--data-root",root,"--groups",groups,"--datasets",name,"--output",manifest)
        run("run_experiment.py","--data-root",root,"--manifest",manifest,"--dataset",name,"--model","full",
            "--output-root",runs,"--size","32","--base","8","--batch","2","--epochs","1",
            "--benchmark-passes","3","--bootstrap","10","--data-label","synthetic_smoke","--threads","1")
        s=pd.read_csv(runs/name/"full"/"seed-42"/"summary.csv")
        assert s.data_label.iloc[0]=="synthetic_smoke"
        assert s.dice.iloc[0]>=s.iou.iloc[0]
        assert (runs/name/"full"/"seed-42"/"per_image_metrics.csv").exists()
        assert (runs/name/"full"/"seed-42"/"stage_activations.png").exists()
        assert (runs/name/"full"/"seed-42"/"gradcam.png").exists()
        run("plot_results.py","--runs",runs,"--output",path/"plots","--allow-smoke")
        assert (path/"plots"/"dice_heatmap.png").exists()
        assert (path/"plots"/f"training_curves_{name}.png").exists()
        runpath=runs/name/"full"/"seed-42"
        pi=pd.read_csv(runpath/"per_image_metrics.csv",dtype={"sample_id":str})
        predmanifest=path/"predictions.csv"
        pd.DataFrame({"image":pi.image,"prediction":pi.sample_id.map(lambda x:f"{x}_prob.npy")}).to_csv(predmanifest,index=False)
        run("evaluate_saved_predictions.py","--data-root",root,"--manifest",manifest,"--dataset",name,
            "--prediction-root",runpath/"predictions","--prediction-manifest",predmanifest,
            "--model-name","artificial_smoke_only","--kind","probability","--size","32",
            "--output",path/"recomputed","--bootstrap","10")
        recovered=pd.read_csv(path/"recomputed"/"summary.csv")
        for k in ("dice","iou","recall","precision"):assert np.isclose(recovered[k].iloc[0],s[k].iloc[0])

        print("PASS: end-to-end synthetic smoke check; temporary results removed.")
if __name__=="__main__":main()
