import argparse
from pathlib import Path
from spinalzf.data import DATASETS, create_manifest
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--output",default="manifest.csv")
    ap.add_argument("--datasets",nargs="+",default=list(DATASETS))
    ap.add_argument("--groups",help="CSV: image,group; image relative to data-root")
    ap.add_argument("--allow-image-level",action="store_true")
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--test-fraction",type=float,default=.1)
    ap.add_argument("--val-fraction",type=float,default=.1)
    a=ap.parse_args()
    df=create_manifest(a.data_root,a.datasets,a.seed,a.test_fraction,a.val_fraction,a.groups,a.allow_image_level)
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(path,index=False)
    print(df.groupby(["dataset","split"]).size().unstack(fill_value=0).to_string())
    print("Manifest saved:",path)
if __name__=="__main__":main()
