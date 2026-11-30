"""Dataset pairing, disjoint group splits, and synchronized image/mask preprocessing."""
from __future__ import annotations
from pathlib import Path
import hashlib
import math
import warnings
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
from sklearn.model_selection import GroupShuffleSplit

DATASETS=("CVC-ClinicDB","CVC-ColonDB","Kvasir-SEG","ETIS-LARIB")
EXTENSIONS={".png",".jpg",".jpeg",".tif",".tiff",".bmp"}
COLS=["dataset","image","mask","group","split","group_source"]

def key(path, mask=False):
    s=path.stem.casefold()
    if mask:
        for suf in ("_mask","_segmentation","_gt"):
            if s.endswith(suf): s=s[:-len(suf)];break
    return s

def image_index(folder, mask=False):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    out={}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in EXTENSIONS:
            k=key(p,mask)
            if k in out: raise ValueError(f"Duplicate stem {k} in {folder}; rename or provide manifest.")
            out[k]=p
    if not out: raise ValueError(f"No supported files in {folder}")
    return out

def pair_dataset(root, name):
    folder=root/name
    imgs=image_index(folder/"images")
    masks=image_index(folder/"masks", True)
    if set(imgs)!=set(masks):
        raise ValueError(f"{name}: unmatched images {sorted(set(imgs)-set(masks))[:8]}, "
                         f"unmatched masks {sorted(set(masks)-set(imgs))[:8]}")
    return [(imgs[k].relative_to(root).as_posix(),masks[k].relative_to(root).as_posix()) for k in sorted(imgs)]

def create_manifest(root, names, seed=42, test_fraction=.1, val_fraction=.1,
                    groups_path=None, allow_image_level=False):
    root=Path(root).resolve()
    if not 0<test_fraction<1 or not 0<val_fraction<1 or test_fraction+val_fraction>=1:
        raise ValueError("Fractions must be positive and sum to less than 1.")
    groups={}
    if groups_path:
        gf=pd.read_csv(groups_path,dtype=str,keep_default_na=False)
        if not {"image","group"}<=set(gf): raise ValueError("groups.csv needs image,group columns")
        if gf["image"].duplicated().any(): raise ValueError("Duplicate image in groups file")
        groups=dict(zip(gf.image,gf.group))
    records=[]
    for name in names:
        pairs=pair_dataset(root,name)
        missing=[im for im,_ in pairs if not groups.get(im)]
        if missing and not allow_image_level:
            raise ValueError(f"{name}: no verified group for {len(missing)} images. Supply groups.csv. "
                             "Use --allow-image-level only for exploratory work.")
        if missing:
            # A mixture of real groups and assumed singleton groups is not defensible.
            # Mark this entire dataset as image-level, never imply patient independence.
            warnings.warn(f"{name}: using image-level split; patient/video leakage may be present.")
        group_source="image_level_unverified" if missing else "provided_group"
        g=np.array([im if missing else groups[im] for im,_ in pairs],dtype=str)
        if len(set(g))<3:raise ValueError(f"{name}: need at least three distinct groups")
        idx=np.arange(len(g))
        dev, test=next(GroupShuffleSplit(n_splits=1,test_size=test_fraction,random_state=seed).split(idx,groups=g))
        tr_rel, va_rel=next(GroupShuffleSplit(n_splits=1,test_size=val_fraction/(1-test_fraction),
                                             random_state=seed+1).split(dev,groups=g[dev]))
        split_map={int(i):s for arr,s in [(dev[tr_rel],"train"),(dev[va_rel],"val"),(test,"test")] for i in arr}
        for i,(im,ma) in enumerate(pairs):
            records.append(dict(dataset=name,image=im,mask=ma,group=g[i],
                                split=split_map[i],group_source=group_source))
    df=pd.DataFrame(records,columns=COLS)
    df["image_sha256"]=[file_sha(root/x) for x in df.image]
    df["mask_sha256"]=[file_sha(root/x) for x in df["mask"]]
    validate_manifest(df,root,check_hashes=True)
    return df

def file_sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def decoded_image_sha(path):
    # Compare decoded RGB pixels, not just bytes (format/metadata differences).
    with Image.open(path) as im:
        a=np.asarray(im.convert("RGB"))
    h=hashlib.sha256()
    h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

def validate_manifest(df,root,check_hashes=False):
    if set(COLS)-set(df): raise ValueError("Manifest must contain "+", ".join(COLS))
    if df.empty or df[COLS].isna().any().any() or (df[COLS].astype(str)=="").any().any():
        raise ValueError("Empty manifest or missing entry.")
    if not set(df.split)<={"train","val","test"}: raise ValueError("Invalid split.")
    if df.image.duplicated().any(): raise ValueError("Duplicate image path.")
    if df["mask"].duplicated().any(): raise ValueError("Duplicate mask path.")
    if (df.groupby(["dataset","group"]).split.nunique()>1).any():
        raise ValueError("Patient/video group crosses splits.")
    if (df.groupby("dataset").split.nunique()!=3).any(): raise ValueError("Every dataset needs train, val and test.")
    root=Path(root).resolve()
    seen={}
    for r in df.itertuples(index=False):
        for rel in (r.image,r.mask):
            path=(root/rel).resolve()
            if not path.is_relative_to(root) or not path.is_file():raise ValueError(f"Invalid/missing path {rel}")
        if check_hashes:
            if hasattr(r,"image_sha256") and r.image_sha256!=file_sha(root/r.image):
                raise ValueError(f"Image changed since manifest creation: {r.image}")
            if hasattr(r,"mask_sha256") and r.mask_sha256!=file_sha(root/r.mask):
                raise ValueError(f"Mask changed since manifest creation: {r.mask}")
            sha=decoded_image_sha(root/r.image)
            # Treat identical decoded images across datasets or splits as leakage.
            identity=(r.dataset,r.split)
            if sha in seen and seen[sha][0]!=identity:
                raise ValueError(f"Identical decoded images span datasets/splits: {seen[sha][1]}, {r.image}")
            seen[sha]=(identity,r.image)
    return df

def load_manifest(path,root,check_hashes=True):
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    return validate_manifest(df,root,check_hashes)

def load_pair(root,row,size=256,rng=None):
    root=Path(root)
    with Image.open(root/row["image"]) as im:
        im=im.convert("RGB").resize((size,size),Image.Resampling.BILINEAR)
    with Image.open(root/row["mask"]) as ma:
        ma=ma.convert("L").resize((size,size),Image.Resampling.NEAREST)
    if rng is not None:
        if rng.random()<.5:
            im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT);ma=ma.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if rng.random()<.5:
            im=im.transpose(Image.Transpose.FLIP_TOP_BOTTOM);ma=ma.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        angle=float(rng.uniform(-15,15))
        im=im.rotate(angle,resample=Image.Resampling.BILINEAR,fillcolor=(0,0,0))
        ma=ma.rotate(angle,resample=Image.Resampling.NEAREST,fillcolor=0)
        im=ImageEnhance.Brightness(im).enhance(float(rng.uniform(.9,1.1)))
    x=np.asarray(im,dtype=np.float32)/255.
    m=np.asarray(ma)
    y=(m>0 if m.max()<=1 else m>127).astype(np.float32)[...,None]
    return x,y

def batch_generator(df,root,size,batch,seed,train=False,epoch=0):
    rng=np.random.default_rng(seed+epoch)
    inds=np.arange(len(df))
    if train:rng.shuffle(inds)
    for start in range(0,len(inds),batch):
        pairs=[load_pair(root,df.iloc[i],size,rng if train else None) for i in inds[start:start+batch]]
        x,y=zip(*pairs)
        yield np.stack(x),np.stack(y)

def tf_dataset(df,root,size,batch,seed,train=False):
    import tensorflow as tf
    epoch=[0]
    def gen():
        e=epoch[0];epoch[0]+=1
        yield from batch_generator(df,root,size,batch,seed,train,e)
    ds=tf.data.Dataset.from_generator(gen,output_signature=(
        tf.TensorSpec((None,size,size,3),tf.float32),tf.TensorSpec((None,size,size,1),tf.float32)))
    ds=ds.apply(tf.data.experimental.assert_cardinality(math.ceil(len(df)/batch)))
    opt=tf.data.Options();opt.threading.private_threadpool_size=1;opt.deterministic=True
    return ds.with_options(opt).prefetch(1)
