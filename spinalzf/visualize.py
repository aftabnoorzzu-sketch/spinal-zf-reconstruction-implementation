"""Generate actual held-out prediction and activation visualizations."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import load_pair

def norm(x):
    x=np.asarray(x)
    return (x-x.min())/(x.max()-x.min()) if x.max()>x.min() else np.zeros_like(x)

def plot_examples(model,df,records,root,out,size,threshold):
    import tensorflow as tf
    out=Path(out);out.mkdir(exist_ok=True)
    indices=list(dict.fromkeys([0,int(np.argmin([r["dice"] for r in records]))]))
    for ix in indices:
        row=df.iloc[ix];x,y=load_pair(root,row,size)
        prob=model(x[None],training=False).numpy()[0,:,:,0]
        pred=prob>=threshold
        fig,ax=plt.subplots(1,5,figsize=(15,3.5))
        ax[0].imshow(x);ax[0].set_title("Held-out image")
        ax[1].imshow(y[:,:,0],cmap="gray",vmin=0,vmax=1);ax[1].set_title("Ground truth")
        ax[2].imshow(prob,cmap="viridis",vmin=0,vmax=1);ax[2].set_title("Probability")
        ax[3].imshow(pred,cmap="gray",vmin=0,vmax=1);ax[3].set_title(f"Mask @ {threshold}")
        ax[4].imshow(x);ax[4].contour(pred,levels=[.5],colors="lime");ax[4].contour(y[:,:,0],levels=[.5],colors="red");ax[4].set_title("Pred (green), GT (red)")
        for a in ax:a.axis("off")
        fig.suptitle(f"{row['dataset']} | {Path(row['image']).name} | Dice {records[ix]['dice']:.4f}")
        fig.tight_layout();fig.savefig(out/f"qualitative_{ix:05d}.png",dpi=180);plt.close(fig)
    names=["initial_relu","hierarchy1_relu","hierarchy2_relu","spinal1_output","spinal2_output","zf_b_relu"]
    existing={l.name for l in model.layers}
    if not set(names)<=existing:return
    row=df.iloc[0];x,y=load_pair(root,row,size)
    feature_model=tf.keras.Model(model.input,[model.get_layer(n).output for n in names])
    features=feature_model(x[None],training=False)
    fig,axs=plt.subplots(2,4,figsize=(13,7))
    axs=axs.ravel()
    axs[0].imshow(x);axs[0].set_title("Held-out input")
    for i,(name,v) in enumerate(zip(names,features),1):
        a=np.mean(np.abs(v.numpy()[0]),axis=-1)
        a=tf.image.resize(a[...,None],(size,size)).numpy()[...,0]
        axs[i].imshow(norm(a),cmap="inferno",vmin=0,vmax=1);axs[i].set_title(name)
    axs[7].imshow(y[:,:,0],cmap="gray",vmin=0,vmax=1);axs[7].set_title("Ground truth")
    for ax in axs:ax.axis("off")
    fig.suptitle("Actual mean-absolute feature activations (independent min-max normalization)")
    fig.tight_layout();fig.savefig(out/"stage_activations.png",dpi=180);plt.close(fig)
    # Segmentation Grad-CAM: target mean foreground probability in predicted region.
    # When no foreground is predicted, use mean probability over the entire map.
    gm=tf.keras.Model(model.input,[model.get_layer("zf_b_relu").output,model.output])
    with tf.GradientTape() as tape:
        acts,p=gm(x[None],training=False)
        mask=tf.stop_gradient(tf.cast(p>=threshold,tf.float32))
        score=tf.reduce_sum(p*mask)/tf.maximum(tf.reduce_sum(mask),1.)
        score=tf.where(tf.reduce_sum(mask)>0,score,tf.reduce_mean(p))
    grads=tape.gradient(score,acts)
    if grads is None:return
    w=tf.reduce_mean(grads,axis=(1,2),keepdims=True)
    cam=tf.nn.relu(tf.reduce_sum(w*acts,axis=-1,keepdims=True))
    cam=tf.image.resize(cam,(size,size)).numpy()[0,:,:,0];cam=norm(cam)
    fig,ax=plt.subplots(1,3,figsize=(10,3.5))
    ax[0].imshow(x);ax[0].set_title("Held-out image")
    ax[1].imshow(x);ax[1].imshow(cam,cmap="turbo",alpha=.5,vmin=0,vmax=1);ax[1].set_title("Segmentation Grad-CAM")
    ax[2].imshow(y[:,:,0],cmap="gray",vmin=0,vmax=1);ax[2].set_title("Ground truth")
    for a in ax:a.axis("off")
    fig.suptitle("Target: mean predicted foreground probability; zf_b_relu")
    fig.tight_layout();fig.savefig(out/"gradcam.png",dpi=180);plt.close(fig)
