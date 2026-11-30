"""Reconstructed fully convolutional model and explicitly labeled baseline adaptations."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L

@keras.utils.register_keras_serializable(package="SpinalZF")
class ChannelSplit(L.Layer):
    def call(self,x): return tf.split(x,2,axis=-1)
    def compute_output_shape(self,shape):
        s=tuple(shape[:-1])+(shape[-1]//2,)
        return [s,s]

@keras.utils.register_keras_serializable(package="SpinalZF")
def bce_dice_loss(y_true,y_pred):
    yt=tf.cast(y_true,tf.float32);yp=tf.cast(y_pred,tf.float32)
    bce=tf.reduce_mean(keras.backend.binary_crossentropy(yt,yp))
    axes=(1,2,3);eps=tf.constant(1e-6)
    d=(2*tf.reduce_sum(yt*yp,axis=axes)+eps)/(tf.reduce_sum(yt+yp,axis=axes)+eps)
    return bce+1-tf.reduce_mean(d)

@keras.utils.register_keras_serializable(package="SpinalZF")
def soft_dice(y_true,y_pred):
    yt=tf.cast(y_true,tf.float32);yp=tf.cast(y_pred,tf.float32)
    axes=(1,2,3);eps=tf.constant(1e-6)
    return tf.reduce_mean((2*tf.reduce_sum(yt*yp,axis=axes)+eps)/(tf.reduce_sum(yt+yp,axis=axes)+eps))

def conv(x,c,name,k=3,stride=1,dilation=1):
    x=L.Conv2D(c,k,strides=stride,padding="same",use_bias=False,dilation_rate=dilation,
               kernel_initializer="he_normal",name=name+"_conv")(x)
    x=L.BatchNormalization(name=name+"_bn")(x)
    return L.Activation("relu",name=name+"_relu")(x)

def pair(x,c,name):
    return conv(conv(x,c,name+"_a"),c,name+"_b")

def spinal(x,c,name):
    a,b=ChannelSplit(name=name+"_split")(x)
    a=conv(a,c//2,name+"_first",k=1)
    b=L.Concatenate(name=name+"_context")([b,a])
    b=conv(b,c//2,name+"_second",k=1)
    return L.Concatenate(name=name+"_output")([a,b])

def decode(x,skip,c,name):
    x=L.UpSampling2D(2,interpolation="bilinear",name=name+"_up")(x)
    x=L.Concatenate(name=name+"_skip")([x,skip])
    return pair(x,c,name)

def build_spinal_zf(size=256,base=64,variant="full"):
    """Spatial implementation of Sections 3.1–3.11. Assumptions are in README."""
    if size%8 or base%2:raise ValueError("size divisible by 8; base even.")
    if variant not in ("full","no_hierarchy","no_spinal","no_fusion","no_zf"):
        raise ValueError(variant)
    inp=keras.Input((size,size,3),name="input_rgb")
    f0=conv(inp,base,"initial")
    k=1 if variant=="no_hierarchy" else 3
    f1=conv(f0,2*base,"hierarchy1",k=k,stride=2)
    f2=conv(f1,4*base,"hierarchy2",k=k,stride=2)
    # Explicit bottleneck; retained in every ablation for matching spatial dimensions.
    a=conv(f2,4*base,"bottleneck",k=3,stride=2)
    s=a if variant=="no_spinal" else spinal(spinal(a,4*base,"spinal1"),4*base,"spinal2")
    if variant=="no_fusion":
        z=s
    else:
        f2d=L.MaxPool2D(2,name="align_hierarchy")(f2)
        fused=L.Concatenate(name="fusion_concat")([f2d,s])
        # 8*base -> 4*base keeps residual sum shape-compatible.
        fused=conv(fused,4*base,"fusion_projection",k=1)
        z=L.Add(name="residual_fusion")([fused,s])
    if variant!="no_zf":z=pair(z,4*base,"zf")
    x=decode(z,f2,2*base,"decoder1")
    x=decode(x,f1,base,"decoder2")
    x=decode(x,f0,base//2,"decoder3")
    out=L.Conv2D(1,1,activation="sigmoid",dtype="float32",name="polyp_probability")(x)
    return keras.Model(inp,out,name="SpinalZF_"+variant)

def residual(x,c,name):
    y=conv(x,c,name+"_a")
    y=L.Conv2D(c,3,padding="same",use_bias=False,name=name+"_b_conv")(y)
    y=L.BatchNormalization(name=name+"_b_bn")(y)
    shortcut=L.Conv2D(c,1,padding="same",use_bias=False,name=name+"_projection")(x) if int(x.shape[-1])!=c else x
    return L.Activation("relu",name=name+"_out")(L.Add()([shortcut,y]))

def attention_gate(skip,x,c,name):
    g=L.Conv2D(c,1,padding="same",name=name+"_gate")(x)
    s=L.Conv2D(c,1,padding="same",name=name+"_skip")(skip)
    a=L.Activation("relu")(L.Add()([g,s]))
    a=L.Conv2D(1,1,activation="sigmoid",name=name+"_alpha")(a)
    return L.Multiply()([skip,a])

def build_unet(size=256,base=32,kind="unet"):
    """Lightweight local U-Net/Attention U-Net/ResU-Net adaptations, not official releases."""
    if size%16:raise ValueError("U-Net requires size divisible by 16")
    inp=keras.Input((size,size,3));x=inp;skips=[]
    block=residual if kind=="resunet" else pair
    for i,c in enumerate([base,base*2,base*4,base*8]):
        x=block(x,c,f"enc{i}");skips.append(x);x=L.MaxPool2D(2)(x)
    x=block(x,base*16,"center")
    for i,(skip,c) in enumerate(zip(reversed(skips),[base*8,base*4,base*2,base])):
        x=L.UpSampling2D(2,interpolation="bilinear")(x)
        if kind=="attention_unet":skip=attention_gate(skip,x,max(c//2,1),f"att{i}")
        x=block(L.Concatenate()([x,skip]),c,f"dec{i}")
    return keras.Model(inp,L.Conv2D(1,1,activation="sigmoid",dtype="float32")(x),name=kind+"_adaptation")

def build_deeplab(size=256,base=32):
    """Compact DeepLabV3+-inspired ASPP and low-level decoder; not official backbone."""
    if size%16:raise ValueError("size divisible by 16")
    inp=keras.Input((size,size,3));x=conv(inp,base,"stem",stride=2)
    low=conv(x,2*base,"low",stride=2)
    x=conv(low,4*base,"deep1",stride=2)
    x=conv(x,8*base,"deep2",stride=2)
    branches=[conv(x,4*base,"aspp1",k=1)]+[conv(x,4*base,f"aspp_r{r}",dilation=r) for r in (2,4,6)]
    g=L.GlobalAveragePooling2D(keepdims=True)(x)
    # BN on 1x1 global pooling branch can be unstable at batch size 1.
    g=L.Conv2D(4*base,1,activation="relu")(g)
    g=L.UpSampling2D((size//16,size//16),interpolation="bilinear")(g)
    x=conv(L.Concatenate()([*branches,g]),4*base,"aspp_fuse",k=1)
    x=L.UpSampling2D(4,interpolation="bilinear")(x)
    low=conv(low,base,"low_projection",k=1)
    x=pair(L.Concatenate()([x,low]),2*base,"decoder")
    x=L.UpSampling2D(4,interpolation="bilinear")(x)
    return keras.Model(inp,L.Conv2D(1,1,activation="sigmoid",dtype="float32")(x),name="deeplabv3plus_adaptation")

MODEL_NAMES=("full","no_hierarchy","no_spinal","no_fusion","no_zf","unet","attention_unet","resunet","deeplabv3plus")
def build_model(name,size=256,base=64,baseline_base=32):
    if name in MODEL_NAMES[:5]:return build_spinal_zf(size,base,name)
    if name=="deeplabv3plus":return build_deeplab(size,baseline_base)
    if name in MODEL_NAMES[5:8]:return build_unet(size,baseline_base,name)
    raise ValueError(name)
