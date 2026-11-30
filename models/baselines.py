"""Study-specific baseline re-implementations.

These are transparent conventional implementations, not official author releases.
The manuscript itself states that U-Net, Attention U-Net, ResU-Net and DeepLabV3+
were re-implemented by the study authors, while several other named methods were
unavailable. Do not claim exact reproduction of external baseline papers.
"""
import tensorflow as tf
from tensorflow.keras import layers, Model


def conv_bn_relu(x, filters, kernel=3, name="conv"):
    x = layers.Conv2D(filters, kernel, padding="same", use_bias=False, name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(name=f"{name}_relu")(x)


def double_conv(x, filters, name):
    x = conv_bn_relu(x, filters, 3, f"{name}_a")
    x = conv_bn_relu(x, filters, 3, f"{name}_b")
    return x


def attention_gate(skip, gate, filters, name):
    theta = layers.Conv2D(filters, 1, padding="same", name=f"{name}_theta")(skip)
    phi = layers.Conv2D(filters, 1, padding="same", name=f"{name}_phi")(gate)
    phi = layers.Resizing(
        int(skip.shape[1]), int(skip.shape[2]), interpolation="bilinear",
        name=f"{name}_resize"
    )(phi)
    score = layers.ReLU(name=f"{name}_relu")(layers.Add(name=f"{name}_add")([theta, phi]))
    score = layers.Conv2D(1, 1, activation="sigmoid", name=f"{name}_mask")(score)
    return layers.Multiply(name=f"{name}_multiply")([skip, score])


def build_unet(input_shape=(256, 256, 3), base=32):
    inp = layers.Input(input_shape)
    s1 = double_conv(inp, base, "enc1")
    p1 = layers.MaxPooling2D()(s1)
    s2 = double_conv(p1, base*2, "enc2")
    p2 = layers.MaxPooling2D()(s2)
    s3 = double_conv(p2, base*4, "enc3")
    p3 = layers.MaxPooling2D()(s3)
    s4 = double_conv(p3, base*8, "enc4")
    p4 = layers.MaxPooling2D()(s4)
    b = double_conv(p4, base*16, "bottleneck")

    x = layers.UpSampling2D(interpolation="bilinear")(b)
    x = double_conv(layers.Concatenate()([x, s4]), base*8, "dec4")
    x = layers.UpSampling2D(interpolation="bilinear")(x)
    x = double_conv(layers.Concatenate()([x, s3]), base*4, "dec3")
    x = layers.UpSampling2D(interpolation="bilinear")(x)
    x = double_conv(layers.Concatenate()([x, s2]), base*2, "dec2")
    x = layers.UpSampling2D(interpolation="bilinear")(x)
    x = double_conv(layers.Concatenate()([x, s1]), base, "dec1")
    out = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return Model(inp, out, name="unet_reimplementation")


def build_attention_unet(input_shape=(256, 256, 3), base=32):
    inp = layers.Input(input_shape)
    s1 = double_conv(inp, base, "enc1")
    s2 = double_conv(layers.MaxPooling2D()(s1), base*2, "enc2")
    s3 = double_conv(layers.MaxPooling2D()(s2), base*4, "enc3")
    s4 = double_conv(layers.MaxPooling2D()(s3), base*8, "enc4")
    b = double_conv(layers.MaxPooling2D()(s4), base*16, "bottleneck")

    x = layers.UpSampling2D(interpolation="bilinear")(b)
    a4 = attention_gate(s4, x, base*8, "att4")
    x = double_conv(layers.Concatenate()([x, a4]), base*8, "dec4")
    x = layers.UpSampling2D(interpolation="bilinear")(x)
    a3 = attention_gate(s3, x, base*4, "att3")
    x = double_conv(layers.Concatenate()([x, a3]), base*4, "dec3")
    x = layers.UpSampling2D(interpolation="bilinear")(x)
    a2 = attention_gate(s2, x, base*2, "att2")
    x = double_conv(layers.Concatenate()([x, a2]), base*2, "dec2")
    x = layers.UpSampling2D(interpolation="bilinear")(x)
    a1 = attention_gate(s1, x, base, "att1")
    x = double_conv(layers.Concatenate()([x, a1]), base, "dec1")
    out = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return Model(inp, out, name="attention_unet_reimplementation")


def residual_block(x, filters, name):
    shortcut = x
    y = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv1")(x)
    y = layers.BatchNormalization(name=f"{name}_bn1")(y)
    y = layers.ReLU()(y)
    y = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv2")(y)
    y = layers.BatchNormalization(name=f"{name}_bn2")(y)
    if int(shortcut.shape[-1]) != filters:
        shortcut = layers.Conv2D(filters, 1, padding="same", use_bias=False, name=f"{name}_projection")(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    return layers.ReLU(name=f"{name}_out")(layers.Add()([shortcut, y]))


def build_resunet(input_shape=(256, 256, 3), base=32):
    inp = layers.Input(input_shape)
    s1 = residual_block(inp, base, "enc1")
    s2 = residual_block(layers.MaxPooling2D()(s1), base*2, "enc2")
    s3 = residual_block(layers.MaxPooling2D()(s2), base*4, "enc3")
    s4 = residual_block(layers.MaxPooling2D()(s3), base*8, "enc4")
    b = residual_block(layers.MaxPooling2D()(s4), base*16, "bottleneck")
    x = layers.UpSampling2D(interpolation="bilinear")(b)
    x = residual_block(layers.Concatenate()([x, s4]), base*8, "dec4")
    x = layers.UpSampling2D(interpolation="bilinear")(x)
    x = residual_block(layers.Concatenate()([x, s3]), base*4, "dec3")
    x = layers.UpSampling2D(interpolation="bilinear")(x)
    x = residual_block(layers.Concatenate()([x, s2]), base*2, "dec2")
    x = layers.UpSampling2D(interpolation="bilinear")(x)
    x = residual_block(layers.Concatenate()([x, s1]), base, "dec1")
    out = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return Model(inp, out, name="resunet_reimplementation")


def aspp(x, filters=128, name="aspp"):
    branches = []
    branches.append(conv_bn_relu(x, filters, 1, f"{name}_1x1"))
    for rate in (2, 4, 6):
        y = layers.Conv2D(filters, 3, padding="same", dilation_rate=rate,
                          use_bias=False, name=f"{name}_d{rate}")(x)
        y = layers.BatchNormalization()(y)
        y = layers.ReLU()(y)
        branches.append(y)
    pooled = layers.GlobalAveragePooling2D(keepdims=True)(x)
    pooled = conv_bn_relu(pooled, filters, 1, f"{name}_pool")
    pooled = layers.Resizing(int(x.shape[1]), int(x.shape[2]), interpolation="bilinear")(pooled)
    branches.append(pooled)
    y = layers.Concatenate()(branches)
    return conv_bn_relu(y, filters, 1, f"{name}_project")


def build_deeplabv3plus(input_shape=(256, 256, 3), base=32):
    """Compact DeepLabV3+-style reimplementation; not an official reference code."""
    inp = layers.Input(input_shape)
    low = conv_bn_relu(inp, base, 3, "low_level")
    mid = conv_bn_relu(layers.MaxPooling2D()(low), base*2, 3, "mid_level")
    high = conv_bn_relu(layers.MaxPooling2D()(mid), base*4, 3, "high_level")
    deep = layers.MaxPooling2D()(high)
    x = aspp(deep, filters=base*4)
    x = layers.UpSampling2D(interpolation="bilinear")(x)
    x = layers.Concatenate()([x, high])
    x = double_conv(x, base*4, "decoder_high")
    x = layers.UpSampling2D(interpolation="bilinear")(x)
    x = layers.Concatenate()([x, mid])
    x = double_conv(x, base*2, "decoder_mid")
    x = layers.UpSampling2D(interpolation="bilinear")(x)
    x = layers.Concatenate()([x, low])
    x = double_conv(x, base, "decoder_low")
    out = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return Model(inp, out, name="deeplabv3plus_style_reimplementation")


def build_baseline(name, input_shape=(256, 256, 3)):
    builders = {
        "unet": build_unet,
        "attention_unet": build_attention_unet,
        "resunet": build_resunet,
        "deeplabv3plus": build_deeplabv3plus,
    }
    if name not in builders:
        raise ValueError(f"Unsupported baseline '{name}'. Available: {sorted(builders)}")
    return builders[name](input_shape=input_shape)
