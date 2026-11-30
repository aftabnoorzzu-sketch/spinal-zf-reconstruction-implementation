"""Spinal ZF-inspired segmentation model.

This is a transparent reconstruction, not the unavailable original authors' code.
All departures/assumptions are documented in architecture.yaml and docs/.
"""
import tensorflow as tf
from tensorflow.keras import layers, Model


@tf.keras.utils.register_keras_serializable(package="SpinalZF")
class SpinalRefinementBlock(layers.Layer):
    """Spatially preserving, per-pixel implementation of the SpinalNet equations.

    The feature channels are split into k segments. Each segment is transformed
    with a 1x1 Conv2D (Dense-equivalent at each spatial position). Later segments
    are concatenated with the previous hidden output, following Equation (5).
    """

    def __init__(self, segments=2, hidden_units=128, activation="relu", **kwargs):
        super().__init__(**kwargs)
        self.segments = int(segments)
        self.hidden_units = int(hidden_units)
        self.activation_name = activation
        self.transforms = [
            layers.Conv2D(
                self.hidden_units, kernel_size=1, padding="same",
                activation=self.activation_name, name=f"segment_transform_{i+1}"
            )
            for i in range(self.segments)
        ]

    def call(self, inputs, training=None):
        del training
        parts = tf.split(inputs, num_or_size_splits=self.segments, axis=-1)
        hidden = []
        for index, part in enumerate(parts):
            if index == 0:
                stage_input = part
            else:
                stage_input = tf.concat([part, hidden[index - 1]], axis=-1)
            hidden.append(self.transforms[index](stage_input))
        return tf.concat(hidden, axis=-1)

    def get_config(self):
        config = super().get_config()
        config.update({
            "segments": self.segments,
            "hidden_units": self.hidden_units,
            "activation": self.activation_name,
        })
        return config


def _conv_bn_relu(x, filters, kernel_size=3, strides=1, name="conv"):
    x = layers.Conv2D(
        filters, kernel_size, strides=strides, padding="same",
        use_bias=False, name=f"{name}_conv"
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(name=f"{name}_relu")(x)


def build_spinal_zf(input_shape=(256, 256, 3), config=None, ablation=None):
    """Build the proposed reconstruction or one explicitly defined ablation.

    ablation: None, 'no_hierarchical', 'no_spinal', 'no_fusion', 'no_zf'
    """
    config = config or {}
    inp = layers.Input(shape=input_shape, name="colonoscopy_image")

    # Initial feature extraction. 64 channels are shown in manuscript Figure 2;
    # kernel/stride/padding/activation are explicit reconstruction choices.
    f0 = _conv_bn_relu(inp, 64, kernel_size=3, strides=1, name="initial_feature")

    # Two hierarchical stages. The text specifies 3x3 Conv-BN-ReLU; channels
    # and stride are taken as documented assumptions from Figure 2 dimensions.
    if ablation == "no_hierarchical":
        f1 = _conv_bn_relu(f0, 128, kernel_size=1, strides=2, name="stage1_projection")
        f2 = _conv_bn_relu(f1, 256, kernel_size=1, strides=2, name="stage2_projection")
    else:
        f1 = _conv_bn_relu(f0, 128, kernel_size=3, strides=2, name="hierarchical_stage1")
        f2 = _conv_bn_relu(f1, 256, kernel_size=3, strides=2, name="hierarchical_stage2")

    # Two sequential SpinalNet blocks. Per-pixel 1x1 Conv2D is the explicit
    # spatial-preserving Dense-equivalent reconstruction choice.
    if ablation == "no_spinal":
        s2 = f2
    else:
        spinal_cfg = config.get("spinalnet", {})
        segments = int(spinal_cfg.get("segments_per_block", 2))
        hidden = int(spinal_cfg.get("hidden_units_per_segment", 128))
        s1 = SpinalRefinementBlock(
            segments=segments, hidden_units=hidden, name="spinal_block_1"
        )(f2)
        s2 = SpinalRefinementBlock(
            segments=segments, hidden_units=hidden, name="spinal_block_2"
        )(s1)

    # Equation (7): concatenate F2 and S2, then 1x1 Conv-BN-ReLU.
    # Equation (8): add the transformed feature to S2.
    if ablation == "no_fusion":
        fused = s2
    else:
        merged = layers.Concatenate(axis=-1, name="spinal_zf_concat")([f2, s2])
        projected = layers.Conv2D(
            256, 1, padding="same", use_bias=False, name="spinal_zf_1x1"
        )(merged)
        projected = layers.BatchNormalization(name="spinal_zf_bn")(projected)
        projected = layers.ReLU(name="spinal_zf_relu")(projected)
        fused = layers.Add(name="spinal_zf_residual_add")([projected, s2])

    # Section 3.9 describes a custom convolutional refinement series, not the
    # original ZF classification network. Two 3x3 layers are assumptions.
    if ablation == "no_zf":
        encoded = fused
    else:
        zf_cfg = config.get("zf_refinement", {})
        n_layers = int(zf_cfg.get("layers", 2))
        filters = int(zf_cfg.get("each_layer", {}).get("filters", 256))
        encoded = fused
        for idx in range(n_layers):
            encoded = _conv_bn_relu(
                encoded, filters, kernel_size=3, strides=1,
                name=f"zf_refinement_{idx+1}"
            )

    # Decoder: two x2 bilinear upsampling stages, corresponding skips F1 and F0,
    # and two Conv-BN-ReLU layers at each stage.
    x = layers.UpSampling2D(size=2, interpolation="bilinear", name="decoder_up_1")(encoded)
    x = layers.Concatenate(axis=-1, name="decoder_skip_1")([x, f1])
    x = _conv_bn_relu(x, 128, 3, 1, "decoder_stage1_conv1")
    x = _conv_bn_relu(x, 128, 3, 1, "decoder_stage1_conv2")

    x = layers.UpSampling2D(size=2, interpolation="bilinear", name="decoder_up_2")(x)
    x = layers.Concatenate(axis=-1, name="decoder_skip_2")([x, f0])
    x = _conv_bn_relu(x, 64, 3, 1, "decoder_stage2_conv1")
    x = _conv_bn_relu(x, 64, 3, 1, "decoder_stage2_conv2")

    out = layers.Conv2D(1, 1, activation="sigmoid", name="segmentation_probability")(x)
    suffix = f"_{ablation}" if ablation else ""
    return Model(inp, out, name=f"spinal_zf_reconstruction{suffix}")
