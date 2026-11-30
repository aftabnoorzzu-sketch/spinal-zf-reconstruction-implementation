import tensorflow as tf
from models.spinal_zf import build_spinal_zf


def test_spinal_zf_output_shape():
    model = build_spinal_zf(input_shape=(256, 256, 3))
    y = model(tf.zeros((1, 256, 256, 3)), training=False)
    assert tuple(y.shape) == (1, 256, 256, 1)


def test_ablation_shapes():
    for ablation in ["no_hierarchical", "no_spinal", "no_fusion", "no_zf"]:
        model = build_spinal_zf(input_shape=(256, 256, 3), ablation=ablation)
        y = model(tf.zeros((1, 256, 256, 3)), training=False)
        assert tuple(y.shape) == (1, 256, 256, 1)
