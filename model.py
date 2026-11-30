"""Convenience import for the reconstructed Spinal ZF model."""
from models.spinal_zf import SpinalRefinementBlock, build_spinal_zf

def build_model(input_shape=(256, 256, 3), config=None, ablation=None):
    return build_spinal_zf(input_shape=input_shape, config=config, ablation=ablation)

__all__ = ["SpinalRefinementBlock", "build_spinal_zf", "build_model"]
