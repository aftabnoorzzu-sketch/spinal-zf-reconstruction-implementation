# Reconstruction assumptions and limitations

## Source-grounded operations

The implementation follows the written manuscript's description:

1. 256x256 RGB image input; image intensities divided by 255.
2. Initial convolutional feature extraction with convolution, batch normalization and nonlinear activation.
3. Two hierarchical stages, each using 3x3 convolution, batch normalization and ReLU.
4. Two stacked SpinalNet refinement blocks.
5. SpinalNet feature segmentation, sequential dense-style transforms and concatenation (Equations 3–6).
6. Concatenation of F2 and S2, 1x1 convolution, batch normalization and ReLU (Equation 7).
7. Residual addition with S2 (Equation 8).
8. A custom ZF-inspired convolutional refinement module. The manuscript says this is not the original Zeiler & Fergus classification network.
9. Bilinear upsampling x2, skip concatenation, two Conv-BN-ReLU layers per decoder stage, and a 1x1 sigmoid output.
10. BCE + Dice loss with equal weights.
11. Adam, learning rate 0.0001, batch size 16, maximum 50 epochs, early stopping patience 10, and ReduceLROnPlateau factor 0.5.

## Explicit implementation assumptions

The manuscript does not provide a complete layer table or exact model source. The following choices are therefore assumptions, not recovered original settings:

- Initial feature extractor uses 64 channels, 3x3 kernel, stride 1, same padding and ReLU.
- Hierarchical stages use 128 and 256 channels with stride 2. The channel/spatial sizes are suggested by Figure 2, but are not stated in the written stage descriptions.
- SpinalNet uses k=2 segments because the prose describes two fully connected transformation stages. The equations use general k and Figure 3 depicts five sections, so this is an unresolved manuscript inconsistency.
- SpinalNet Dense-equivalent operations are implemented as per-pixel 1x1 convolutions to preserve spatial coordinates. This is a practical spatially preserving interpretation, not a disclosed original implementation.
- Each SpinalNet block outputs 256 channels (128 per segment), and the two blocks use independent weights.
- ZF refinement is implemented as two 3x3 Conv-BN-ReLU layers with 256 channels. The manuscript only says "a series of convolutional transformations".
- Decoder uses two stages, with 128 and 64 channels and skips from F1 and F0.
- Random dropout augmentation is omitted because its operation and rate are not specified.
- Validation is 10% of the 90% development partition. The manuscript gives a 90:10 train:test ratio but does not specify validation.
- Probability threshold is 0.5. The manuscript does not state a threshold.
- ReduceLROnPlateau patience is 3. The manuscript gives factor 0.5 but not scheduler patience.

## Important figure/text conflicts

- Figure 2 shows two Spinal ZF fusion layers; Equations (7)–(8) and Section 3.8 define one equation-based fusion operation. This code follows the written equations.
- Figure 3 depicts five Spinal sections, a residual-block backbone and a fully connected classification-style head. The written segmentation method describes two stacked SpinalNet blocks and a spatial decoder. This code follows the written segmentation method.
- The paper's reported 3.67M parameters and 24.85 GFLOPs are marked unverified. They are not used as constraints. Run `scripts/inspect_model.py` to calculate the actual parameter count for this implementation.
- The paper's reported FPS is not carried over to Colab. FPS must be measured on the actual runtime GPU.

## Scientific interpretation

This repository is a post-publication reconstruction. It is not the original authors' unreleased code and cannot establish that the reconstructed network produced the manuscript's historical results. New runs must be described as new experiments using this reconstructed implementation. If results differ, tables, figures, claims, and conclusions in the manuscript must be revised accordingly.


## Additional spatial-size discrepancy

Figure 2 labels the SpinalNet output as 32x32x256, while the written method says that the learnable reshape/projection restores the original spatial dimensions and does not define a pooling operation at that point. This implementation preserves the F2 spatial size (64x64 under the assumed two stride-2 hierarchical stages). This is another explicit reconstruction choice that should be checked against the authors or clarified in the revised architecture diagram.
