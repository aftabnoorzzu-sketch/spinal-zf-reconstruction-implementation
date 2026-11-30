# Baseline implementation status

The manuscript's complexity-analysis text states that U-Net, Attention U-Net, ResU-Net and DeepLabV3+ were re-implemented by the study authors, while MKDC-Net, FA-Net, DDA-Net, HS-Net, CFA-Net, PraNet and Polyp-PVT were not available to the authors for direct complexity measurement.

This repository includes transparent conventional re-implementations of:

- U-Net
- Attention U-Net
- ResU-Net
- A compact DeepLabV3+-style model

These are not official author releases and are not guaranteed to match the exact competing_models.py implementation mentioned in the manuscript. Their architecture and training settings must be documented in the revised paper.

The following named methods are NOT implemented in this initial repository:

- MKDC-Net
- FA-Net
- DDA-Net
- HS-Net
- CFA-Net
- PraNet
- Polyp-PVT

Do not assign results to these methods using another network under their names. To include them in a fair comparison, obtain their official source code or implement each from its original publication and validate it separately. The manuscript's 12-model comparison table must be reconciled with the actual number of available implementations before submission.


## Reconciliation required before manuscript submission

The manuscript's performance comparison tables list more methods than the four re-implementations available for complexity measurement. The reviewer should not be told that this repository reproduces all rows. Obtain and run the remaining methods' actual implementations, or revise the comparison tables and claims to include only methods that can be independently evaluated under a documented protocol.
