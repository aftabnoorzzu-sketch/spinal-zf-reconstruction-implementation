# Experiment execution checklist

## Before training
- [ ] Download datasets from official providers and record release/version.
- [ ] Confirm image-mask pairs visually and programmatically.
- [ ] Obtain patient/video grouping IDs where available.
- [ ] Create and freeze split CSV files.
- [ ] Run `scripts/inspect_model.py` and archive its output.
- [ ] Run one forward/backward pass and one-epoch smoke test.
- [ ] Confirm GPU model, TensorFlow version and available memory.

## Pilot
- [ ] Train the proposed model on one dataset and one seed.
- [ ] Confirm loss decreases and checkpoint is saved.
- [ ] Evaluate test set once; do not tune on the test set.
- [ ] Inspect probability maps and binary masks.
- [ ] Confirm all metrics are calculated from the saved predictions.
- [ ] Measure FPS on the actual Colab GPU.

## Full experiments
- [ ] Run all pre-registered model/dataset/seed combinations.
- [ ] Preserve logs and checkpoints.
- [ ] Run ablations with identical splits and training settings.
- [ ] Recalculate mean and standard deviation across seeds.
- [ ] Perform paired statistical tests on per-image scores where justified.
- [ ] Rebuild every paper table and figure from generated CSV files.

## GitHub release
- [ ] Remove raw datasets unless redistribution is explicitly permitted.
- [ ] Upload source, config, notebook, split manifests (if permissible), logs and results.
- [ ] Add a README with exact commands and environment versions.
- [ ] Tag a release/commit and cite that immutable version in the manuscript.
- [ ] Do not upload synthetic/demo values as experimental results.
