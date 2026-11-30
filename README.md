# Spinal ZF Reconstruction Implementation

**Status: source-code reconstruction; full dataset training and manuscript results are not yet reproduced.**

This repository contains a transparent TensorFlow/Keras reconstruction of the Spinal ZF-inspired colorectal polyp segmentation framework described in the accompanying manuscript. It was written after the paper because the original authors' source code, trained weights, split manifests, predictions and training logs were unavailable.

It is **not the unreleased authors' original code**. The implementation follows the written methodology and Equations (1)–(8) where possible. Missing architectural details are explicit assumptions in [`architecture.yaml`](architecture.yaml) and [`docs/reconstruction_assumptions.md`](docs/reconstruction_assumptions.md).

No datasets, trained checkpoints, predicted masks, probability maps, or historical training logs are included. Do not treat manuscript-reported numbers as reproduced results.

## Repository contents

- `model.py` and `models/spinal_zf.py`: reconstructed Spinal ZF-inspired segmentation model.
- `train.py` and `scripts/train.py`: root-level and full training entry points.
- `config.yaml` / `architecture.yaml`: architecture configuration and assumptions.
- `models/baselines.py`: conventional U-Net, Attention U-Net, ResU-Net and compact DeepLabV3+-style re-implementations.
- `scripts/create_manifest.py`: pair images and masks by filename stem.
- `scripts/make_splits.py`: create fixed train/validation/test manifests, using group IDs when available.
- `scripts/train.py`: train one model and save checkpoint, history and metadata.
- `scripts/evaluate.py`: generate test probability maps, binary masks, per-image metrics, summary metrics and timing.
- `scripts/predict.py`: predict on an image folder.
- `scripts/evaluate_saved_predictions.py`: recalculate metrics from saved probability maps/masks and ground truth.
- `scripts/run_matrix.py`: plan or launch model/dataset/seed runs.
- `scripts/inspect_model.py`: report the actual parameter count and best-effort TensorFlow FLOP profile.
- `scripts/statistical_tests.py`: paired Wilcoxon and paired t-tests on matched per-image scores.
- `notebooks/Spinal_ZF_Colab.ipynb`: Google Colab workflow.

## 1. Run in Google Colab

Select **Runtime → Change runtime type → T4 GPU** (or another available GPU). Then clone the repository and install dependencies:

```bash
!git clone https://github.com/aftabnoorzzu-sketch/spinal-zf-reconstruction-implementation.git
%cd spinal-zf-reconstruction-implementation
!pip install -r requirements.txt
!nvidia-smi
```

If you are running from a ZIP archive, extract it and change directory into the project folder instead.

## 2. Prepare datasets

Download the datasets from their providers and follow their usage terms:

- CVC-ClinicDB: https://polyp.grand-challenge.org/CVCClinicDB/
- CVC-ColonDB: https://www.cs.ucl.ac.uk/staff/D.Stoyanov/colon_cvc.htm
- ETIS-LARIB Polyp DB: https://polyp.grand-challenge.org/ETIS-LaribPolypDB/
- Kvasir-SEG: https://datasets.simula.no/kvasir-seg

The folder layout is not assumed. Identify the image and corresponding mask folders for each dataset. Pair files by identical filename stems:

```bash
python scripts/create_manifest.py \
  --images-dir /content/data/CVC-ClinicDB/images \
  --masks-dir /content/data/CVC-ClinicDB/masks \
  --dataset CVC-ClinicDB \
  --output datasets/manifest.csv
```

Append other datasets using `--append`. If patient/video identifiers are available, create a CSV with columns `image_stem,group_id` and pass it using `--group-map-csv`. Patient/video-aware splitting is preferable to random image splitting for video-derived datasets.

## 3. Create fixed splits

```bash
python scripts/make_splits.py \
  --manifest datasets/manifest.csv \
  --output datasets/splits/fixed_split_seed17.csv \
  --test-fraction 0.10 \
  --validation-fraction 0.10 \
  --seed 17
```

The manuscript specifies a 90:10 train:test split but does not specify a validation fraction. This code reserves 10% of the development partition for validation, yielding approximately 81% train, 9% validation and 10% test. The split manifest records the split method. If group IDs are missing, image-level splitting is used with a warning.

## 4. Inspect the architecture before training

```bash
python scripts/inspect_model.py --config architecture.yaml
```

This calculates the parameter count from the instantiated reconstructed model. It does not prove equivalence to the historical paper model. The manuscript's 3.67M parameter and 24.85 GFLOP claims remain unverified until reconciled with the actual implementation.

## 5. Train the proposed model

```bash
python scripts/train.py \
  --split-csv datasets/splits/fixed_split_seed17.csv \
  --dataset CVC-ClinicDB \
  --model spinal_zf \
  --seed 17
```

The run folder contains `best_model.keras`, `final_model.keras`, `history.csv`, TensorBoard logs and `run_metadata.json`.

## 6. Evaluate and save test outputs

```bash
python scripts/evaluate.py \
  --split-csv datasets/splits/fixed_split_seed17.csv \
  --dataset CVC-ClinicDB \
  --model-path runs/CVC-ClinicDB/spinal_zf/seed_17/best_model.keras \
  --output-dir runs/CVC-ClinicDB/spinal_zf/seed_17/test
```

This generates probability maps (`.npy`), binary masks (`.png`), per-image metrics, macro summary metrics and FPS/timing measured on the current hardware. Add `--copy-ground-truth` only if dataset terms permit redistribution of the test masks.

## 7. Ablation models

```bash
python scripts/train.py --split-csv datasets/splits/fixed_split_seed17.csv --dataset CVC-ClinicDB --model spinal_zf_no_hierarchical --seed 17
python scripts/train.py --split-csv datasets/splits/fixed_split_seed17.csv --dataset CVC-ClinicDB --model spinal_zf_no_spinal --seed 17
python scripts/train.py --split-csv datasets/splits/fixed_split_seed17.csv --dataset CVC-ClinicDB --model spinal_zf_no_fusion --seed 17
python scripts/train.py --split-csv datasets/splits/fixed_split_seed17.csv --dataset CVC-ClinicDB --model spinal_zf_no_zf --seed 17
```

Ablation definitions are documented in `architecture.yaml`. They are operational definitions for this reconstruction and must be described exactly in the paper.

## 8. Run matrix

The default matrix contains the proposed model, four included baseline re-implementations and four ablation variants. Across four datasets and three seeds this is 108 runs.

First create a dry-run plan:

```bash
python scripts/run_matrix.py \
  --split-csv datasets/splits/fixed_split_seed17.csv \
  --datasets CVC-ClinicDB CVC-ColonDB Kvasir-SEG ETIS-LARIB \
  --seeds 17 42 123
```

To execute the full matrix, add `--execute`. This is computationally expensive. Run a one-dataset pilot first and confirm that Colab runtime limits and GPU memory are sufficient.

**Important:** The manuscript comparison tables contain additional named methods (MKDC-Net, FA-Net, DDA-Net, HS-Net, CFA-Net, PraNet and Polyp-PVT). These are not implemented here. See `docs/baseline_status.md`; do not claim results for these methods until their real implementations are obtained and run.

## 9. Reproducibility and reporting

Record:
- Exact dataset release/version and download source.
- Image/mask pairing checks and any exclusions.
- Patient/video-aware split IDs where available.
- Random seeds and split manifests.
- TensorFlow, CUDA, cuDNN and GPU versions.
- Full configuration and source commit.
- Training history and selected checkpoint.
- Per-image predictions, probability maps and ground-truth references.
- Actual parameter count, FLOPs convention and measured timing.

All metrics in the paper must be regenerated from actual predictions. No reported manuscript values are hard-coded into this repository.

## 10. Code availability wording

Use only after the repository is public and the uploaded files have been checked:

> A reconstructed TensorFlow/Keras implementation of the Spinal ZF-inspired segmentation framework, together with its configuration, training and evaluation scripts, is available at https://github.com/aftabnoorzzu-sketch/spinal-zf-reconstruction-implementation. The repository documents implementation assumptions because the original source code was unavailable. Experimental outputs will be added after execution and verification.

Do not say that this repository reproduces the original historical results until the experiments have actually been rerun and verified.


## 11. Paired statistical comparison

After evaluating two models on the same test images, compare their per-image metric files:

```bash
python scripts/statistical_tests.py \
  --model-a-csv runs/CVC-ClinicDB/spinal_zf/seed_17/test/metrics_per_image.csv \
  --model-b-csv runs/CVC-ClinicDB/unet/seed_17/test/metrics_per_image.csv \
  --metric dice \
  --output runs/CVC-ClinicDB/statistical_tests/spinal_vs_unet_dice.csv
```

The paired test is valid only when the two CSVs contain the same held-out test images. Report the test choice, sample size, statistic and p-value; do not infer clinical significance from a p-value alone.


## Validation status of this package

The Python files were syntax-compiled and both YAML configurations were parsed successfully during package preparation. TensorFlow is not installed in the authoring workspace, so the model has **not** been instantiated or forward-pass tested here. Run the Colab notebook's model-inspection and one-batch smoke-test steps before starting training. A successful syntax check is not evidence of a successful model run.
