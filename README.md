# Spinal ZF inspired colorectal polyp segmentation — reproducible reconstruction

This repository implements a runnable TensorFlow/Keras reconstruction of **A Spinal ZF-Inspired Deep Learning Framework for Accurate and Real-Time Colorectal Polyp Segmentation**. It is **not the unreleased authors' original code**. The supplied paper's Figures 1–4 conflict with each other, and several printed results violate segmentation identities. The choices below are explicit reconstruction decisions, not assertions about what the original authors trained.

**Do not use the audited conditional limits or synthetic smoke-test numbers as experimental results.** Train on the true datasets and retain the generated predictions, split manifests and logs.

## 1. Quick start (Google Colab or local)

For Colab, extract this ZIP and open the included `Spinal_ZF_Colab.ipynb`. The notebook orchestrates the exact same scripts and never invents scores. Use a GPU runtime; full 256×256 training at batch 16 may require substantial GPU memory. Reduce batch size for hardware constraints (then use that same setting for every compared model and document it).

Local installation (Python 3.10–3.12, TensorFlow-supported platform):

```bash
python -m pip install -r requirements.txt
python audit_manuscript.py --output audit_outputs
python -m unittest discover -s tests -p "test_*.py"
python tests/smoke_pipeline.py
```

The smoke test trains at 32×32 with reduced channels and one epoch on temporary artificial shapes; it checks software operation, not scientific performance, and deletes those temporary data/results. All research runs should use real inputs, a locked manifest and measured outputs. TensorFlow CPU 2.19.1 / Python 3.12 was used to check the software; GPU-specific behavior and full benchmark training are not verified.

## 2. Prepare actual datasets

Use the dataset providers' official releases (respect licenses and hospital policies).

- CVC-ClinicDB: 612 images, video/patient groups where available. https://polyp.grand-challenge.org/CVCClinicDB/
- CVC-ColonDB: the manuscript states 300 images (the original SD release); other benchmark collections contain 380. Use the exact release, record its count/version. See https://pmc.ncbi.nlm.nih.gov/articles/PMC11458519/ and https://www.cs.ucl.ac.uk/staff/D.Stoyanov/colon_cvc.htm
- ETIS-LaribPolypDB: 196 images. https://polyp.grand-challenge.org/ETIS-LaribPolypDB/
- Kvasir-SEG: 1,000 image-mask pairs. https://datasets.simula.no/kvasir-seg/

There are no datasets or pretrained weights included. Rearrange/copy files into the following structure (same image/mask stem; mask suffix _mask, _gt or _segmentation also supported). TIFF/PNG/JPEG/BMP accepted. Binary masks should be single foreground/background masks.

```text
data/
  CVC-ClinicDB/
    images/0001.png
    masks/0001.png
  CVC-ColonDB/images/...
  CVC-ColonDB/masks/...
  Kvasir-SEG/images/...
  Kvasir-SEG/masks/...
  ETIS-LARIB/images/...
  ETIS-LARIB/masks/...
```

Create a CSV (example schema, not actual patient IDs):

```csv
image,group
CVC-ClinicDB/images/0001.png,verified_video_001
CVC-ClinicDB/images/0002.png,verified_video_001
```

Use genuine patient or video groups for **all** images. Do not derive true patient identities from filename guesses. If metadata really is unavailable, exploratory image-level splits are possible only with explicit `--allow-image-level` in both preparation and training; report potential leakage and do not claim patient-level independence. Check near-duplicate frames manually. Exact decoded-image duplicates across splits/datasets are rejected.

```bash
python prepare_manifest.py --data-root data --groups groups.csv --output manifest.csv
```

The corrected default split is approximately 80% train / 10% validation / 10% test, independently for each dataset, using **disjoint groups**. This retains the paper's intended 90% development / 10% test design and adds validation within the development partition. Actual counts can differ because of group sizes. The script prints the counts and stores file SHA-256 checksums. Keep the manifest fixed across all models and seeds. For an existing verified manifest, use columns `dataset,image,mask,group,split,group_source`, optionally `image_sha256,mask_sha256`. All paths must be relative to `data`; split = train/val/test.

## 3. Train the reconstructed full model

```bash
python run_experiment.py --data-root data --manifest manifest.csv --dataset CVC-ClinicDB --model full --seed 42 --batch 16 --epochs 50
```

The default input is RGB 256×256, normalized [0,1]. Masks use nearest-neighbor resizing. Training augmentation: paired horizontal/vertical flips, rotation ±15°, image brightness ±10%; no test augmentation. Default optimizer Adam with initial learning rate 1e-4, maximum 50 epochs, batch 16, early stopping patience 10, LR halved after 4 validation plateau epochs (assumption), BCE + soft Dice loss. Best checkpoint is selected solely from validation loss. Fixed threshold 0.5 (explicit assumption; no test tuning).

### Consistent model reconstruction

| Stage | Output (H×W×C, default) |
|---|---|
| Input | 256×256×3 |
| Initial Conv/BN/ReLU | 256×256×64 |
| Hierarchy stage 1 (stride 2) | 128×128×128 |
| Hierarchy stage 2 (stride 2) | 64×64×256 |
| Bottleneck (stride 2) | 32×32×256 |
| Two spatial SpinalNet blocks | 32×32×256 |
| Aligned hierarchy concatenated with spinal output | 32×32×512 |
| 1×1 projection and residual add | 32×32×256 |
| Custom ZF-inspired pair of convolutions | 32×32×256 |
| Decoder 1 (with skip) | 64×64×128 |
| Decoder 2 (with skip) | 128×128×64 |
| Decoder 3 (with skip) | 256×256×32 |
| Sigmoid probability | 256×256×1 |

The SpinalNet block uses two channel subsets a,b of width C/2, where h1=Conv1×1(a), h2=Conv1×1(concat(b,h1)), output=concat(h1,h2). BN/ReLU follow the transforms. This is a spatial, per-pixel gradual-input adaptation rather than the ambiguous image-flattening classification head in the manuscript. The ZF-inspired refinement is a custom two-3×3-convolution block. No ENet, mean filter, SURF/HOG/WLD-DWT or other unsupported handcrafted/ROI branch is assumed. These omissions must be disclosed in any revised method/architecture figures. Export real model shapes and a Graphviz diagram:

```bash
python export_architecture.py --model full --output architecture
```

The default reconstructed model has **3,346,657 total parameters**, **27.275558912 GFLOPs** by the Conv2D/Dense-only 2 FLOPs/MAC convention, and **12.7665 MiB** of float32 parameter storage. These are implementation-derived, not the original manuscript's unverified 3.67M / 24.85 GFLOPs. The FLOP count excludes BN, activations, pooling, resizing and runtime overhead; the activation sum is an accounting estimate, not runtime peak memory.

## 4. Run baselines and independent single-component ablations

Ablations: full, no_hierarchy (replace the two 3×3 hierarchical convolutions with spatially matching 1×1 projections), no_spinal (bypass both blocks), no_fusion (bypass residual fusion), no_zf (bypass refinement). Same split, loss and optimization; do not treat these as cumulatively added components.

Included comparison **adaptations**: U-Net, Attention U-Net, ResU-Net, compact DeepLabV3+-inspired ASPP+decoder. They are runnable matched-protocol local architectures, **not official original implementations or published results**. MKDC-Net, FA-Net, DDA-Net, HS-Net, CFA-Net, Pra-Net and Polyp-PVT are not reconstructed by guessing their details. Use their official released code, re-train on the fixed manifests, and apply this common evaluator if claiming matched experiments; otherwise report source-specific benchmark rows in a separate clearly labeled table.

```bash
# 4 datasets × 9 models × 3 seeds = 108 independent training runs (costly).
python run_suite.py --data-root data --manifest manifest.csv --seeds 42 43 44 --batch 16
# Run a smaller subset first:
python run_suite.py --data-root data --manifest manifest.csv --datasets CVC-ClinicDB --models full no_hierarchy no_spinal no_fusion no_zf --seeds 42
```

Use --resume to skip compatible completed runs (partial/failed runs require a fresh run directory). Use 3+ seeds for variability. Optional external zero-shot evaluation, training/validation on one dataset and testing the entire other dataset (no target tuning):

```bash
python run_experiment.py --data-root data --manifest manifest.csv --dataset CVC-ClinicDB --external-test ETIS-LARIB --model full --seed 42
```

## 5. Correct numerical values and all data-driven figures

```bash
python audit_manuscript.py --output audit_outputs
python plot_results.py --runs runs --output paper_outputs
python paired_tests.py --runs runs --output paper_outputs/paired_dice_tests.csv
```

**Audit files** include all 48 printed performance rows and 20 ablation pairs with exact conditional ceilings/floors, explicitly marked unverified. Audited ETIS-LARIB proposed row: given P=.97 and R=.88, macro Dice ≤ .92281081, IoU in [.85,.88] (exact printed input values). If P and R were pooled instead, Dice=.92281081 and IoU=.85668406; those do not automatically replace macro averages. The audit flags 22 performance rows and eight ablation pairs, even allowing nearest 0.01 rounding. Original PraNet source scores are in `audit/published_pranet_reference.csv`; their protocol differs and they are intentionally **not** merged into measured comparison tables. https://arxiv.org/pdf/2006.11392

**Measured results** derive from actual binary masks at the recorded threshold. Per-image Dice=2TP/(2TP+FP+FN), IoU=TP/(TP+FP+FN), precision=TP/(TP+FP), recall=TP/(TP+FN); means across images. Both GT and prediction empty: all overlap metrics 1; only one empty: all 0. All necessary macro inequalities are automatically validated. PR/ROC/AUC/AP use continuous pooled pixel scores (not the macro metrics). Cluster bootstrap CIs use declared groups; image-level group CIs are not patient-level. Paired Wilcoxon tests operate on group-averaged differences averaged over matched seeds, with Holm adjustment. Use only when group identities and protocol are dependable.

Per run (runs/DATASET/MODEL/seed-X):
- config.json, used_manifest.csv, model_summary.txt, complexity.json, best.keras, history.csv;
- per_image_metrics.csv (TP/FP/FN/TN, exact image paths and group IDs);
- predictions/ (GT, predicted mask and probability maps);
- curves.npz (pooled PR/ROC data);
- latency.csv, summary.json and summary.csv;
- qualitative predictions (first and worst-Dice test image), true Grad-CAM and real stage activations for full architecture.

Filenames in paper_outputs:
- main_performance.csv / aggregated_results.csv, model_complexity.csv, headline_means.json;
- ablation_dice.csv / ablation_iou.csv and corresponding bar plots;
- heatmap and per-dataset comparison charts;
- per-dataset actual training/validation curves and held-out PR/ROC.
They use completed measured runs only. Missing baselines stay absent. The first and worst qualitative examples are deterministic; feature activations are numerical channel means with per-stage min-max normalization, not automatically evidence of causal interpretability.

**FPS:** model-only timing is batch 1, 1000 real input forward passes by default, warmup, synchronized output retrieval. End-to-end preprocessing+inference+thresholding time is also recorded (no disk output write). The device, TensorFlow version and protocol are saved. Compare FPS only under matched hardware. Do not copy the paper's 70 FPS into results.

## 6. Recover actual values from existing student predictions

If the original test predictions are available, retraining is unnecessary for Dice/IoU/precision/recall. Prepare a CSV mapping each exact test image path to its actual predicted binary PNG mask or float probability .npy file (paths relative to prediction-root). Example schema, not actual data:

```csv
image,prediction
CVC-ClinicDB/images/0001.png,0001_prob.npy
```

```bash
python evaluate_saved_predictions.py --data-root data --manifest manifest.csv --dataset CVC-ClinicDB --prediction-root original_predictions --prediction-manifest prediction_manifest.csv --model-name "Original trained model" --kind probability --output recovered_metrics
```

Use --kind mask for binary PNGs (no AP/AUC from masks); probability maps must match the evaluation resolution and original threshold. This checks exact test membership and recovers metrics directly. It does not claim the saved predictions are authentic without provenance and does not infer FPS.

## 7. Sources and limits

- Original gradual-input SpinalNet: H. M. D. Kabir et al., IEEE TAI (2023), https://doi.org/10.1109/TAI.2022.3185179
- PraNet benchmark protocol and source results: Fan et al. (2020), https://arxiv.org/pdf/2006.11392
- Polyp-PVT: Dong et al. (2023), https://doi.org/10.26599/AIR.2023.9150015
- Dataset release description: https://pmc.ncbi.nlm.nih.gov/articles/PMC11458519/

Actual corrected segmentation performance cannot be known from the Word paper alone. Run on the actual original splits and weights if accessible, or report the reconstruction as a new experiment. Any performance reported by this repository is tied to its measured run; the included audit outputs are mathematical bounds, **not** experimental replacements.
