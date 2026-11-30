import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import tensorflow as tf
from models.spinal_zf import SpinalRefinementBlock  # registers the custom Keras layer
from PIL import Image

from src.data import make_dataset, read_split_csv
from src.metrics import binary_segmentation_metrics


def main():
    ap = argparse.ArgumentParser(description="Evaluate a trained model and save test predictions.")
    ap.add_argument("--split-csv", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--copy-ground-truth", action="store_true",
                    help="Copy test masks into output folder only if dataset licence permits redistribution.")
    ap.add_argument("--timed-iterations", type=int, default=1000)
    ap.add_argument("--warmup-iterations", type=int, default=50)
    args = ap.parse_args()

    frame = read_split_csv(args.split_csv, args.dataset, "test")
    ds = make_dataset(frame, args.batch_size, (256, 256), training=False, include_paths=True)
    model = tf.keras.models.load_model(args.model_path, compile=False)

    out = Path(args.output_dir)
    prob_dir = out / "probability_maps"
    mask_dir = out / "predicted_masks"
    gt_dir = out / "ground_truth_masks"
    prob_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    if args.copy_ground_truth:
        gt_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for (images, masks), paths in ds:
        probs = model(images, training=False).numpy()
        true = masks.numpy()
        paths = paths.numpy()
        for i in range(len(probs)):
            image_path = paths[i].decode("utf-8")
            stem = Path(image_path).stem
            gt = true[i, ..., 0]
            prob = probs[i, ..., 0]
            pred = (prob >= args.threshold).astype(np.uint8)
            metrics = binary_segmentation_metrics(gt, prob, args.threshold)
            np.save(prob_dir / f"{stem}.npy", prob.astype(np.float32))
            Image.fromarray((pred * 255).astype(np.uint8)).save(mask_dir / f"{stem}.png")
            if args.copy_ground_truth:
                mask_source = frame.loc[frame["image_path"] == image_path, "mask_path"].iloc[0]
                raw_gt = np.asarray(Image.open(mask_source).convert("L").resize((256, 256), Image.Resampling.NEAREST))
                Image.fromarray(raw_gt).save(gt_dir / f"{stem}.png")
            rows.append({
                "image_path": image_path,
                "probability_map": str((prob_dir / f"{stem}.npy").resolve()),
                "predicted_mask": str((mask_dir / f"{stem}.png").resolve()),
                **metrics
            })

    per_image = pd.DataFrame(rows)
    per_image.to_csv(out / "metrics_per_image.csv", index=False)
    summary = {}
    for metric in ["dice", "iou", "precision", "recall"]:
        summary[metric + "_mean"] = float(per_image[metric].mean())
        summary[metric + "_std"] = float(per_image[metric].std(ddof=1)) if len(per_image) > 1 else 0.0
    summary.update({
        "n_test_images": int(len(per_image)),
        "threshold": args.threshold,
        "model_path": str(Path(args.model_path).resolve()),
        "dataset": args.dataset,
        "metrics_averaging": "per_image_macro_average",
        "status": "computed_from_saved_model_predictions"
    })
    with open(out / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Batch-1 latency benchmark; materialize .numpy() to synchronize device execution.
    sample = tf.zeros((1, 256, 256, 3), dtype=tf.float32)
    for _ in range(args.warmup_iterations):
        _ = model(sample, training=False).numpy()
    start = time.perf_counter()
    for _ in range(args.timed_iterations):
        _ = model(sample, training=False).numpy()
    elapsed = time.perf_counter() - start
    timing = {
        "gpu_devices": [d.name for d in tf.config.list_physical_devices("GPU")],
        "tensorflow_version": tf.__version__,
        "batch_size": 1,
        "input_resolution": [256, 256],
        "warmup_iterations": args.warmup_iterations,
        "timed_iterations": args.timed_iterations,
        "total_seconds": elapsed,
        "mean_latency_ms": 1000.0 * elapsed / args.timed_iterations,
        "fps": args.timed_iterations / elapsed,
        "note": "Measured on the current runtime; do not compare as if hardware were Tesla V100 unless it is."
    }
    with open(out / "timing.json", "w", encoding="utf-8") as f:
        json.dump(timing, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
