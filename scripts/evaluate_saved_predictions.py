import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import binary_segmentation_metrics


def read_gray(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser(description="Recalculate metrics from saved prediction and ground-truth files.")
    ap.add_argument("--pairs-csv", required=True,
                    help="CSV columns: image_id, prediction_path, ground_truth_path; prediction may be .npy or image.")
    ap.add_argument("--output", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()
    frame = pd.read_csv(args.pairs_csv)
    required = {"image_id", "prediction_path", "ground_truth_path"}
    if not required.issubset(frame.columns):
        raise ValueError(f"CSV must contain {sorted(required)}")
    rows = []
    for row in frame.itertuples(index=False):
        pred_path = Path(row.prediction_path)
        prob = np.load(pred_path) if pred_path.suffix.lower() == ".npy" else read_gray(pred_path)
        gt = read_gray(row.ground_truth_path)
        if prob.shape != gt.shape:
            raise ValueError(f"Shape mismatch for {row.image_id}: prediction {prob.shape}, GT {gt.shape}")
        rows.append({"image_id": row.image_id,
                     **binary_segmentation_metrics(gt, prob, args.threshold)})
    result = pd.DataFrame(rows)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    summary = {m: {"mean": float(result[m].mean()),
                   "std": float(result[m].std(ddof=1)) if len(result) > 1 else 0.0}
               for m in ["dice", "iou", "precision", "recall"]}
    print("Per-image results:", out)
    print("Macro summary:", summary)


if __name__ == "__main__":
    main()
