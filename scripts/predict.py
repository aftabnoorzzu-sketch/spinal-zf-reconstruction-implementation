import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import tensorflow as tf
from models.spinal_zf import SpinalRefinementBlock  # registers the custom Keras layer
from PIL import Image

EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def main():
    ap = argparse.ArgumentParser(description="Generate probability maps and binary masks for an image folder.")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    model = tf.keras.models.load_model(args.model_path, compile=False)
    image_paths = sorted(p for p in Path(args.images_dir).rglob("*")
                         if p.is_file() and p.suffix.lower() in EXTS)
    if not image_paths:
        raise RuntimeError("No images found.")
    out = Path(args.output_dir)
    (out / "probability_maps").mkdir(parents=True, exist_ok=True)
    (out / "predicted_masks").mkdir(parents=True, exist_ok=True)

    for path in image_paths:
        image = Image.open(path).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
        prob = model(array[None, ...], training=False).numpy()[0, ..., 0]
        pred = (prob >= args.threshold).astype(np.uint8)
        np.save(out / "probability_maps" / f"{path.stem}.npy", prob)
        Image.fromarray(pred * 255).save(out / "predicted_masks" / f"{path.stem}.png")
        print("Predicted:", path.name)

    print(f"Saved {len(image_paths)} predictions under {out}")


if __name__ == "__main__":
    main()
