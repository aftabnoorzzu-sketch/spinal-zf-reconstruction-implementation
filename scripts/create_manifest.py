import argparse
from pathlib import Path
import pandas as pd

EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def main():
    ap = argparse.ArgumentParser(description="Pair image and mask files by filename stem.")
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--masks-dir", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--group-map-csv", default=None,
                    help="Optional CSV with columns image_stem,group_id for patient/video-aware splits.")
    args = ap.parse_args()

    images_dir, masks_dir = Path(args.images_dir), Path(args.masks_dir)
    if not images_dir.is_dir() or not masks_dir.is_dir():
        raise NotADirectoryError("Both --images-dir and --masks-dir must exist.")

    masks = {}
    for p in masks_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in EXTS:
            if p.stem in masks:
                raise ValueError(f"Duplicate mask stem detected: {p.stem}")
            masks[p.stem] = p.resolve()

    group_map = {}
    if args.group_map_csv:
        gm = pd.read_csv(args.group_map_csv)
        if not {"image_stem", "group_id"}.issubset(gm.columns):
            raise ValueError("Group map CSV requires image_stem and group_id columns.")
        group_map = dict(zip(gm.image_stem.astype(str), gm.group_id.astype(str)))

    rows, missing = [], []
    for image in sorted(images_dir.rglob("*")):
        if not image.is_file() or image.suffix.lower() not in EXTS:
            continue
        mask = masks.get(image.stem)
        if mask is None:
            missing.append(str(image))
            continue
        rows.append({
            "image_path": str(image.resolve()),
            "mask_path": str(mask),
            "dataset": args.dataset,
            "group_id": group_map.get(image.stem, "")
        })

    if not rows:
        raise RuntimeError("No image/mask pairs found. Check folder paths and matching filename stems.")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if args.append and out.exists():
        old = pd.read_csv(out)
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(out, index=False)
    print(f"Saved {len(rows)} pairs to {out}")
    print(f"Images without matching masks: {len(missing)}")
    if missing[:5]:
        print("Examples without masks:", *missing[:5], sep="\n  ")


if __name__ == "__main__":
    main()
