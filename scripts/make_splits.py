import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def split_one_dataset(frame, test_fraction, val_fraction, seed, group_column):
    frame = frame.copy().reset_index(drop=True)
    groups = None
    if group_column in frame.columns and frame[group_column].notna().all():
        candidate = frame[group_column].astype(str)
        if (candidate.str.len() > 0).all() and candidate.nunique() > 1:
            groups = candidate.to_numpy()

    indices = list(range(len(frame)))
    if groups is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
        dev_idx, test_idx = next(splitter.split(indices, groups=groups))
        dev_groups = groups[dev_idx]
        val_splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed + 1)
        train_local, val_local = next(val_splitter.split(dev_idx, groups=dev_groups))
        train_idx = [dev_idx[i] for i in train_local]
        val_idx = [dev_idx[i] for i in val_local]
        split_method = "group_aware"
    else:
        dev_idx, test_idx = train_test_split(
            indices, test_size=test_fraction, random_state=seed, shuffle=True
        )
        train_idx, val_idx = train_test_split(
            dev_idx, test_size=val_fraction, random_state=seed + 1, shuffle=True
        )
        split_method = "image_level_no_group_ids"

    frame["split"] = ""
    frame.loc[train_idx, "split"] = "train"
    frame.loc[val_idx, "split"] = "validation"
    frame.loc[test_idx, "split"] = "test"
    frame["split_seed"] = seed
    frame["split_method"] = split_method
    return frame


def main():
    ap = argparse.ArgumentParser(description="Create fixed train/validation/test manifests.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--test-fraction", type=float, default=0.10)
    ap.add_argument("--validation-fraction", type=float, default=0.10,
                    help="Fraction of the development partition used for validation.")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--group-column", default="group_id")
    args = ap.parse_args()

    if not (0 < args.test_fraction < 1 and 0 < args.validation_fraction < 1):
        raise ValueError("Split fractions must be between 0 and 1.")
    frame = pd.read_csv(args.manifest)
    required = {"image_path", "mask_path", "dataset"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Manifest must contain {sorted(required)}")
    parts = []
    for dataset, group in frame.groupby("dataset", sort=True):
        split = split_one_dataset(
            group, args.test_fraction, args.validation_fraction,
            args.seed, args.group_column
        )
        parts.append(split)
        print(dataset, split["split"].value_counts().to_dict(),
              "method:", split["split_method"].iloc[0])
    out = pd.concat(parts, ignore_index=True)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"Saved split manifest: {path}")
    print("Validation is 10% of development by default; overall proportions are approximately 81/9/10.")
    if (out["split_method"] == "image_level_no_group_ids").any():
        print("WARNING: Some datasets lack group_id; image-level splitting may permit video/patient leakage.")


if __name__ == "__main__":
    main()
