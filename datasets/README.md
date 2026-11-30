# Dataset preparation

The manuscript names four public datasets:

- CVC-ClinicDB: https://polyp.grand-challenge.org/CVCClinicDB/
- CVC-ColonDB: https://www.cs.ucl.ac.uk/staff/D.Stoyanov/colon_cvc.htm
- ETIS-LARIB Polyp DB: https://polyp.grand-challenge.org/ETIS-LaribPolypDB/
- Kvasir-SEG: https://datasets.simula.no/kvasir-seg

Download each dataset from its provider and read its licence/terms. This repository does not redistribute the datasets.

For each dataset, identify the image and corresponding binary mask folders. Match pairs by filename stem. If patient/video grouping information is available, create a CSV with columns `image_stem,group_id` and pass it to `create_manifest.py`. This helps avoid leakage between frames from the same patient/video.

Example:

```bash
python scripts/create_manifest.py \
  --images-dir /content/data/CVC-ClinicDB/images \
  --masks-dir /content/data/CVC-ClinicDB/masks \
  --dataset CVC-ClinicDB \
  --output datasets/manifest.csv
```

Append the next dataset with `--append`. Then create fixed splits:

```bash
python scripts/make_splits.py \
  --manifest datasets/manifest.csv \
  --output datasets/splits/fixed_split_seed17.csv \
  --test-fraction 0.10 \
  --validation-fraction 0.10 \
  --seed 17
```

The manuscript states 90:10 train:test but does not define a validation split. This implementation reserves 10% of the development partition for validation, yielding approximately 81:9:10 overall. If group IDs are absent, the script falls back to image-level splitting and prints a warning. For CVC-ClinicDB, patient/video-aware splitting is strongly preferable if the metadata can be recovered.
