import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import tensorflow as tf
import yaml

from models.spinal_zf import build_spinal_zf
from models.baselines import build_baseline
from src.data import make_dataset, read_split_csv
from src.losses import bce_dice_loss


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def parse_model_name(name):
    if name == "spinal_zf":
        return "spinal_zf", None
    prefix = "spinal_zf_"
    if name.startswith(prefix):
        ablation = name[len(prefix):]
        if ablation in {"no_hierarchical", "no_spinal", "no_fusion", "no_zf"}:
            return "spinal_zf", ablation
    return name, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-csv", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="spinal_zf")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--architecture-config", default=str(ROOT / "architecture.yaml"))
    ap.add_argument("--output-dir", default=str(ROOT / "runs"))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    with open(args.architecture_config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    train_df = read_split_csv(args.split_csv, args.dataset, "train")
    val_df = read_split_csv(args.split_csv, args.dataset, "validation")
    input_size = (int(config["input"]["height"]), int(config["input"]["width"]))
    batch_size = args.batch_size or int(config["training"]["batch_size"])
    epochs = args.epochs or int(config["training"]["max_epochs"])

    train_ds = make_dataset(train_df, batch_size, input_size, training=True, seed=args.seed)
    val_ds = make_dataset(val_df, batch_size, input_size, training=False, seed=args.seed)

    model_type, ablation = parse_model_name(args.model)
    if model_type == "spinal_zf":
        model = build_spinal_zf(
            input_shape=(input_size[0], input_size[1], 3),
            config=config, ablation=ablation
        )
    else:
        model = build_baseline(
            model_type, input_shape=(input_size[0], input_size[1], 3)
        )

    lr = float(config["training"]["learning_rate"])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=bce_dice_loss
    )

    run_dir = Path(args.output_dir) / args.dataset / args.model / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(checkpoint), monitor="val_loss", save_best_only=True,
            save_weights_only=False, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(config["training"]["early_stopping"]["patience"]),
            restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=float(config["training"]["reduce_lr"]["factor"]),
            patience=int(config["training"]["reduce_lr"]["patience"]),
            verbose=1
        ),
        tf.keras.callbacks.CSVLogger(str(run_dir / "history.csv")),
        tf.keras.callbacks.TensorBoard(log_dir=str(run_dir / "tensorboard")),
    ]

    start = time.time()
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=epochs,
        callbacks=callbacks, verbose=1
    )
    elapsed = time.time() - start
    # Save the final restored-best model too; best_model.keras is the selected checkpoint.
    model.save(run_dir / "final_model.keras")

    gpu_details = tf.config.list_physical_devices("GPU")
    metadata = {
        "dataset": args.dataset,
        "model": args.model,
        "seed": args.seed,
        "train_images": len(train_df),
        "validation_images": len(val_df),
        "epochs_completed": len(history.history.get("loss", [])),
        "training_seconds": elapsed,
        "parameters_total": int(model.count_params()),
        "tensorflow_version": tf.__version__,
        "gpu_devices": [d.name for d in gpu_details],
        "checkpoint": str(checkpoint),
        "architecture_config": str(Path(args.architecture_config).resolve()),
        "results_status": "actual_run_output_when_this_script_is_executed"
    }
    with open(run_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
