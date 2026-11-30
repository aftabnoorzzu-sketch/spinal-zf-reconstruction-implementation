import argparse
import subprocess
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = [
    "spinal_zf", "unet", "attention_unet", "resunet", "deeplabv3plus",
    "spinal_zf_no_hierarchical", "spinal_zf_no_spinal",
    "spinal_zf_no_fusion", "spinal_zf_no_zf"
]


def main():
    ap = argparse.ArgumentParser(description="Create or execute a reproducible model/dataset/seed run matrix.")
    ap.add_argument("--split-csv", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 123])
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--output-root", default=str(ROOT / "runs"))
    ap.add_argument("--execute", action="store_true", help="Actually launch training; otherwise only write plan.")
    args = ap.parse_args()

    rows = []
    for dataset in args.datasets:
        for model in args.models:
            for seed in args.seeds:
                rows.append({"dataset": dataset, "model": model, "seed": seed})
    plan = pd.DataFrame(rows)
    outroot = Path(args.output_root)
    outroot.mkdir(parents=True, exist_ok=True)
    plan_path = outroot / "planned_runs.csv"
    plan.to_csv(plan_path, index=False)
    print(f"Planned {len(plan)} runs. Matrix saved to {plan_path}")
    if not args.execute:
        print("Dry run only. Add --execute to launch training.")
        return

    for row in rows:
        cmd = [
            sys.executable, str(ROOT / "scripts" / "train.py"),
            "--split-csv", args.split_csv,
            "--dataset", row["dataset"],
            "--model", row["model"],
            "--seed", str(row["seed"]),
            "--output-dir", str(outroot)
        ]
        print("RUN:", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
        run_dir = outroot / row["dataset"] / row["model"] / f"seed_{row['seed']}"
        subprocess.run([
            sys.executable, str(ROOT / "scripts" / "evaluate.py"),
            "--split-csv", args.split_csv,
            "--dataset", row["dataset"],
            "--model-path", str(run_dir / "best_model.keras"),
            "--output-dir", str(run_dir / "test"),
        ], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
