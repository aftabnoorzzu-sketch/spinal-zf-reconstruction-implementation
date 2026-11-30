import argparse
from pathlib import Path
import pandas as pd
from scipy.stats import wilcoxon, ttest_rel

def main():
    ap = argparse.ArgumentParser(description="Paired tests on per-image metrics for two models.")
    ap.add_argument("--model-a-csv", required=True)
    ap.add_argument("--model-b-csv", required=True)
    ap.add_argument("--metric", default="dice", choices=["dice", "iou", "precision", "recall"])
    ap.add_argument("--id-column", default="image_path")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    a = pd.read_csv(args.model_a_csv)[[args.id_column, args.metric]].rename(columns={args.metric: "a"})
    b = pd.read_csv(args.model_b_csv)[[args.id_column, args.metric]].rename(columns={args.metric: "b"})
    merged = a.merge(b, on=args.id_column, how="inner", validate="one_to_one").dropna()
    if len(merged) < 2:
        raise ValueError("At least two matched test images are required.")
    diff = merged["a"] - merged["b"]
    w = wilcoxon(merged["a"], merged["b"], zero_method="wilcox", alternative="two-sided")
    t = ttest_rel(merged["a"], merged["b"])
    report = pd.DataFrame([{
        "metric": args.metric,
        "matched_images": len(merged),
        "model_a_mean": merged["a"].mean(),
        "model_b_mean": merged["b"].mean(),
        "mean_paired_difference_a_minus_b": diff.mean(),
        "wilcoxon_statistic": w.statistic,
        "wilcoxon_p_value": w.pvalue,
        "paired_t_statistic": t.statistic,
        "paired_t_p_value": t.pvalue
    }])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out, index=False)
    print(report.to_string(index=False))

if __name__ == "__main__":
    main()
