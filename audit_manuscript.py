"""Recalculate mathematical audit constraints; NOT a generator of experimental replacement scores."""
from pathlib import Path
import argparse
import pandas as pd
from spinalzf.metrics import rounded_bounds,harmonic,dice_ceiling,pooled_iou
BASE=Path(__file__).resolve().parent/"audit"
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",default="audit_outputs");a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    perf=pd.read_csv(BASE/"reported_performance.csv")
    results=[]
    for row in perf.to_dict("records"):
        d,j,r,pr=[row[k] for k in ["dice","iou","recall","precision"]]
        errors=rounded_bounds(d,j,r,pr)
        row.update(dice_upper_from_reported_iou=dice_ceiling(j),
                   dice_upper_from_reported_precision_recall=harmonic(pr,r),
                   iou_lower_from_reported_precision_recall=max(0,pr+r-1),
                   iou_upper_from_reported_precision_recall=min(pr,r),
                   minimum_iou_needed_if_reported_dice_is_exact=d/(2-d),
                   pooled_dice_if_precision_recall_are_pooled=harmonic(pr,r),
                   pooled_iou_if_precision_recall_are_pooled=pooled_iou(pr,r),
                   robust_violation=bool(errors),flags=";".join(errors),
                   note="Conditional bounds only, not newly measured values; pooled identities do not replace macro means.")
        results.append(row)
    pd.DataFrame(results).to_csv(out/"performance_constraints.csv",index=False,float_format="%.8g")
    x=pd.read_csv(BASE/"reported_ablation.csv");rows=[]
    for row in x.to_dict("records"):
        d,j=row["dice"],row["iou"]
        row.update(maximum_macro_dice_if_iou_exact=dice_ceiling(j),minimum_macro_iou_if_dice_exact=d/(2-d),
                   robust_violation=(d-.005>dice_ceiling(j+.005)+1e-10 or d<j),
                   note="Conditional mathematical bound, not experimental score.")
        rows.append(row)
    pd.DataFrame(rows).to_csv(out/"ablation_constraints.csv",index=False,float_format="%.8g")
    proposed=perf[perf.model=="Proposed (Spinal ZF)"][["dice","iou","recall","precision","fps"]]
    proposed.mean().to_frame("arithmetic_mean_of_unverified_printed_values").to_csv(out/"printed_headline_means.csv")
    print(f"Performance rows: {len(results)}, robust violations: {sum(row['robust_violation'] for row in results)}")
    print(f"Ablation pairs: {len(rows)}, robust violations: {sum(row['robust_violation'] for row in rows)}")
    print("ETIS proposed bounds:",[r for r in results if r["dataset"]=="ETIS-LARIB" and r["model"].startswith("Proposed")][0])
    print("No experimental results have been modified or invented.")
if __name__=="__main__":main()
