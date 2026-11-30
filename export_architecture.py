"""Export actual layer shapes/parameters and a model graph (Graphviz optional)."""
import argparse,json,subprocess,shutil
from pathlib import Path
import pandas as pd
from spinalzf.models import MODEL_NAMES,build_model
from spinalzf.complexity import model_complexity
def label_tensor(t):
    return str(tuple(t.shape))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--model",choices=MODEL_NAMES,default="full")
    ap.add_argument("--size",type=int,default=256);ap.add_argument("--base",type=int,default=64)
    ap.add_argument("--baseline-base",type=int,default=32);ap.add_argument("--output",default="architecture")
    a=ap.parse_args()
    m=build_model(a.model,a.size,a.base,a.baseline_base);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    rows=[];edges=set()
    dot=["digraph model {","rankdir=LR; graph [bgcolor=white];","node [shape=box, style=rounded, fontname=Arial, fontsize=9];"]
    for layer in m.layers:
        outputs=layer.output if isinstance(layer.output,(list,tuple)) else [layer.output]
        inputs=layer.input if isinstance(layer.input,(list,tuple)) else [layer.input]
        rows.append(dict(layer=layer.name,type=type(layer).__name__,input_shapes="; ".join(label_tensor(t) for t in inputs if hasattr(t,"shape")),output_shapes="; ".join(label_tensor(t) for t in outputs),parameters=layer.count_params()))
        shape=" / ".join(label_tensor(t).replace("None, ","") for t in outputs)
        text=f"{layer.name}\\n{type(layer).__name__}\\n{shape}"
        dot.append(f'"{layer.name}" [label="{text}"];')
        for t in inputs:
            hist=getattr(t,"_keras_history",None)
            if hist is None:continue
            op=getattr(hist,"operation",None)
            if op is None:op=hist[0]
            if op.name!=layer.name:edges.add((op.name,layer.name))
    for a1,b1 in sorted(edges):dot.append(f'"{a1}" -> "{b1}";')
    dot.append("}")
    pd.DataFrame(rows).to_csv(out/"layer_shapes.csv",index=False)
    (out/"model.json").write_text(m.to_json())
    (out/"complexity.json").write_text(json.dumps(model_complexity(m),indent=2))
    with (out/"model_summary.txt").open("w") as f:m.summary(print_fn=lambda s:f.write(s+"\n"))
    (out/"network.dot").write_text("\n".join(dot))
    if shutil.which("dot"):subprocess.run(["dot","-Tsvg",str(out/"network.dot"),"-o",str(out/"network.svg")],check=True)
    print("Actual architecture exported:",out)
if __name__=="__main__":main()
