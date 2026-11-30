import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tensorflow as tf
import yaml
from models.spinal_zf import build_spinal_zf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "architecture.yaml"))
    ap.add_argument("--output", default=str(ROOT / "model_inspection.json"))
    ap.add_argument("--ablation", default=None)
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    h, w, c = cfg["input"]["height"], cfg["input"]["width"], cfg["input"]["channels"]
    model = build_spinal_zf((h, w, c), cfg, args.ablation)
    model.summary()
    flops_total = None
    flops_note = "TensorFlow graph profiler unavailable or failed; parameter count is still exact for this instantiated model."
    try:
        from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

        @tf.function
        def inference(x):
            return model(x, training=False)

        concrete = inference.get_concrete_function(
            tf.TensorSpec([1, h, w, c], dtype=tf.float32)
        )
        frozen = convert_variables_to_constants_v2(concrete)
        graph = tf.Graph()
        with graph.as_default():
            tf.graph_util.import_graph_def(frozen.graph.as_graph_def(), name="")
            options = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
            options["output"] = "none"
            profile = tf.compat.v1.profiler.profile(graph, options=options)
        if profile is not None:
            flops_total = int(profile.total_float_ops)
            flops_note = "TensorFlow float-operation profiler; verify convention and supported ops before manuscript reporting."
    except Exception as exc:
        flops_note = f"FLOP profiling failed: {type(exc).__name__}: {exc}"

    report = {
        "model_name": model.name,
        "input_shape": [h, w, c],
        "output_shape": [h, w, 1],
        "parameters_total": int(model.count_params()),
        "trainable_parameters": int(sum(tf.keras.backend.count_params(x) for x in model.trainable_weights)),
        "non_trainable_parameters": int(sum(tf.keras.backend.count_params(x) for x in model.non_trainable_weights)),
        "tensorflow_profiled_float_ops": flops_total,
        "tensorflow_profiled_gflops": (flops_total / 1e9) if flops_total is not None else None,
        "flop_profile_note": flops_note,
        "ablation": args.ablation,
        "status": "measured_from_instantiated_reconstruction"
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
