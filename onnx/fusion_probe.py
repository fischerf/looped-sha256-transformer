#!/usr/bin/env python3
"""Why the original network fails in onnxruntime-node at the levels "all" and "extended".

Runs the fixed suite of check_onnx.py (17 messages) with 1 thread and no graph optimization, so that the graph is run
as given:
  1. the original network's graph unchanged
  2. the same graph with q / sqrt(dk) replaced by q * (1 / sqrt(dk))
  3. the graph as onnxruntime-node optimized it (saved with examples/node/save_optimized.mjs), if given

  node examples/node/save_optimized.mjs <model> <optimized.onnx>          (in a folder with onnxruntime-node installed)
  python onnx/fusion_probe.py <model> [--optimized <optimized.onnx>]
"""
import argparse
import collections
import hashlib
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper as NH

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_onnx import SUITE  # noqa: E402


def run(model_bytes):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.intra_op_num_threads = 1
    so.log_severity_level = 3
    s = ort.InferenceSession(model_bytes, so, providers=["CPUExecutionProvider"])
    return sum(bytes(s.run(None, {"message": np.frombuffer(m, dtype=np.uint8)})[0]).decode("ascii", "replace")
               == hashlib.sha256(m).hexdigest() for m in SUITE)


def ops(model):
    c = collections.Counter()

    def walk(g):
        for n in g.node:
            c[(n.domain or "ai.onnx") + ":" + n.op_type] += 1
            for at in n.attribute:
                if at.g.node:
                    walk(at.g)
    walk(model.graph)
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--optimized")
    a = ap.parse_args()
    print(f"onnxruntime {ort.__version__} (Python); 1 thread, no graph optimization; {len(SUITE)} messages")

    m = onnx.load(a.model)
    print(f"1. unchanged graph: {run(m.SerializeToString())}/{len(SUITE)}")

    inits = {t.name: t for t in m.graph.initializer}
    body = [n for n in m.graph.node if n.op_type == "Loop"][0].attribute[0].g
    changed = 0
    for node in body.node:
        if node.op_type == "Div" and ".q_scaled" in node.name:
            val = float(NH.to_array(inits[node.input[1]]).reshape(-1)[0])
            name = node.input[1] + ".reciprocal"
            m.graph.initializer.append(NH.from_array(np.asarray(1.0 / val, dtype=NH.to_array(inits[node.input[1]]).dtype),
                                                     name))
            node.op_type, node.input[1] = "Mul", name
            changed += 1
    print(f"2. q * (1/sqrt(dk)) instead of q / sqrt(dk), {changed} nodes: {run(m.SerializeToString())}/{len(SUITE)}")

    if a.optimized:
        o = onnx.load(a.optimized)
        fused = {k: v for k, v in ops(o).items() if k.startswith("com.microsoft")}
        print(f"3. graph optimized by onnxruntime-node ({fused}): {run(o.SerializeToString())}/{len(SUITE)}")


if __name__ == "__main__":
    main()
