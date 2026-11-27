#!/usr/bin/env python3
"""Does an exported model give the right digest in this ONNX Runtime, at every graph-optimization level and with 1
or all threads? Messages: the fixed suite of check_onnx.py (17 messages). The same matrix for Node.js is
examples/node/runtime_matrix.mjs.

  python onnx/runtime_matrix.py onnx/models/*.onnx --json onnx/results/runtime_matrix_python_<ortversion>.json
"""
import argparse
import hashlib
import json
import os
import platform
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_onnx import SUITE  # noqa: E402

LEVELS = {"all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL, "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
          "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC, "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args()
    print(f"onnxruntime {ort.__version__} (Python {platform.python_version()}, {platform.platform()}); "
          f"{len(SUITE)} messages per cell", flush=True)
    rows = []
    for model in a.models:
        for threads in (0, 1):
            for level, lv in LEVELS.items():
                so = ort.SessionOptions()
                so.intra_op_num_threads, so.graph_optimization_level = threads, lv
                row = {"model": os.path.basename(model), "threads": threads, "optimization": level}
                try:
                    s = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
                    ok = [bytes(s.run(None, {"message": np.frombuffer(m, dtype=np.uint8)})[0]).decode("ascii", "replace")
                          == hashlib.sha256(m).hexdigest() for m in SUITE]
                    row.update(correct=sum(ok), total=len(ok))
                    txt = f"{sum(ok)}/{len(ok)}"
                except Exception as e:                       # e.g. a kernel missing for float64
                    row["error"] = str(e).splitlines()[0][:300]
                    txt = "ERROR " + row["error"][:100]
                rows.append(row)
                print(f"{row['model']:26s} threads {threads}  {level:9s} {txt}", flush=True)
    if a.json:
        json.dump({"runtime": "onnxruntime (Python) " + ort.__version__, "python": platform.python_version(),
                   "messages": len(SUITE), "rows": rows}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
