#!/usr/bin/env python3
"""Cross-check of the audit's float32 verdicts (E) with the generic runner's OWN float32 backend.

Background (2026-11-27): audit_wsp.py computes float32 with the query scaled first, (q / sqrt(dk)) k^T. The runner's
numpy32 backend scales the scores after the product, (q k^T) * (1 / sqrt(dk)), as a fused GPU kernel does. For the
SHA-256 network K = 16 that one difference decides whether float32 is exact (sha256/experiments/float32_backends.py).
So the audit's "exact in float32" is checked here a second time, for the six LoopedWSP networks in the generic
runner's format, with looped.run(..., backend="numpy32") against backend="numpy" on each network's example input.
The eight networks of weights/run.py have no float32 path of their own; for them the audit's float32 is the only one.

  python audit/verify_float32_runner.py [--nets clrs_lcs_length clrs_scc ...]      -> prints a table; save the output
"""
import argparse
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "external", "LoopedWSP", "weights", "more_networks", "runner"))
import looped  # noqa: E402

NETS = ["clrs_lcs_length", "clrs_scc", "clrs_mst_prim", "planbench_blocksworld", "satlib", "planbench_logistics"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", default=NETS)
    a = ap.parse_args()
    print("| Network | runner numpy32 against runner numpy (float64) | seconds |\n|---|---|---:|", flush=True)
    for name in a.nets:
        path = os.path.join(ROOT, "external", "LoopedWSP", "weights", "more_networks", name)
        net, tok = looped.load(path), looped.load_tokenizer(path)
        text = open(os.path.join(path, "example_input.txt"), encoding="utf-8", newline="").read()
        t0 = time.time()
        ref = looped.run(net, tok, text, backend="numpy")[0]
        out = looped.run(net, tok, text, backend="numpy32")[0]
        print(f"| {name} | {'identical' if out == ref else 'DIFFERS'} | {time.time() - t0:.0f} |", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
