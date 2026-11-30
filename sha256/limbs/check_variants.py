#!/usr/bin/env python3
"""Correctness check of limb networks against hashlib, with the runner's own numpy forward pass.

  python sha256/limbs/check_variants.py k8_ts_rq k4_ts_rq k2_ts_rq k1_ts_rq

The 7 texts of evidence/run_tests.py (0 to 119 bytes, 1 to 3 blocks, UTF-8), in float64 and float32 (the runner's
numpy32 backend). Prints one line per text and a summary per network and format; exit code 1 if any digest is wrong.
"""
import hashlib
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "external", "LoopedWSP", "weights", "more_networks", "runner"))
import looped  # noqa: E402

TEXTS = ["", "abc", "Grüße aus München — 日本語 🙂", "x" * 55, "x" * 56, "y" * 119,
         "The quick brown fox jumps over the lazy dog"]


def main():
    names = sys.argv[1:]
    if not names:
        sys.exit(__doc__)
    bad = 0
    for name in names:
        d = os.path.join(ROOT, "sha256", "limbs", name)
        net, tok = looped.load(d), looped.load_tokenizer(d)
        for dt in (np.float64, np.float32):
            ok = 0
            for t in TEXTS:
                T = looped.tokens(net, tok, t)
                out = looped.emit(net, looped.forward_numpy(net, T, looped.loops(net["cfg"]["loops"], len(T)), dt))
                good = out == hashlib.sha256(t.encode()).hexdigest()
                ok += good
                print(f"{name} {dt.__name__}: {len(t.encode()):4d} B {'ok' if good else 'WRONG'} {out}", flush=True)
            print(f"{name} {dt.__name__}: {ok} of {len(TEXTS)} correct", flush=True)
            bad += len(TEXTS) - ok
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
