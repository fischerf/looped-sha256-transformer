#!/usr/bin/env python3
"""Run every correctness test against hashlib and keep the output as a dated protocol in evidence/tests/.

  python evidence/run_tests.py            (about 10 minutes on a laptop CPU)
  python evidence/run_tests.py limbs_k8_float32_longer_texts      only the named tests

Original network (sha256/):           test suite (26 texts), padding (251 lengths), fixed point (R, 2R, 4R),
                                      round-by-round trace of "abc", localisation of the float32 failure
Limb networks (sha256/limbs/k*):      7 texts in float64 for K = 32, 16, 8; K = 8 also in float32, and in float32 on
                                      5 longer texts (60 to 674 bytes)
"""
import datetime
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "evidence", "tests")

LIMB_CHECK = r'''
import sys, hashlib
import numpy as np
sys.path.insert(0, "external/LoopedWSP/weights/more_networks/runner")
import looped
texts = ["", "abc", "Grüße aus München — 日本語 🙂", "x" * 55, "x" * 56, "y" * 119,
         "The quick brown fox jumps over the lazy dog"]
for k in (32, 16, 8):
    net, tok = looped.load(f"sha256/limbs/k{k}"), looped.load_tokenizer(f"sha256/limbs/k{k}")
    for dt in ([np.float64, np.float32] if k == 8 else [np.float64]):
        ok = 0
        for t in texts:
            T = looped.tokens(net, tok, t)
            out = looped.emit(net, looped.forward_numpy(net, T, looped.loops(net["cfg"]["loops"], len(T)), dt))
            good = out == hashlib.sha256(t.encode()).hexdigest()
            ok += good
            print(f"K={k} {dt.__name__}: {len(t.encode()):4d} B {'ok' if good else 'WRONG'} {out}")
        print(f"K={k} {dt.__name__}: {ok} of {len(texts)} correct")
'''

LIMB_LONG = r'''
import sys, hashlib, random
import numpy as np
sys.path.insert(0, "external/LoopedWSP/weights/more_networks/runner")
import looped
net, tok = looped.load("sha256/limbs/k8"), looped.load_tokenizer("sha256/limbs/k8")
ok = 0
lengths = (60, 65, 131, 269, 674)
for n in lengths:                                  # one pseudo-random printable message per length, seed = length
    rng = random.Random(n)
    t = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,") for _ in range(n))
    T = looped.tokens(net, tok, t)
    out = looped.emit(net, looped.forward_numpy(net, T, looped.loops(net["cfg"]["loops"], len(T)), np.float32))
    good = out == hashlib.sha256(t.encode()).hexdigest()
    ok += good
    print(f"K=8 float32: {len(t.encode()):4d} B {'ok' if good else 'WRONG'} {out}", flush=True)
print(f"K=8 float32, longer texts: {ok} of {len(lengths)} correct")
'''

TESTS = [
    ("original_suite_26_texts", [sys.executable, "sha256/check.py"]),
    ("original_padding_251_lengths", [sys.executable, "sha256/check.py", "--padding"]),
    ("original_fixed_point_R_2R_4R", [sys.executable, "sha256/check.py", "--fixed-point"]),
    ("original_trace_abc", [sys.executable, "sha256/check.py", "--trace", "abc"]),
    ("original_localize_float32", [sys.executable, "sha256/experiments/localize.py", "--dtype", "float32"]),
    ("original_localize_float64", [sys.executable, "sha256/experiments/localize.py", "--dtype", "float64"]),
    ("limbs_k32_k16_k8_float64_and_k8_float32", [sys.executable, "-c", LIMB_CHECK]),
    ("limbs_k8_float32_longer_texts", [sys.executable, "-c", LIMB_LONG]),
]


def main():
    os.makedirs(OUT, exist_ok=True)
    day = datetime.date.today().isoformat()
    head = subprocess.run(["git", "-C", ROOT, "log", "-1", "--format=%H"], capture_output=True, text=True).stdout.strip()
    for name, cmd in TESTS:
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        t0 = datetime.datetime.now()
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        dt = (datetime.datetime.now() - t0).total_seconds()
        text = (f"# {name}\n# command: {' '.join(c if '\n' not in c else '<inline script>' for c in cmd[1:])}\n"
                f"# commit: {head}\n# started: {t0.isoformat(timespec='seconds')}  duration: {dt:.0f} s  "
                f"exit code: {p.returncode}\n\n{p.stdout}{p.stderr}")
        open(os.path.join(OUT, f"{day}_{name}.txt"), "w", encoding="utf-8").write(text)
        print(f"{name}: exit {p.returncode}, {dt:.0f} s", flush=True)


if __name__ == "__main__":
    main()
