#!/usr/bin/env python3
"""Write evidence/SHA256SUMS: SHA-256 of every weight file, network config, raw result and test protocol
(and of the exported ONNX models with their check logs).

  python evidence/make_checksums.py            check later with:  python evidence/make_checksums.py --verify
"""
import hashlib
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "evidence", "SHA256SUMS")
PATTERNS = (("sha256", (".npz", "network.json", "dims.json", "tokenizer.py")),
            ("sha256/experiments", (".json",)), ("sha256/experiments/random_messages", ("",)),
            ("sha256/experiments/stream", ("",)), ("sha256/experiments/nist", ("",)), ("sha256/experiments/failure_rates", ("",)),
            ("evidence/raw", ("",)), ("evidence/tests", ("",)),
            ("evidence/environment", ("",)), ("audit", (".json",)),
            ("onnx/models", (".onnx",)), ("onnx/research_only", (".onnx",)), ("onnx/results", ("",)))


def files():
    for base, ends in PATTERNS:
        for d, _, fs in os.walk(os.path.join(ROOT, base)):
            if "__pycache__" in d or os.sep + "out" in d:
                continue
            for f in sorted(fs):
                if any(f.endswith(e) for e in ends):
                    yield os.path.relpath(os.path.join(d, f), ROOT).replace(os.sep, "/")


def digest(rel):
    return hashlib.sha256(open(os.path.join(ROOT, rel), "rb").read()).hexdigest()


if __name__ == "__main__":
    if "--verify" in sys.argv:
        bad = [l.split("  ", 1)[1] for l in open(OUT).read().splitlines() if digest(l.split("  ", 1)[1]) != l[:64]]
        print("all files match" if not bad else f"CHANGED: {bad}")
        sys.exit(1 if bad else 0)
    lines = sorted(set(f"{digest(f)}  {f}" for f in files()), key=lambda l: l[66:])
    open(OUT, "w", newline="\n").write("\n".join(lines) + "\n")
    print(f"{len(lines)} files -> {OUT}")
