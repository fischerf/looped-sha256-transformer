#!/usr/bin/env python3
"""Check exported ONNX files with ONNX Runtime (CPU) against hashlib.

Messages: a fixed suite (empty, abc, UTF-8, every padding boundary around 55/56/64 bytes and the next block), then
--random messages of random bytes with random lengths in [0, --max-len] (seeded), then --lengths (random bytes of the
given lengths, e.g. 600 1975). Every digest must equal hashlib.sha256(message).hexdigest().

With --runner, the logits are also compared with the unchanged LoopedWSP runner (numpy backend in the model's dtype)
on the fixed suite: the largest |logit difference| and the smallest readout margin are reported.

  python onnx/check_onnx.py onnx/models/sha256_k8_f32.onnx --random 50 --runner --json onnx/results/k8_f32.json
"""
import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time

import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SUITE = [b"", b"abc", "Grüße, Welt! €".encode("utf-8"), "日本語のテキスト".encode("utf-8"),
         b"The quick brown fox jumps over the lazy dog"] + \
        [bytes((i * 7 + 3) % 256 for i in range(L)) for L in (1, 54, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128)]


def runner_logits(meta, message, dtype):
    sys.path.insert(0, os.path.join(ROOT, "external", "LoopedWSP", "weights", "more_networks", "runner"))
    import looped
    net_dir = os.path.join(ROOT, meta["network"])
    net = runner_logits.cache.setdefault(net_dir, looped.load(net_dir))
    ws = int(meta["workspace_tokens"])
    T = np.asarray([(x, i, 0) for i, x in enumerate(message)] + [(256, len(message) + j, 1 + j) for j in range(ws)],
                   dtype=np.int64)
    R = looped.loops(net["cfg"]["loops"], len(T))
    return looped.forward_numpy(net, T, R, np.float64 if dtype == "float64" else np.float32)


runner_logits.cache = {}


def margin(logits):
    s = np.sort(logits, axis=1)
    return float((s[:, -1] - s[:, -2]).min())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--random", type=int, default=0, help="number of random messages")
    ap.add_argument("--max-len", type=int, default=200)
    ap.add_argument("--lengths", type=int, nargs="*", default=[], help="extra random messages of these lengths")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runner", action="store_true", help="compare logits with the runner on the fixed suite")
    ap.add_argument("--no-suite", action="store_true")
    ap.add_argument("--threads", type=int, default=0, help="intra-op threads (0 = ONNX Runtime's default: all)")
    ap.add_argument("--json")
    a = ap.parse_args()

    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map
    dtype = meta["dtype"]
    rng = random.Random(a.seed)
    msgs = [] if a.no_suite else [("suite", m) for m in SUITE]
    for _ in range(a.random):
        L = rng.randint(0, a.max_len)
        msgs.append(("random", bytes(rng.getrandbits(8) for _ in range(L))))
    for L in a.lengths:
        msgs.append(("length", bytes(rng.getrandbits(8) for _ in range(L))))

    print(f"model {os.path.basename(a.model)}: network {meta['network']}, {dtype}, {meta['weights']} weights; "
          f"onnxruntime {ort.__version__}, numpy {np.__version__}, Python {platform.python_version()}, "
          f"{platform.platform()}; intra-op threads {a.threads or 'default'}; seed {a.seed}", flush=True)
    if "warning" in meta:
        print("model warning:", meta["warning"], flush=True)
    rows, ok_all, t_all = [], 0, time.time()
    for kind, m in msgs:
        t = time.time()
        digest, logits, loops = sess.run(None, {"message": np.frombuffer(m, dtype=np.uint8)})
        dt = time.time() - t
        got, want = bytes(digest).decode("ascii", "replace"), hashlib.sha256(m).hexdigest()
        row = {"kind": kind, "bytes": len(m), "loops": int(loops), "ok": got == want, "seconds": round(dt, 3),
               "margin": margin(logits), "message_sha256": want}
        if not row["ok"]:
            row["got"] = got
        if a.runner and kind == "suite":
            ref = runner_logits(meta, m, dtype)
            row["max_abs_logit_diff_vs_runner"] = float(np.abs(ref - logits.astype(np.float64)).max())
        ok_all += row["ok"]
        rows.append(row)
        extra = (f"  max|logit diff| vs runner {row['max_abs_logit_diff_vs_runner']:.3g}"
                 if "max_abs_logit_diff_vs_runner" in row else "")
        print(f"{'ok  ' if row['ok'] else 'FAIL'} {kind:6s} {len(m):5d} B  R={int(loops):5d}  {dt:8.2f} s  "
              f"margin {row['margin']:.3g}{extra}", flush=True)
    total = time.time() - t_all
    print(f"{ok_all}/{len(rows)} correct ({total:.0f} s)")
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        json.dump({"model": os.path.basename(a.model), "metadata": meta, "onnxruntime": ort.__version__,
                   "numpy": np.__version__, "python": platform.python_version(), "seed": a.seed, "threads": a.threads,
                   "correct": ok_all, "total": len(rows), "seconds": round(total, 1), "messages": rows},
                  open(a.json, "w"), indent=1)
    sys.exit(0 if ok_all == len(rows) else 1)


if __name__ == "__main__":
    main()
