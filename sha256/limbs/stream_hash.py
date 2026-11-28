#!/usr/bin/env python3
"""Hash data of any length with the streaming network (build_limbs.py --stream): one runner call per chunk.

  python stream_hash.py --net k8_st FILE [--blocks 1] [--backend numpy|numpy32|torch32|torch64]
  python stream_hash.py --net k8_st --test 0,1,55,56,63,64,65,128,1000 [--blocks 1 4]

The loop outside the network does no SHA-256 arithmetic: it cuts the data into chunks, passes the network's own output
(the chaining value, 64 hex digits) back in as the first 64 characters of the next call, and counts the bits already
hashed (a multiple of 512). Update chunks are `--blocks` whole blocks; the last chunk is the rest, 0 to 63 bytes. Every
call is the runner's unchanged forward pass (looped.forward_numpy / forward_torch) on the network's own tokens.
--test hashes random messages of the given lengths and compares the result with hashlib; message L is
numpy.random.default_rng([seed, L, 0]), the same bytes as message (L, 0) of ../experiments/random_messages.py.
--single hashes each message in one call (count 0, no update chunks), as the original network does; that works only
for lengths that are not a positive multiple of 64.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "external", "LoopedWSP", "weights", "more_networks", "runner"))
import looped  # noqa: E402

IV_HEX = "6a09e667bb67ae853c6ef372a54ff53a510e527f9b05688c1f83d9ab5be0cd19"


def tokenizer_module(net_dir):
    spec = importlib.util.spec_from_file_location("stream_tok", os.path.join(net_dir, "tokenizer.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def chunks(n, blocks):
    """(start, end) of the update chunks (whole blocks) and of the last chunk (n mod 64 bytes, maybe empty)."""
    body = n - n % 64
    return [(a, min(a + 64 * blocks, body)) for a in range(0, body, 64 * blocks)] + [(body, n)]


def forward(net, T, backend):
    R = looped.loops(net["cfg"]["loops"], T.shape[0])
    if backend.startswith("torch"):
        return looped.forward_torch(net, T, R, backend), R
    return looped.forward_numpy(net, T, R, np.float32 if backend == "numpy32" else np.float64), R


def hash_bytes(net, tok, data, blocks, backend, log=None, single=False):
    state = IV_HEX
    for a, b in ([(0, len(data))] if single else chunks(len(data), blocks)):
        T = np.asarray(tok.tokens_from_bytes(state, f"{8 * a:016x}", data[a:b]), dtype=np.int64)
        t0 = time.perf_counter()
        logits, R = forward(net, T, backend)
        state = looped.emit(net, logits)
        if log is not None:
            log.append({"bytes": [a, b], "R": R, "s": round(time.perf_counter() - t0, 3), "out": state})
        if len(state) != 64:
            raise RuntimeError(f"the network wrote {len(state)} characters, not 64")
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--net", default="k8_st")
    ap.add_argument("--blocks", type=int, nargs="+", default=[1], help="blocks per update chunk (1..30)")
    ap.add_argument("--backend", default="numpy", choices=looped.BACKENDS)
    ap.add_argument("--test", help="lengths of random messages, e.g. 0,1,55,64,1000")
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--single", action="store_true", help="one call per message (count 0)")
    ap.add_argument("--out", help="JSON-lines result file (appended)")
    a = ap.parse_args()
    net_dir = a.net if os.path.isabs(a.net) else os.path.join(HERE, a.net)
    net, tok = looped.load(net_dir), tokenizer_module(net_dir)
    device, torch_version = "cpu", None
    if a.backend.startswith("torch"):
        import torch
        torch_version = torch.__version__
        device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if a.test:
        jobs = [(int(x), None) for x in a.test.split(",")]
    else:
        jobs = [(None, open(a.file, "rb").read())]
    n_ok = n_all = 0
    for L, data in jobs:
        if data is None:
            data = np.random.default_rng([a.seed, L, 0]).integers(0, 256, L, dtype=np.uint8).tobytes()
        for blocks in ([None] if a.single else a.blocks):
            log = []
            t0 = time.perf_counter()
            out = hash_bytes(net, tok, data, blocks, a.backend, log, a.single)
            ok = out == hashlib.sha256(data).hexdigest()
            n_ok, n_all = n_ok + ok, n_all + 1
            row = {"net": a.net, "backend": a.backend, "device": device, "torch": torch_version, "numpy": np.__version__, "L": len(data), "seed": a.seed if a.test else None,
                   "blocks": None if a.single else blocks, "calls": len(log), "output": out, "correct": bool(ok),
                   "s": round(time.perf_counter() - t0, 3), "calls_detail": log}
            print(f"L={len(data)} blocks={blocks} calls={len(log)} {'ok' if ok else 'WRONG'} "
                  f"{row['s']:.1f}s ({n_ok}/{n_all} correct)", flush=True)
            if a.out:
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
    if not a.test:
        print(out)


if __name__ == "__main__":
    main()
