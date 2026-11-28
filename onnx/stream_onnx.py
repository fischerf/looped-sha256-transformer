#!/usr/bin/env python3
"""Hash a file with the streaming ONNX model, one model call per chunk (tested up to 100,000 bytes; see
onnx/README.md). Needs only numpy and onnxruntime.

  python onnx/stream_onnx.py FILE [--blocks 2] [--model onnx/models/sha256_k8_stream_f32.onnx]
  python onnx/stream_onnx.py --test 0,1,55,64,1000,5000 [--blocks 1 2] [--json out.jsonl]

The file is read chunk by chunk and never held in memory as a whole. The loop below does no SHA-256 arithmetic: it
passes the model's own output (the chaining value, 64 ASCII hex digits) back in as the next call's 'state', counts
the bits already hashed (written as 16 hex digits), and sends whole blocks as updates and the rest (0 to 63 bytes) as
the last chunk. The model does everything else: reading the hex digits, the length field, padding and compression.
--test hashes random messages, numpy.random.default_rng([seed, L, 0]) (the same bytes as message (L, 0) of
sha256/experiments/random_messages.py and sha256/limbs/stream_hash.py), and compares with hashlib.
"""
import argparse
import hashlib
import io
import json
import os
import platform
import sys
import time

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
IV_HEX = b"6a09e667bb67ae853c6ef372a54ff53a510e527f9b05688c1f83d9ab5be0cd19"


def stream_digest(session, f, blocks, log=None):
    """SHA-256 of the binary stream f; one session.run per chunk."""
    state, bits, size = IV_HEX, 0, 64 * blocks

    def call(chunk):
        nonlocal state, bits
        t0 = time.perf_counter()
        out = session.run(["digest", "loops"], {"state": np.frombuffer(state, dtype=np.uint8),
                                                "count": np.frombuffer(b"%016x" % bits, dtype=np.uint8),
                                                "chunk": np.frombuffer(chunk, dtype=np.uint8)})
        state = bytes(out[0])
        if len(state) != 64:
            raise RuntimeError(f"the model wrote {len(state)} characters, not 64")
        if log is not None:
            log.append({"bytes": [bits // 8, bits // 8 + len(chunk)], "R": int(out[1]),
                        "s": round(time.perf_counter() - t0, 3), "out": state.decode("ascii")})
        bits += 8 * len(chunk)

    while True:
        buf = f.read(size)
        while 0 < len(buf) < size:                 # a pipe may return less than asked before its end
            more = f.read(size - len(buf))
            if not more:
                break
            buf += more
        whole = len(buf) - len(buf) % 64
        if whole:
            call(buf[:whole])                      # update: whole blocks, no padding
        if len(buf) < size:                        # end of data: the rest (0..63 bytes) is the last chunk
            call(buf[whole:])
            return state.decode("ascii")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?")
    ap.add_argument("--model", default=os.path.join(HERE, "models", "sha256_k8_stream_f32.onnx"))
    ap.add_argument("--blocks", type=int, nargs="+", default=[2],
                    help="64-byte blocks per update call (1..30; 2 was fastest on our CPU)")
    ap.add_argument("--test", help="lengths of random messages, e.g. 0,1,55,64,1000")
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--threads", type=int, default=0, help="intra-op threads (0 = ONNX Runtime's default)")
    ap.add_argument("--json", help="JSON-lines result file (appended)")
    a = ap.parse_args()
    if not 1 <= min(a.blocks) <= max(a.blocks) <= 30:
        ap.error("--blocks must be between 1 and 30")
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    session = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    meta = session.get_modelmeta().custom_metadata_map
    if meta.get("mode") != "stream":
        sys.exit(f"{a.model} is not a streaming model (metadata 'mode' is not 'stream')")
    if not a.test:
        with open(a.file, "rb") as f:
            print(stream_digest(session, f, a.blocks[0]))
        return
    print(f"model {os.path.basename(a.model)} ({meta['dtype']}); onnxruntime {ort.__version__}, numpy "
          f"{np.__version__}, Python {platform.python_version()}, {platform.platform()}; threads {a.threads or 'default'}",
          flush=True)
    n_ok = n_all = 0
    for L in (int(x) for x in a.test.split(",")):
        data = np.random.default_rng([a.seed, L, 0]).integers(0, 256, L, dtype=np.uint8).tobytes()
        want = hashlib.sha256(data).hexdigest()
        for blocks in a.blocks:
            log, t0 = [], time.perf_counter()
            got = stream_digest(session, io.BytesIO(data), blocks, log)
            ok = got == want
            n_ok, n_all = n_ok + ok, n_all + 1
            row = {"model": os.path.basename(a.model), "dtype": meta["dtype"], "onnxruntime": ort.__version__,
                   "numpy": np.__version__, "threads": a.threads, "L": L, "seed": a.seed, "blocks": blocks,
                   "calls": len(log), "output": got, "correct": ok, "s": round(time.perf_counter() - t0, 3),
                   "calls_detail": log}
            print(f"L={L} blocks={blocks} calls={len(log)} {'ok' if ok else 'WRONG'} {row['s']:.1f}s "
                  f"({n_ok}/{n_all} correct)", flush=True)
            if a.json:
                with open(a.json, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
    sys.exit(0 if n_ok == n_all else 1)


if __name__ == "__main__":
    main()
