#!/usr/bin/env python3
"""The NIST CAVP test vectors for SHA-256 (byte-oriented), hashed by the network with the LoopedWSP runner's own
forward pass (looped.forward_numpy / forward_torch, unchanged) and compared with the digest NIST lists.

  python nist_vectors.py --check-reference                       # the parser and the Monte Carlo loop, with hashlib
  python nist_vectors.py --net ../limbs/k8 --backend torch32 --sets short long --out nist/results/k8_torch32.jsonl
  python nist_vectors.py --net ../limbs/k8_st --stream --blocks 4 --backend torch32 --sets short long --out ...
  python nist_vectors.py --net ../limbs/k8 --backend torch32 --monte 1 --out nist/results/k8_torch32_monte.jsonl
  python nist_vectors.py --summary nist/results/*.jsonl

The vector files in nist/ are copied unchanged from NIST's shabytetestvectors.zip (nist/SOURCE.txt):
  SHA256ShortMsg.rsp  65 messages of 0..64 bytes
  SHA256LongMsg.rsp   64 messages of 163..6,400 bytes (steps of 99 bytes)
  SHA256Monte.rsp     a seed and 100 checkpoints; each checkpoint is 1,000 chained hashes of 96-byte messages
A network that hashes in one call (the original, the limb family) takes at most npos - workspace = 1,975 bytes; longer
vectors are recorded as "too long" and not run. The streaming network (--stream, build_limbs.py --stream) takes any
length: limbs/stream_hash.py cuts the message into chunks of --blocks blocks and feeds the network's output back in.

Monte Carlo (SHAVS, section 6.4): MD0 = MD1 = MD2 = Seed; for i = 3..1002: MDi = SHA(MD(i-3) || MD(i-2) || MD(i-1));
checkpoint j is MD1002, which is also the next seed. Every inner hash is checked against hashlib as it is computed, so a
wrong checkpoint also records the first wrong inner hash. The inner messages depend on the network's own outputs.

Results are appended as JSON lines; a rerun with the same --out skips what is already there (resumable, also for
Monte Carlo checkpoints). --budget-s starts no new vector or checkpoint after that many seconds.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NIST = os.path.join(HERE, "nist")
sys.path.insert(0, os.path.join(HERE, "..", "..", "external", "LoopedWSP", "weights", "more_networks", "runner"))
sys.path.insert(0, os.path.join(HERE, "..", "limbs"))
import looped  # noqa: E402
from random_messages import byte_tokens, check_byte_tokens  # noqa: E402

FILES = {"short": "SHA256ShortMsg.rsp", "long": "SHA256LongMsg.rsp", "monte": "SHA256Monte.rsp"}


def parse_rsp(path):
    """The records of a CAVP .rsp file: a list of {key: value} in file order (comments and [L = 32] skipped)."""
    recs, cur = [], {}
    for line in open(path, encoding="ascii"):
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("["):
            if cur:
                recs.append(cur)
                cur = {}
            continue
        k, _, v = line.partition("=")
        cur[k.strip()] = v.strip()
    if cur:
        recs.append(cur)
    return recs


def msg_vectors(name):
    """[(index, message bytes, NIST digest)] of the ShortMsg or LongMsg file."""
    out = []
    for i, r in enumerate(parse_rsp(os.path.join(NIST, FILES[name]))):
        n_bits = int(r["Len"])
        assert n_bits % 8 == 0, r
        msg = bytes.fromhex(r["Msg"])[: n_bits // 8]     # Len = 0 is listed as Msg = 00
        assert len(msg) == n_bits // 8
        out.append((i, msg, r["MD"].lower()))
    return out


def monte_vectors():
    """(seed bytes, [(COUNT, NIST checkpoint digest)])."""
    recs = parse_rsp(os.path.join(NIST, FILES["monte"]))
    seed = bytes.fromhex(recs[0]["Seed"])
    cps = [(int(r["COUNT"]), r["MD"].lower()) for r in recs[1:]]
    assert [c for c, _ in cps] == list(range(len(cps)))
    return seed, cps


def monte_checkpoint(sha, seed):
    """One checkpoint: 1,000 chained hashes from seed with the hash function sha (bytes -> digest bytes).
    Returns (MD1002, index i of the first inner hash that differs from hashlib or None)."""
    md = [seed, seed, seed]
    first_bad = None
    for i in range(3, 1003):
        m = md[-3] + md[-2] + md[-1]
        d = sha(m)
        if first_bad is None and d != hashlib.sha256(m).digest():
            first_bad = i
        md = [md[-2], md[-1], d]
    return md[-1], first_bad


def digest_bytes(out):
    """The network's response as 32 digest bytes; a response that is not 64 hex digits (never seen) is kept as
    its UTF-8 bytes, padded or cut to 32, so that the chain goes on and the checkpoint is counted wrong."""
    try:
        b = bytes.fromhex(out)
        if len(b) == 32:
            return b
    except ValueError:
        pass
    return out.encode()[:32].ljust(32, b"?")


def check_reference():
    n = 0
    for name in ("short", "long"):
        vs = msg_vectors(name)
        assert all(hashlib.sha256(m).hexdigest() == md for _, m, md in vs), name
        lens = [len(m) for _, m, _ in vs]
        print(f"{FILES[name]}: {len(vs)} vectors, {min(lens)}..{max(lens)} bytes, hashlib agrees on all")
        n += len(vs)
    seed, cps = monte_vectors()
    for c, md in cps:
        seed, bad = monte_checkpoint(lambda m: hashlib.sha256(m).digest(), seed)
        assert bad is None and seed.hex() == md, c
    print(f"{FILES['monte']}: {len(cps)} checkpoints, hashlib's Monte Carlo loop agrees on all")


class NetHasher:
    """bytes -> hex digest with the network, one runner call (or chunked calls with --stream)."""

    def __init__(self, net_dir, backend, stream=False, blocks=1):
        self.net, self.backend, self.stream, self.blocks = looped.load(net_dir), backend, stream, blocks
        if stream:
            import stream_hash
            self.sh, self.tok = stream_hash, stream_hash.tokenizer_module(net_dir)
            self.max_len, self.tokenizer_check = None, None
        else:
            tokenize = looped.load_tokenizer(net_dir)
            self.ws = len(tokenize(""))
            self.max_len = self.net["emb"][1].shape[0] - self.ws
            self.tokenizer_check = check_byte_tokens(tokenize, self.ws, np.random.default_rng(20261201))

    def __call__(self, msg):
        """(hex digest, number of runner calls, loops of the last call)."""
        if self.stream:
            log = []
            out = self.sh.hash_bytes(self.net, self.tok, msg, self.blocks, self.backend, log)
            return out, len(log), log[-1]["R"]
        T = np.asarray(byte_tokens(msg, self.ws), dtype=np.int64)
        R = looped.loops(self.net["cfg"]["loops"], T.shape[0])
        if self.backend.startswith("torch"):
            logits = looped.forward_torch(self.net, T, R, self.backend)
        else:
            logits = looped.forward_numpy(self.net, T, R, np.float32 if self.backend == "numpy32" else np.float64)
        return looped.emit(self.net, logits), 1, R


def read_done(path, meta):
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"meta": meta}) + "\n")
        return []
    with open(path, encoding="utf-8") as f:
        old = json.loads(f.readline())["meta"]
        for k in ("net", "backend", "stream", "blocks"):
            assert old[k] == meta[k], (k, old[k], meta[k])
        return [json.loads(l) for l in f if l.strip()]


def append(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def summary(paths):
    for p in paths:
        with open(p, encoding="utf-8") as f:
            meta = json.loads(f.readline())["meta"]
            rows = [json.loads(l) for l in f if l.strip()]
        head = f"{os.path.basename(p)}: {meta['net']} {meta['backend']} on {meta['device']}" + (
            f", stream {meta['blocks']} block(s)/call" if meta["stream"] else "")
        print(head)
        for s in ("short", "long"):
            rs = [r for r in rows if r["set"] == s]
            if not rs:
                continue
            run = [r for r in rs if "correct" in r]
            ok = [r for r in run if r["correct"]]
            skip = [r for r in rs if "correct" not in r]
            lens = [r["L"] for r in run]
            print(f"  {FILES[s]}: {len(ok)}/{len(run)} correct" + (f" ({min(lens)}..{max(lens)} bytes)" if lens else "")
                  + (f"; {len(skip)} too long for one call ({min(r['L'] for r in skip)}..{max(r['L'] for r in skip)}"
                     f" bytes), not run" if skip else "") + f"; {sum(r.get('s', 0) for r in rs):.0f} s")
            bad = [r for r in run if not r["correct"]]
            for r in bad[:5]:
                print(f"    WRONG {s} #{r['i']} L={r['L']}: {r['output']}")
            if len(bad) > 5:
                print(f"    ... and {len(bad) - 5} more wrong ({bad[5]['L']}..{bad[-1]['L']} bytes)")
        ms = [r for r in rows if r["set"] == "monte"]
        if ms:
            ok = [r for r in ms if r["correct"]]
            print(f"  {FILES['monte']}: {len(ok)}/{len(ms)} checkpoints correct (COUNT 0..{ms[-1]['count']},"
                  f" {1000 * len(ms):,} chained hashes); {sum(r['s'] for r in ms):.0f} s")
            for r in ms:
                if not r["correct"]:
                    print(f"    WRONG checkpoint {r['count']}: first wrong inner hash i = {r['first_bad_i']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-reference", action="store_true")
    ap.add_argument("--summary", nargs="+")
    ap.add_argument("--net")
    ap.add_argument("--backend", choices=looped.BACKENDS)
    ap.add_argument("--stream", action="store_true", help="streaming network: chunked calls")
    ap.add_argument("--blocks", type=int, default=1, help="blocks per update chunk with --stream")
    ap.add_argument("--sets", nargs="*", default=[], choices=["short", "long"])
    ap.add_argument("--monte", type=int, default=0, help="number of Monte Carlo checkpoints to run (1..100)")
    ap.add_argument("--out")
    ap.add_argument("--budget-s", type=float)
    a = ap.parse_args()
    if a.check_reference:
        return check_reference()
    if a.summary:
        return summary(a.summary)

    h = NetHasher(a.net, a.backend, a.stream, a.blocks)
    device, torch_version = "cpu", None
    if a.backend.startswith("torch"):
        import torch
        torch_version = torch.__version__
        device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    meta = {"net": a.net, "backend": a.backend, "stream": a.stream, "blocks": a.blocks if a.stream else None,
            "device": device, "torch": torch_version, "numpy": np.__version__, "python": platform.python_version(),
            "max_len_one_call": h.max_len, "tokenizer_check_texts": h.tokenizer_check,
            "vector_files": {k: FILES[k] for k in a.sets + (["monte"] if a.monte else [])},
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    rows = read_done(a.out, meta)
    done = {(r["set"], r.get("i", r.get("count"))) for r in rows}
    print(f"{a.net} {a.backend} on {device}" + (f", stream {a.blocks} block(s)/call" if a.stream else "")
          + f": {len(done)} done", flush=True)
    t_all = time.perf_counter()

    def out_of_budget():
        return a.budget_s is not None and time.perf_counter() - t_all > a.budget_s

    for s in a.sets:
        for i, msg, md in msg_vectors(s):
            if (s, i) in done:
                continue
            if out_of_budget():
                print("budget reached; rerun the same command to continue", flush=True)
                return
            if h.max_len is not None and len(msg) > h.max_len:
                append(a.out, {"set": s, "i": i, "L": len(msg), "skipped": f"longer than {h.max_len} bytes"})
                continue
            t0 = time.perf_counter()
            out, calls, R = h(msg)
            dt = time.perf_counter() - t0
            ok = out == md
            append(a.out, {"set": s, "i": i, "L": len(msg), "R": R, "calls": calls, "output": out, "nist": md,
                           "correct": ok, "s": round(dt, 3)})
            print(f"{s} #{i} L={len(msg)} R={R} calls={calls} {'ok' if ok else 'WRONG'} {dt:.1f}s", flush=True)

    if a.monte:
        seed, cps = monte_vectors()
        ms = [r for r in rows if r["set"] == "monte"]
        if ms:
            seed = bytes.fromhex(ms[-1]["output"])          # chain on from the network's own last checkpoint
        for c, md in cps[len(ms):a.monte]:
            if out_of_budget():
                print("budget reached; rerun the same command to continue", flush=True)
                return
            t0 = time.perf_counter()
            out, bad = monte_checkpoint(lambda m: digest_bytes(h(m)[0]), seed)
            dt = time.perf_counter() - t0
            ok = out.hex() == md
            append(a.out, {"set": "monte", "count": c, "seed": seed.hex(), "output": out.hex(), "nist": md,
                           "correct": ok, "first_bad_i": bad, "s": round(dt, 3)})
            print(f"monte COUNT {c}: {'ok' if ok else 'WRONG'} (first wrong inner hash: {bad}) {dt:.0f}s", flush=True)
            seed = out


if __name__ == "__main__":
    main()
