#!/usr/bin/env python3
"""Speed of the SHA-256 transformer (CPU and GPU) against the ordinary algorithm.

  python bench.py                       transformer (numpy, torch CPU and GPU in float64), hashlib, pure Python
  python bench.py --lengths 3 55        other text lengths (bytes)
  python bench.py --configs gpu64       only some backends: numpy, cpu (torch), gpu64, gpu32 (torch;
                                        gpu32 is not a default: float32 gives wrong hashes)
  python bench.py --net limbs/k8        another network folder (default: the original network in this folder)

Each transformer backend runs in its own process (the GPU is hidden for the CPU runs). The GPU is device 0 of the
installed torch: an NVIDIA GPU with a CUDA build, an AMD GPU with a ROCm build.
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import timeit

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = {  # key: name, runner backend, visible GPU (-1: none), longest text it runs (numpy: 40 min at 1,975 B)
    "numpy": ("transformer numpy CPU float64", "numpy", "-1", 600),
    "cpu": ("transformer torch CPU float64", "torch64", "-1", 10 ** 9),
    "gpu64": ("transformer torch GPU float64", "torch64", "0", 10 ** 9),
    "gpu32": ("transformer torch GPU float32", "torch32", "0", 10 ** 9),
}


def text_of(n):
    rng = random.Random(n)
    return "".join(rng.choice("abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,") for _ in range(n))


def sha256_python(data):
    """The plain algorithm in pure Python (FIPS 180-4), for an interpreter-level comparison."""
    import build as B
    rotr = lambda x, r: ((x >> r) | (x << (32 - r))) & 0xFFFFFFFF
    L = len(data)
    m = data + b"\x80" + b"\0" * ((55 - L) % 64) + (8 * L).to_bytes(8, "big")
    H = list(B.IV)
    for o in range(0, len(m), 64):
        W = [int.from_bytes(m[o + 4 * t: o + 4 * t + 4], "big") for t in range(16)]
        for t in range(16, 64):
            x, y = W[t - 15], W[t - 2]
            W.append((W[t - 16] + (rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)) + W[t - 7]
                      + (rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10))) & 0xFFFFFFFF)
        a, b, c, d, e, f, g, h = H
        for t in range(64):
            t1 = (h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + B.K[t] + W[t]) & 0xFFFFFFFF
            t2 = ((rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) & 0xFFFFFFFF
            a, b, c, d, e, f, g, h = (t1 + t2) & 0xFFFFFFFF, a, b, c, (d + t1) & 0xFFFFFFFF, e, f, g
        H = [(x + y) & 0xFFFFFFFF for x, y in zip(H, [a, b, c, d, e, f, g, h])]
    return "".join(f"{x:08x}" for x in H)


def per_call(fn):
    n, t = timeit.Timer(fn).autorange()
    return min(timeit.repeat(fn, number=n, repeat=5)) / n


def worker(backend, lengths, net_dir=HERE):
    sys.path.insert(0, os.path.join(HERE, "..", "external", "LoopedWSP", "weights", "more_networks", "runner"))
    import looped
    net, tok = looped.load(net_dir), looped.load_tokenizer(net_dir)
    if backend.startswith("torch"):
        import torch
        dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(os.cpu_count())
        looped.run(net, tok, "warm-up", backend)                   # CUDA init and kernel loading, not timed
    else:
        dev = "cpu"
    for n in lengths:
        text = text_of(n)
        t0 = time.perf_counter()
        out, info = looped.run(net, tok, text, backend)
        dt = time.perf_counter() - t0
        print(json.dumps({"n": n, "s": dt, "ok": out == hashlib.sha256(text.encode()).hexdigest(), "R": info["R"],
                          "flops": info["flops"], "device": dev}), flush=True)


def transformer_rows(lengths, configs, net_dir=HERE):
    rows = {}
    for key in configs:
        name, backend, cvd, longest = CONFIGS[key]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=cvd, HIP_VISIBLE_DEVICES=cvd)
        todo = [n for n in lengths if n <= longest]
        p = subprocess.Popen([sys.executable, __file__, "--worker", backend, "--net", net_dir, "--lengths", *map(str, todo)],
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        res = []
        for line in p.stdout:                       # one line per text, as soon as it is done
            if line.startswith("{"):
                r = json.loads(line)
                res.append(r)
                print(f"  {name} on {r['device']}: {r['n']} B {r['s']:.2f}s{'' if r['ok'] else ' WRONG'}", flush=True)
        err = p.stderr.read()
        if p.wait() or not res:
            print(f"{name}: failed\n{err[-2000:]}")
            continue
        if (res[0]["device"] == "cpu") != (cvd == "-1"):
            print(f"{name}: ran on {res[0]['device']}, skipped")
            continue
        if cvd != "-1":
            name = name.replace("GPU", res[0]["device"])
        rows[name] = {r["n"]: r for r in res}
    return rows


def main_bench(lengths, configs, net_dir=HERE):
    sys.path.insert(0, HERE)
    if net_dir != HERE:
        print(f"network {os.path.relpath(net_dir, HERE)}")
    print(f"texts of {lengths} bytes\n", flush=True)
    rows = transformer_rows(lengths, configs, net_dir)
    data = {n: text_of(n).encode() for n in lengths}
    base = {n: per_call(lambda d=data[n]: hashlib.sha256(d).hexdigest()) for n in lengths}
    py = {n: per_call(lambda d=data[n]: sha256_python(d)) for n in lengths}
    assert all(sha256_python(text_of(n).encode()) == hashlib.sha256(text_of(n).encode()).hexdigest() for n in lengths)
    fmt = lambda s: f"{s * 1e6:.2f} µs" if s < 1e-3 else (f"{s * 1e3:.1f} ms" if s < 1 else f"{s:.2f} s")
    first = max(rows.values(), key=len)
    print("\n| | " + " | ".join(f"{n} B ({first[n]['R']} loops)" for n in lengths) + " |")
    print("|---|" + "---:|" * len(lengths))
    print("| hashlib (C, OpenSSL) | " + " | ".join(fmt(base[n]) for n in lengths) + " |")
    print("| SHA-256 in pure Python | " + " | ".join(fmt(py[n]) for n in lengths) + " |")
    for name, r in rows.items():
        print(f"| {name} | " + " | ".join(
            "–" if n not in r else
            (f"{fmt(r[n]['s'])} (×{r[n]['s'] / base[n]:.0e})" if r[n]["ok"] else f"{fmt(r[n]['s'])}, wrong")
            for n in lengths) + " |")
    print("| counted FLOPs per hash (runner/flops.py) | " + " | ".join(f"{first[n]['flops']:.1e}" for n in lengths)
          + " |")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=int, nargs="+", default=[3, 55, 119, 247, 600, 1200, 1975])
    ap.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=["numpy", "cpu", "gpu64"])
    ap.add_argument("--worker")
    ap.add_argument("--net", default=HERE, help="network folder (default: the original network)")
    a = ap.parse_args()
    net_dir = os.path.abspath(a.net)
    if a.worker:
        worker(a.worker, a.lengths, net_dir)
    else:
        main_bench(a.lengths, a.configs, net_dir)
