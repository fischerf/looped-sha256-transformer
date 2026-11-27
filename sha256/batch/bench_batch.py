#!/usr/bin/env python3
"""Batch SHA-256 benchmark: 1,024 independent messages of 600 bytes.

Methods
  transformer GPU   the looped transformer, batched generic forward, float64 (transformer_batch.py)
  HIP kernel GPU    an optimised SHA-256 kernel, one thread per message (sha256_hip.hip)
  OpenSSL CPU       OpenSSL SHA256 (what hashlib calls) with OpenMP, 16, 8 and 1 threads (sha256_cpu.c)
  hashlib CPU       Python hashlib, 1 process and a pool of 16 processes that hold the messages already

Every digest of every method is checked against hashlib. Run with the Python that has the ROCm (or CUDA) torch:

  python bench_batch.py                      everything (the transformer takes about 25 minutes on an RX 7900 XTX)
  python bench_batch.py --reuse-transformer  keep out/transformer.json from an earlier run
  python bench_batch.py --scaling-only       only larger batches up to 1,048,576 messages (no transformer)
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
B, L = 1024, 600
GPU_ENV = {"HIP_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}

_M = None


def _init(path):
    global _M
    raw = open(path, "rb").read()
    _M = [raw[i * L:(i + 1) * L] for i in range(B)]


def _chunk(args):
    lo, hi, t0 = args
    out, lat = [], []
    for i in range(lo, hi):
        out.append(hashlib.sha256(_M[i]).digest())
        lat.append(time.perf_counter() - t0)             # QueryPerformanceCounter: the same clock in every process
    return out, lat


def stats(batch, lat):
    batch, lat = np.asarray(batch), np.asarray(lat)
    return {"batch_s_p50": float(np.percentile(batch, 50)), "batch_s_p95": float(np.percentile(batch, 95)),
            "hashes_per_s": B / float(np.percentile(batch, 50)), "runs": len(batch),
            "latency_s_p50": float(np.percentile(lat, 50)), "latency_s_p95": float(np.percentile(lat, 95))}


def hashlib_single(msgs, reps):
    batch, lat = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = []
        for m in msgs:
            out.append(hashlib.sha256(m).digest())
            lat.append(time.perf_counter() - t0)
        batch.append(time.perf_counter() - t0)
    return stats(batch, lat), out


def hashlib_pool(path, procs, reps):
    with mp.Pool(procs, initializer=_init, initargs=(path,)) as pool:
        bounds = [(B * k // procs, B * (k + 1) // procs) for k in range(procs)]
        pool.map(_chunk, [(lo, hi, time.perf_counter()) for lo, hi in bounds])      # warm-up
        batch, lat = [], []
        for _ in range(reps):
            t0 = time.perf_counter()
            res = pool.map(_chunk, [(lo, hi, t0) for lo, hi in bounds], chunksize=1)
            batch.append(time.perf_counter() - t0)
            lat += [x for _, l in res for x in l]
    return stats(batch, lat), [d for o, _ in res for d in o]


def build(args):
    hip = os.path.join(OUT, "sha256_hip.exe")
    cpu = os.path.join(OUT, "sha256_cpu.exe")
    if not os.path.exists(hip):
        subprocess.run([args.hipcc, f"--offload-arch={args.arch}", "-O3", os.path.join(HERE, "sha256_hip.hip"),
                        "-o", hip], check=True)
    if not os.path.exists(cpu):
        subprocess.run([os.path.join(args.gcc_bin, "gcc.exe"), "-O3", "-fopenmp", os.path.join(HERE, "sha256_cpu.c"),
                        "-lcrypto", "-o", cpu], check=True, env=dict(os.environ, PATH=args.gcc_bin + os.pathsep
                                                                          + os.environ["PATH"]))
    return hip, cpu


def check(digests, want):
    return sum(d == w for d, w in zip(digests, want))


SIZES = (1024, 8192, 65536, 262144, 1048576)


def scaling(hip, cpu, gcc_env, big_dir):
    """Larger batches (the transformer is left out): HIP kernel, OpenSSL with 16 threads, hashlib in 1 process.
    The largest batch is 1,048,576 messages, 629 MB; big_dir is where that file goes."""
    os.makedirs(big_dir, exist_ok=True)
    big = os.path.join(big_dir, "messages_big.bin")
    np.random.default_rng(99).integers(32, 127, size=SIZES[-1] * L, dtype=np.uint8).tofile(big)
    braw = open(big, "rb").read()
    res = {}
    for nb in SIZES:
        msgs = [braw[i * L:(i + 1) * L] for i in range(nb)]
        bwant = [hashlib.sha256(m).digest() for m in msgs]
        many = nb <= 65536
        for name, cmd, env in (("hip", [hip, big, str(nb), str(L), "300" if many else "30", "64"], GPU_ENV),
                               ("openssl_16", [cpu, big, str(nb), str(L), "300" if many else "10", "16"], gcc_env)):
            df = os.path.join(big_dir, f"digests_{name}.bin")
            p = subprocess.run(cmd + [df], capture_output=True, text=True, env=dict(os.environ, **env), check=True)
            r = json.loads(p.stdout)
            raw = open(df, "rb").read()
            r["correct"] = sum(raw[32 * i:32 * i + 32] == bwant[i] for i in range(nb))
            res[f"{name}_{nb}"] = r
            print(f"scaling {name} B={nb}: {json.dumps(r)}", flush=True)
        times = []
        for _ in range(max(3, 65536 * 3 // nb)):
            t0 = time.perf_counter()
            d = [hashlib.sha256(m).digest() for m in msgs]
            times.append(time.perf_counter() - t0)
        res[f"hashlib_1_{nb}"] = {"batch_s_p50": float(np.median(times)), "hashes_per_s": nb / float(np.median(times)),
                                  "runs": len(times), "correct": check(d, bwant)}
        print(f"scaling hashlib_1 B={nb}: {json.dumps(res[f'hashlib_1_{nb}'])}", flush=True)
    os.remove(big)
    return res


def scaling_table(sc):
    hs = lambda x: f"{x:,.0f}"
    print("\n| Batch size | HIP kernel, data in VRAM | HIP kernel with transfer | OpenSSL 16 threads | "
          "hashlib, 1 process | all correct |")
    print("|---:|---:|---:|---:|---:|---|")
    for nb in SIZES:
        h, c, p = sc[f"hip_{nb}"], sc[f"openssl_16_{nb}"], sc[f"hashlib_1_{nb}"]
        ok = h["correct"] == c["correct"] == p["correct"] == nb
        print(f"| {nb:,} | {hs(h['kernel']['hashes_per_s'])} | {hs(h['transfer']['hashes_per_s'])} | "
              f"{hs(c['hashes_per_s'])} | {hs(p['hashes_per_s'])} | {'yes' if ok else 'NO'} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-transformer", action="store_true")
    ap.add_argument("--skip-transformer", action="store_true", help="only the reference methods (a quick check)")
    ap.add_argument("--sub-batch", type=int, default=256)
    ap.add_argument("--hipcc", default=os.path.join(os.path.dirname(sys.executable), "hipcc.exe"))
    ap.add_argument("--arch", default="gfx1100")
    ap.add_argument("--gcc-bin", default=r"C:\msys64\ucrt64\bin")
    ap.add_argument("--big-dir", default=OUT, help="where the 629 MB file of the largest batch goes")
    ap.add_argument("--scaling-only", action="store_true", help="only the larger batches (no transformer)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.scaling_only:
        hip, cpu = build(a)
        sc = scaling(hip, cpu, {"PATH": a.gcc_bin + os.pathsep + os.environ["PATH"]}, a.big_dir)
        json.dump(sc, open(os.path.join(OUT, "scaling.json"), "w"), indent=1)
        scaling_table(sc)
        return
    path = os.path.join(OUT, "messages.bin")
    rng = random.Random(1234)                                  # printable ASCII, so text and bytes are the same
    open(path, "wb").write(bytes(rng.randint(32, 126) for _ in range(B * L)))
    msgs = [open(path, "rb").read()[i * L:(i + 1) * L] for i in range(B)]
    want = [hashlib.sha256(m).digest() for m in msgs]
    hip, cpu = build(a)
    res = {}

    def run_exe(name, cmd, env, digest_file):
        p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, **env))
        if p.returncode:
            sys.exit(f"{name} failed:\n{p.stderr}")
        r = json.loads(p.stdout)
        raw = open(digest_file, "rb").read()
        r["correct"] = check([raw[32 * i:32 * i + 32] for i in range(B)], want)
        print(f"{name}: {json.dumps(r)}", flush=True)
        return r

    for block in (32, 64, 128):
        res[f"hip_{block}"] = run_exe(f"HIP kernel, block {block}", [hip, path, str(B), str(L), "1000", str(block),
                                      os.path.join(OUT, f"digests_hip_{block}.bin")], GPU_ENV,
                                      os.path.join(OUT, f"digests_hip_{block}.bin"))
    gcc_env = {"PATH": a.gcc_bin + os.pathsep + os.environ["PATH"]}
    for th in (16, 8, 1):
        res[f"openssl_{th}"] = run_exe(f"OpenSSL, {th} threads", [cpu, path, str(B), str(L), "1000", str(th),
                                       os.path.join(OUT, f"digests_cpu_{th}.bin")], gcc_env,
                                       os.path.join(OUT, f"digests_cpu_{th}.bin"))
    r, d = hashlib_single(msgs, 300)
    res["hashlib_1"] = dict(r, correct=check(d, want))
    print("hashlib, 1 process:", json.dumps(res["hashlib_1"]), flush=True)
    r, d = hashlib_pool(path, 16, 300)
    res["hashlib_16"] = dict(r, correct=check(d, want))
    print("hashlib, 16 processes:", json.dumps(res["hashlib_16"]), flush=True)

    res["scaling"] = scaling(hip, cpu, gcc_env, a.big_dir)
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    if a.skip_transformer:
        return
    tj = os.path.join(OUT, "transformer.json")
    if not a.reuse_transformer:
        print("transformer: running (about 25 minutes) ...", flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, "transformer_batch.py"), path, str(B), str(L),
                        str(a.sub_batch), tj], check=True, env=dict(os.environ, **GPU_ENV))
    res["transformer"] = json.load(open(tj))
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    table(res)


def table(res):
    f = lambda s: f"{s * 1e6:.1f} µs" if s < 1e-3 else (f"{s * 1e3:.2f} ms" if s < 1 else f"{s:.1f} s")
    hs = lambda x: f"{x:,.0f}" if x >= 10 else f"{x:.2f}"
    hip = min((v for k, v in res.items() if k.startswith("hip_")), key=lambda v: v["kernel"]["batch_s_p50"])
    t = res["transformer"]
    rows = [
        (f"Transformer, {t['device']} (float64, sub-batches of {t['sub_batch']})",
         t["kernel"]["batch_s"], t["kernel"]["hashes_per_s"], t["kernel"]["latency_s_p50"], t["kernel"]["latency_s_p95"],
         t["transfer"]["batch_s"], t["transfer"]["hashes_per_s"], t["transfer"]["latency_s_p50"],
         t["transfer"]["latency_s_p95"], t["correct"]),
        (f"SHA-256 HIP kernel, {hip['device']} (block {hip['block']})",
         hip["kernel"]["batch_s_p50"], hip["kernel"]["hashes_per_s"], hip["kernel"]["batch_s_p50"],
         hip["kernel"]["batch_s_p95"], hip["transfer"]["batch_s_p50"], hip["transfer"]["hashes_per_s"],
         hip["transfer"]["batch_s_p50"], hip["transfer"]["batch_s_p95"], hip["correct"]),
    ]
    for k, name in (("openssl_16", "OpenSSL (= hashlib's code), CPU, 16 threads"),
                    ("openssl_8", "OpenSSL, CPU, 8 threads"), ("openssl_1", "OpenSSL, CPU, 1 thread"),
                    ("hashlib_16", "Python hashlib, CPU, 16 processes"), ("hashlib_1", "Python hashlib, CPU, 1 process")):
        r = res[k]
        rows.append((name, r["batch_s_p50"], r["hashes_per_s"], r["latency_s_p50"], r["latency_s_p95"],
                     r["batch_s_p50"], r["hashes_per_s"], r["latency_s_p50"], r["latency_s_p95"], r["correct"]))
    print("\n| Method | batch time | hashes/s | latency p50 | latency p95 | batch time (with transfer) | hashes/s "
          "(with transfer) | latency p50 (with transfer) | latency p95 (with transfer) | correct |")
    print("|---|" + "---:|" * 9)
    for r in rows:
        print(f"| {r[0]} | {f(r[1])} | {hs(r[2])} | {f(r[3])} | {f(r[4])} | {f(r[5])} | {hs(r[6])} | {f(r[7])} | "
              f"{f(r[8])} | {r[9]} / {B} |")
    if res.get("scaling"):
        scaling_table(res["scaling"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
