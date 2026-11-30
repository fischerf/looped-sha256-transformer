#!/usr/bin/env python3
"""Dense weight-noise experiment: perturb ALL entries of every weight tensor, including zeros.

  python dense_weight_noise.py --net ../../benchmark/releases/L2 --workers 8 --out results_dense_noise_L2.json
  python dense_weight_noise.py --net ../limbs/k8 --modes add add_rms mul --workers 8 --out results_dense_noise_k8.json

Background: Experiment D of robustness.py perturbs only nonzero entries multiplicatively, w -> w * (1 + eps * z),
leaving over 98% of sparse matrix entries at exact zero. This script tests three weight-noise models on the same
4 texts (set R) x 3 seeds protocol as robustness.py:

  add      additive Gaussian noise N(0, sigma^2) on every entry of every embedding, layer matrix/bias, and W_out
  add_rms  additive Gaussian noise N(0, (eps * rms(W))^2) per tensor, where rms(W) = sqrt(mean(W^2))
  mul      multiplicative noise w * (1 + eps * z) on every entry (matches D on sparse nets; perturbs all entries on L2)

The readout bias b_out is left unperturbed, matching robustness.py.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import robustness as rb  # noqa: E402

TEXTS = ["abc", "", "Grüße aus München", "x" * 120]
POOL = None
NET = None
TOK = None


def _init_worker(net_dir):
    global NET, TOK
    NET = rb.looped.load(net_dir)
    TOK = rb.looped.load_tokenizer(net_dir)


def _perturb(arr, mode, level, rng):
    z = rng.normal(size=arr.shape)
    if mode == "add":
        return arr + level * z
    if mode == "add_rms":
        rms = float(np.sqrt(np.mean(arr * arr)))
        return arr + (level * rms) * z if rms > 0.0 else arr.copy()
    if mode == "mul":
        return arr * (1.0 + level * z)
    raise ValueError(f"unknown mode: {mode}")


def perturb_net(net, mode, level, seed):
    rng = np.random.default_rng(2000 + seed)
    return {
        "cfg": net["cfg"],
        "emb": [_perturb(E, mode, level, rng) for E in net["emb"]],
        "W_out": _perturb(net["W_out"], mode, level, rng),
        "b_out": net["b_out"],
        "layers": [
            {k: (_perturb(v, mode, level, rng) if isinstance(v, np.ndarray) else v) for k, v in L.items()}
            for L in net["layers"]
        ],
    }


def _job(mode, seed, level, text):
    with np.errstate(all="ignore"):
        pnet = perturb_net(NET, mode, level, seed)
        T = rb.looped.tokens(pnet, TOK, text)
        R = rb.looped.loops(pnet["cfg"]["loops"], len(T))
        return rb.forward(pnet, T, R) == hashlib.sha256(text.encode()).hexdigest()


def pmap(fn, args):
    return POOL.starmap(fn, args) if POOL else [fn(*x) for x in args]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True, help="network folder (e.g. ../limbs/k8 or ../../benchmark/releases/L2)")
    ap.add_argument("--modes", nargs="+", default=["add", "add_rms", "mul"], choices=["add", "add_rms", "mul"])
    ap.add_argument("--texts", type=int, default=4, help="how many texts of set R to use (default: 4)")
    ap.add_argument("--seeds", type=int, default=3, help="seeds per level (default: 3)")
    ap.add_argument("--min-exp", type=int, default=-16)
    ap.add_argument("--max-exp", type=int, default=-1)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None, help="JSON output path")
    a = ap.parse_args()

    global NET, TOK, POOL
    NET = rb.looped.load(a.net)
    TOK = rb.looped.load_tokenizer(a.net)
    if a.workers > 1:
        import multiprocessing
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[k] = "1"
        POOL = multiprocessing.get_context("spawn").Pool(a.workers, initializer=_init_worker, initargs=(a.net,))

    sample = TEXTS[:a.texts]
    t0 = time.time()
    res = {
        "net": a.net,
        "nonzero_fraction_blocks": rb.nonzero_fraction(NET),
        "texts": sample,
        "seeds": a.seeds,
        "modes": {},
    }
    print(f"net={a.net}  nonzero_blocks={res['nonzero_fraction_blocks']:.4f}  "
          f"{len(sample)} texts x {a.seeds} seeds", flush=True)

    for mode in a.modes:
        print(f"\n--- mode: {mode} ---", flush=True)
        res["modes"][mode] = {}
        for e in range(a.min_exp, a.max_exp + 1):
            lvl = 10.0 ** e
            ok = pmap(_job, [(mode, s, lvl, t) for s in range(a.seeds) for t in sample])
            frac = sum(ok) / len(ok)
            res["modes"][mode][f"1e{e}"] = frac
            print(f"{mode:8s} 1e{e:+d}: correct {sum(ok)}/{len(ok)}", flush=True)
            if not any(ok):
                break

    if POOL:
        POOL.close()
        POOL.join()
    res["seconds"] = round(time.time() - t0, 1)
    if a.out:
        out_path = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)
        print(f"\nwrote {out_path} ({res['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
