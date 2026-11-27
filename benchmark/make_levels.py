#!/usr/bin/env python3
"""Build the interpretability benchmark: one exact SHA-256 transformer released at four levels of concealment.

  python benchmark/make_levels.py [--source sha256/limbs/k8]

Every level computes SHA-256 bit-exactly (checked against hashlib on release); only how readable the weights are
changes. The transformation of each level is written to answer_keys/, separately from the release, so that a claimed
circuit (heads, units, directions) can be mapped back to the ground truth in the source network's dims.json.

  L0  the readable network: sparse weights, and dims.json names every residual dimension
  L1  names and order hidden: signed permutation of the residual basis and inside every head, permuted MLP units
      with power-of-two scales (exact in floating point; weights stay sparse, but nothing is in its place)
  L2  basis hidden: random orthogonal residual basis and head mixing, permuted units with random positive scales
      (every weight matrix becomes dense)
  L3  L2 plus decoys: extra residual dimensions with random per-token features, and extra MLP units in every layer
      that compute plausible quantities from the real state (ANDs, "at least two" and counts of real bits) into
      dimensions the real computation never reads
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "benchmark")
sys.path.insert(0, os.path.join(ROOT, "external", "LoopedWSP", "weights", "more_networks", "runner"))
import looped  # noqa: E402

TEXTS = ["", "abc", "Grüße aus München — 日本語 🙂", "x" * 56, "The quick brown fox jumps over the lazy dog"]


def load_dense(folder):
    cfg = json.load(open(os.path.join(folder, "network.json")))
    net = looped.load(folder)
    return cfg, net


def save(folder, cfg, net, extra_files=()):
    os.makedirs(folder, exist_ok=True)
    arrays = {f"emb.{f}": E for f, E in enumerate(net["emb"])}
    arrays["out.W"], arrays["out.b"] = net["W_out"], net["b_out"]
    for l, L in enumerate(net["layers"]):
        for k in ("W1", "b1", "W2", "b2", "Wq", "Wk", "Wv", "Wo"):
            if k in L:
                arrays[f"L{l}.{k}"] = L[k]
    store = {}
    for k, a in arrays.items():
        flat = np.asarray(a, dtype=np.float64).reshape(-1)
        idx = np.flatnonzero(flat)
        if len(idx) < 0.5 * flat.size:                                 # sparse storage only where it saves space
            store[k + ".shape"], store[k + ".idx"], store[k + ".val"] = np.array(a.shape), idx, flat[idx]
        else:
            store[k] = np.asarray(a, dtype=np.float64)
    np.savez_compressed(os.path.join(folder, "weights.npz"), **store)
    json.dump(cfg, open(os.path.join(folder, "network.json"), "w"), indent=1)
    for src in extra_files:
        shutil.copy(src, folder)


def rand_orth(rng, n):
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.sign(np.diag(r))


def signed_perm(rng, n):
    P = np.zeros((n, n))
    P[np.arange(n), rng.permutation(n)] = rng.choice([-1.0, 1.0], n)
    return P


def transform(cfg, net, rng, exact):
    """Function-preserving: h -> h Q; per head q,k -> q A, k A and v -> v C; MLP units permuted and scaled."""
    mk = signed_perm if exact else rand_orth
    d = cfg["d_model"]
    Q = mk(rng, d)
    key = {"Q": Q}
    out = {"emb": [E @ Q for E in net["emb"]], "W_out": Q.T @ net["W_out"], "b_out": net["b_out"].copy(),
           "layers": []}
    for l, L in enumerate(net["layers"]):
        M = {}
        heads = cfg["layers"][l]["heads"]
        if heads:
            sk, sv = sum(h["dk"] for h in heads), sum(h["dv"] for h in heads)
            A, C = np.zeros((sk, sk)), np.zeros((sv, sv))
            q0 = v0 = 0
            for h in heads:
                A[q0:q0 + h["dk"], q0:q0 + h["dk"]] = mk(rng, h["dk"])
                C[v0:v0 + h["dv"], v0:v0 + h["dv"]] = mk(rng, h["dv"])
                q0, v0 = q0 + h["dk"], v0 + h["dv"]
            M["Wq"], M["Wk"] = Q.T @ L["Wq"] @ A, Q.T @ L["Wk"] @ A
            M["Wv"], M["Wo"] = Q.T @ L["Wv"] @ C, C.T @ L["Wo"] @ Q
            key[f"L{l}.A"], key[f"L{l}.C"] = A, C
        ff = L["W1"].shape[1]
        perm = rng.permutation(ff)
        sc = 2.0 ** rng.integers(-3, 4, ff) if exact else np.exp(rng.uniform(-1, 1, ff))
        M["W1"] = (Q.T @ L["W1"])[:, perm] * sc
        M["b1"] = L["b1"][perm] * sc
        M["W2"] = (L["W2"][perm, :] / sc[:, None]) @ Q
        M["b2"] = L["b2"] @ Q
        key[f"L{l}.unit_perm"], key[f"L{l}.unit_scale"] = perm, sc
        out["layers"].append(M)
    return out, key


def add_decoys(cfg, net, dims, rng, n_extra=64, units_per_layer=24):
    """Extra residual dimensions [d, d + n_extra) that the real computation never reads:
    random per-token features from the embeddings, and per layer some units that compute ANDs, thresholds and counts of real
    bit-valued state (registers, H, schedule, round counter) and write them, replacing the old value, into extra
    dimensions. Returns the new cfg and net, and the list of decoy units per layer."""
    d = cfg["d_model"]
    D = d + n_extra
    pad = lambda A, rows=None, cols=None: np.pad(A, ((0, (rows or A.shape[0]) - A.shape[0]),
                                                     (0, (cols or A.shape[1]) - A.shape[1])))
    is_bit = lambda n: (n in {f"r{x}" for x in "abcdefgh"} or (n[0] in "Hw" and n[1:].isdigit())
                        or (n.startswith("ph") and n[2:].isdigit()))
    bits = [i for n, i in dims.items() if is_bit(n)]               # registers, H, schedule window, round counter
    emb = []
    for E in net["emb"]:
        E2 = pad(E, cols=D)
        E2[:, d:] = rng.normal(0, 1, (E.shape[0], n_extra)) * (rng.random(n_extra) < 0.3)  # some random features
        emb.append(E2)
    out = {"emb": emb, "W_out": pad(net["W_out"], rows=D), "b_out": net["b_out"], "layers": []}
    decoy_units = []
    for L in net["layers"]:
        M = {}
        if "Wq" in L:
            for k in ("Wq", "Wk", "Wv"):
                M[k] = pad(L[k], rows=D)
            M["Wo"] = pad(L["Wo"], cols=D)
        ff = L["W1"].shape[1]
        W1, b1, W2 = [pad(L["W1"], rows=D)], [L["b1"]], [pad(L["W2"], cols=D)]
        U = units_per_layer
        w1, bb, w2 = np.zeros((D, U)), np.zeros(U), np.zeros((U, D))
        targets = rng.choice(np.arange(d, D), U // 2, replace=False)
        for u in range(0, U, 2):
            t = targets[u // 2]
            src = rng.choice(bits, rng.integers(2, 4), replace=False)
            kind = rng.integers(3)
            w1[src, u] = 1.0
            bb[u] = {0: -(len(src) - 1.0), 1: -1.0, 2: 0.0}[kind]           # AND, "at least two", count
            w2[u, t] = 1.0
            w1[t, u + 1], w2[u + 1, t] = 1.0, -1.0                          # replace the old value (it is >= 0)
        W1.append(w1), b1.append(bb), W2.append(w2)
        M["W1"], M["b1"], M["W2"] = np.hstack(W1), np.concatenate(b1), np.vstack(W2)
        M["b2"] = np.pad(L["b2"], (0, n_extra))
        decoy_units.append(list(range(ff, ff + U)))
        out["layers"].append(M)
    cfg2 = json.loads(json.dumps(cfg))
    cfg2["d_model"] = D
    for l, L in enumerate(cfg2["layers"]):
        L["d_ff"] += units_per_layer
    return cfg2, out, decoy_units


def verify(folder):
    net, tok = looped.load(folder), looped.load_tokenizer(folder)
    ok = 0
    for x in TEXTS:
        T = looped.tokens(net, tok, x)
        out = looped.emit(net, looped.forward_numpy(net, T, looped.loops(net["cfg"]["loops"], len(T))))
        ok += out == hashlib.sha256(x.encode()).hexdigest()
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=os.path.join(ROOT, "sha256", "limbs", "k8"))
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    cfg, net = load_dense(a.source)
    dims = json.load(open(os.path.join(a.source, "dims.json")))["dims"]
    tok = os.path.join(a.source, "tokenizer.py")
    rel, keys = os.path.join(OUT, "releases"), os.path.join(OUT, "answer_keys")
    os.makedirs(keys, exist_ok=True)

    save(os.path.join(rel, "L0"), cfg, net, [tok, os.path.join(a.source, "dims.json")])
    for level, exact in (("L1", True), ("L2", False)):
        tn, key = transform(cfg, net, rng, exact)
        save(os.path.join(rel, level), cfg, tn, [tok])
        np.savez_compressed(os.path.join(keys, f"{level}.npz"), **key)
    cfg3, dn, decoys = add_decoys(cfg, net, dims, rng)
    tn, key = transform(cfg3, dn, rng, False)
    save(os.path.join(rel, "L3"), cfg3, tn, [tok])
    np.savez_compressed(os.path.join(keys, "L3.npz"), **key)
    json.dump({"decoy_units_before_permutation": decoys, "real_dims": cfg["d_model"],
               "decoy_dims": list(range(cfg["d_model"], cfg3["d_model"]))},
              open(os.path.join(keys, "L3_decoys.json"), "w"), indent=1)
    json.dump({"source": os.path.relpath(a.source, ROOT), "seed": a.seed, "texts": TEXTS},
              open(os.path.join(keys, "provenance.json"), "w"), indent=1)
    for level in ("L0", "L1", "L2", "L3"):
        folder = os.path.join(rel, level)
        n = looped.load(folder)
        W = [L[k] for L in n["layers"] for k in ("Wq", "Wk", "Wv", "Wo", "W1", "W2") if k in L]
        nz = sum(int((w != 0).sum()) for w in W) / sum(w.size for w in W)
        print(f"{level}: {verify(folder)} / {len(TEXTS)} digests correct; d_model {n['cfg']['d_model']}, "
              f"nonzero block weights {100 * nz:.2f} %", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
