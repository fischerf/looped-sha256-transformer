#!/usr/bin/env python3
"""Robustness and obfuscation experiments with the SHA-256 transformer (numpy, float64, the runner's generic forward).

  python robustness.py [--quick]
  python robustness.py --net ../limbs/k8 --texts 4 --trials 0 --workers 8 --out results_k8_n4.json

A  activation noise: Gaussian noise of standard deviation sigma added to the whole residual stream after every layer
B  obfuscation: a random orthogonal change of the residual basis, random permutations and positive rescalings of the
   MLP units, and random orthogonal mixing inside every attention head. The function is unchanged in exact arithmetic;
   every weight matrix becomes dense.
B2 exact reordering: the same transform with only operations that are exact in floating point (signed permutations,
   power-of-two scales). It separates a numerical failure of B from a bug.
C  fault injection: one fault (a value added to one coordinate of the residual stream, once, at a random loop, layer,
   token and dimension). Is the digest still right, and which kind of dimension was hit?
D  weight noise: every nonzero weight w becomes w (1 + eps z), z standard normal (embeddings, layers and readout
   matrix; the readout bias is left alone)
E  float32: the runner's own numpy32 backend, every weight, activation and score in float32. Other float32 backends
   can disagree at K = 16 (float32_backends.py)

Every run hashes a short text and compares the network's output with hashlib. A and D use the first --texts of 4 texts
with 3 seeds each; B, B2 and E always use all 4 texts. --trials 0 skips C, --workers N runs the independent runs in N
processes with the same results. Results go to --out (default results.json).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NET_DIR = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(HERE, "..", "..", "external", "LoopedWSP", "weights", "more_networks", "runner"))
sys.path.insert(0, NET_DIR)
import looped  # noqa: E402

NET = looped.load(NET_DIR)
TOK = looped.load_tokenizer(NET_DIR)


def softmax(s):
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=-1, keepdims=True)


def forward(net, T, R, noise=0.0, fault=None, rng=None):
    """The runner's generic forward (float64), with optional noise after every layer or one fault
    fault = (loop, layer, token, dim, value)."""
    E = net["emb"]
    h = E[0][T[:, 0]].copy()
    for f in range(1, T.shape[1]):
        h += E[f][T[:, f]]
    n = len(T)
    causal = np.triu(np.ones((n, n), dtype=bool), 1)
    for t in range(R):
        for li, L in enumerate(net["layers"]):
            if L["heads"]:
                Q, K, V = h @ L["Wq"], h @ L["Wk"], h @ L["Wv"]
                outs, q0, v0 = [], 0, 0
                for hd in L["heads"]:
                    dk, dv = hd["dk"], hd["dv"]
                    s = (Q[:, q0:q0 + dk] / np.sqrt(dk)) @ K[:, q0:q0 + dk].T
                    if hd["mask"] == "causal":
                        s[causal] = -np.inf
                    outs.append(softmax(s) @ V[:, v0:v0 + dv])
                    q0, v0 = q0 + dk, v0 + dv
                h = h + np.hstack(outs) @ L["Wo"]
            h = h + np.maximum(h @ L["W1"] + L["b1"], 0.0) @ L["W2"] + L["b2"]
            if noise:
                h = h + rng.normal(0.0, noise, h.shape)
            if fault is not None and fault[0] == t and fault[1] == li:
                h[fault[2], fault[3]] += fault[4]
    logits = h @ net["W_out"] + net["b_out"]
    return "".join(net["cfg"]["alphabet"][i] for i in logits.argmax(-1))


def run(net, text, **kw):
    T = looped.tokens(net, TOK, text)
    R = looped.loops(net["cfg"]["loops"], len(T))
    return forward(net, T, R, **kw) == hashlib.sha256(text.encode()).hexdigest()


def rand_orth(rng, n):
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.sign(np.diag(r))


def obfuscate(net, rng):
    """Function-preserving transform: residual basis h -> h Q (Q orthogonal); per head q, k -> q A, k A (A orthogonal,
    so q k^T is unchanged) and v -> v C, W_o -> C^T W_o (C orthogonal); MLP units permuted and scaled by d > 0
    (relu(x d) = d relu(x))."""
    d = net["cfg"]["d_model"]
    Qr = rand_orth(rng, d)
    out = {"cfg": net["cfg"], "emb": [E @ Qr for E in net["emb"]], "W_out": Qr.T @ net["W_out"],
           "b_out": net["b_out"].copy(), "layers": []}
    for L in net["layers"]:
        M = {"heads": L["heads"]}
        if L["heads"]:
            sk = sum(h["dk"] for h in L["heads"])
            sv = sum(h["dv"] for h in L["heads"])
            A, C = np.zeros((sk, sk)), np.zeros((sv, sv))
            q0 = v0 = 0
            for h in L["heads"]:
                A[q0:q0 + h["dk"], q0:q0 + h["dk"]] = rand_orth(rng, h["dk"])
                C[v0:v0 + h["dv"], v0:v0 + h["dv"]] = rand_orth(rng, h["dv"])
                q0, v0 = q0 + h["dk"], v0 + h["dv"]
            M["Wq"], M["Wk"] = Qr.T @ L["Wq"] @ A, Qr.T @ L["Wk"] @ A
            M["Wv"], M["Wo"] = Qr.T @ L["Wv"] @ C, C.T @ L["Wo"] @ Qr
        ff = L["W1"].shape[1]
        perm = rng.permutation(ff)
        sc = np.exp(rng.uniform(-1.0, 1.0, ff))                    # positive scales between 1/e and e
        M["W1"] = (Qr.T @ L["W1"])[:, perm] * sc
        M["b1"] = L["b1"][perm] * sc
        M["W2"] = (L["W2"][perm, :] / sc[:, None]) @ Qr
        M["b2"] = L["b2"] @ Qr
        out["layers"].append(M)
    return out


def signed_perm(rng, n):
    P = np.zeros((n, n))
    P[np.arange(n), rng.permutation(n)] = rng.choice([-1.0, 1.0], n)
    return P


def obfuscate_exact(net, rng):
    """The same transform as obfuscate, restricted to operations that are exact in floating point: signed permutations
    instead of rotations (residual basis and inside heads), and powers of two as the positive MLP scales."""
    d = net["cfg"]["d_model"]
    Qr = signed_perm(rng, d)
    out = {"cfg": net["cfg"], "emb": [E @ Qr for E in net["emb"]], "W_out": Qr.T @ net["W_out"],
           "b_out": net["b_out"].copy(), "layers": []}
    for L in net["layers"]:
        M = {"heads": L["heads"]}
        if L["heads"]:
            sk = sum(h["dk"] for h in L["heads"])
            sv = sum(h["dv"] for h in L["heads"])
            A, C = np.zeros((sk, sk)), np.zeros((sv, sv))
            q0 = v0 = 0
            for h in L["heads"]:
                A[q0:q0 + h["dk"], q0:q0 + h["dk"]] = signed_perm(rng, h["dk"])
                C[v0:v0 + h["dv"], v0:v0 + h["dv"]] = signed_perm(rng, h["dv"])
                q0, v0 = q0 + h["dk"], v0 + h["dv"]
            M["Wq"], M["Wk"] = Qr.T @ L["Wq"] @ A, Qr.T @ L["Wk"] @ A
            M["Wv"], M["Wo"] = Qr.T @ L["Wv"] @ C, C.T @ L["Wo"] @ Qr
        ff = L["W1"].shape[1]
        perm = rng.permutation(ff)
        sc = 2.0 ** rng.integers(-3, 4, ff)
        M["W1"] = (Qr.T @ L["W1"])[:, perm] * sc
        M["b1"] = L["b1"][perm] * sc
        M["W2"] = (L["W2"][perm, :] / sc[:, None]) @ Qr
        M["b2"] = L["b2"] @ Qr
        out["layers"].append(M)
    return out


def nonzero_fraction(net, tol=0.0):
    tot = nz = 0
    for L in net["layers"]:
        for k in ("Wq", "Wk", "Wv", "Wo", "W1", "W2"):
            if k in L:
                tot += L[k].size
                nz += int((np.abs(L[k]) > tol).sum())
    return nz / tot


def layout(net_dir):
    """(dim name -> index, workspace positions of the 32 bit lanes) of a network folder."""
    meta = os.path.join(net_dir, "dims.json")
    if os.path.exists(meta):                                       # the limb networks (../limbs/k*/)
        m = json.load(open(meta))
        return m["dims"], sorted(m["lanes"].values())
    import build as B                                              # the original network (..)
    return dict(B.D.ix), list(range(B.LANE0, B.LANE0 + 32))


def dim_kind(i, dims):
    name = next(k for k, v in dims.items() if v == i)
    return name, ("constant" if i < dims["ra"] else "state" if i <= dims["lenb7"] else "scratch")


# ------------------------------------------------------------------ parallel runs (--workers N)
# Every run is independent and draws its randomness from its own fixed seed, so running them in separate processes
# gives the same results as running them one after the other. Perturbed networks are rebuilt inside the worker from
# the same seed. numpy gains nothing from threads on these small matrices (measured: K = 1, one thread as fast as
# all), so each worker runs single-threaded.
POOL = None


def _init_worker(net_dir):
    global NET
    NET = looped.load(net_dir)


def weight_noise_net(net, eps, s):
    r2 = np.random.default_rng(1000 + s)
    return {"cfg": net["cfg"], "emb": [E * (1 + eps * r2.normal(size=E.shape)) for E in net["emb"]],
            "W_out": net["W_out"] * (1 + eps * r2.normal(size=net["W_out"].shape)), "b_out": net["b_out"],
            "layers": [{k: (v * (1 + eps * r2.normal(size=v.shape)) if isinstance(v, np.ndarray) else v)
                        for k, v in L.items()} for L in net["layers"]]}


def job_A(t, s, sig):
    return run(NET, t, noise=sig, rng=np.random.default_rng(s))


def job_B(seed, exact, texts):
    ob = obfuscate_exact(NET, np.random.default_rng(200 + seed)) if exact else \
        obfuscate(NET, np.random.default_rng(100 + seed))
    return {t[:20] or "(empty)": run(ob, t) for t in texts}, nonzero_fraction(ob)


def job_D(s, eps, t):
    with np.errstate(all="ignore"):
        return run(weight_noise_net(NET, eps, s), t)


def job_E(t):
    T32 = looped.tokens(NET, TOK, t)
    R32 = looped.loops(NET["cfg"]["loops"], len(T32))
    return looped.emit(NET, looped.forward_numpy(NET, T32, R32, np.float32)) == hashlib.sha256(t.encode()).hexdigest()


def pmap(fn, args):
    """fn(*a) for every a in args, in order: in the worker pool if there is one, else here."""
    return POOL.starmap(fn, args) if POOL else [fn(*x) for x in args]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--net", default=NET_DIR, help="network folder (default: the original, ..)")
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--texts", type=int, default=1, help="how many test texts A and D use (1: only 'abc')")
    ap.add_argument("--trials", type=int, default=None, help="fault injections in C (0: skip C)")
    ap.add_argument("--workers", type=int, default=1,
                    help="processes for the independent runs of A, B, B2, D and E (1: all in this process)")
    a = ap.parse_args()
    global NET, POOL
    NET = looped.load(a.net)
    if a.workers > 1:
        import multiprocessing
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[k] = "1"                                    # inherited by the workers before they load numpy
        POOL = multiprocessing.get_context("spawn").Pool(a.workers, initializer=_init_worker, initargs=(a.net,))
    dims, lane_ws = layout(a.net)
    rng = np.random.default_rng(2026)
    text = "abc"
    texts = ["abc", "", "Grüße aus München", "x" * 120]
    sample = texts[:a.texts]                                       # the texts A and D run on
    seeds = 2 if a.quick else 3
    res = {"A_D_texts": sample, "A_D_seeds": seeds}
    t0 = time.time()

    # A: activation noise
    res["A_activation_noise"] = {}
    for e in range(-16, -1):
        sig = 10.0 ** e
        ok = pmap(job_A, [(t, s, sig) for t in sample for s in range(seeds)])
        res["A_activation_noise"][f"1e{e}"] = sum(ok) / len(ok)
        print(f"A  noise sigma 1e{e:+d}: correct {sum(ok)}/{len(ok)}", flush=True)
        if not any(ok):                                            # stronger noise fails too: stop here
            break

    # B: obfuscation, and B2: the same transform with only exact operations (checks that B fails for numerical reasons,
    # not a bug)
    nseeds = 2 if a.quick else 3
    outs = pmap(job_B, [(seed, exact, texts) for exact in (False, True) for seed in range(nseeds)])
    res["B_obfuscation"] = []
    for seed, (oks, nz) in enumerate(outs[:nseeds]):
        res["B_obfuscation"].append({"seed": seed, "nonzero_fraction_blocks": nz,
                                     "nonzero_fraction_blocks_original": nonzero_fraction(NET), "correct": oks})
        print(f"B  obfuscation seed {seed}: nonzero {nonzero_fraction(NET):.4f} -> {nz:.4f}; "
              f"correct {oks}", flush=True)
    res["B2_obfuscation_exact"] = []
    for seed, (oks, _) in enumerate(outs[nseeds:]):
        res["B2_obfuscation_exact"].append({"seed": seed, "correct": oks})
        print(f"B2 exact obfuscation seed {seed}: correct {oks}", flush=True)

    # C: fault injection (value +1 or -1 at a random coordinate of the residual stream, once)
    T = looped.tokens(NET, TOK, text)
    R = looped.loops(NET["cfg"]["loops"], len(T))
    nL, n, d = len(NET["layers"]), len(T), NET["cfg"]["d_model"]
    lanes = [len(text.encode()) + j for j in lane_ws]
    trials = a.trials if a.trials is not None else (120 if a.quick else 400)
    rows = []
    for k in range(trials):
        on_lane = k % 2 == 0                                       # half of the faults hit a bit lane on purpose
        tok = int(rng.choice(lanes)) if on_lane else int(rng.integers(0, n))
        f = (int(rng.integers(0, R)), int(rng.integers(0, nL)), tok, int(rng.integers(0, d)),
             float(rng.choice([-1.0, 1.0])))
        ok = forward(NET, T, R, fault=f) == hashlib.sha256(text.encode()).hexdigest()
        name, kind = dim_kind(f[3], dims)
        rows.append({"loop": f[0], "layer": f[1], "token": tok, "lane": tok in lanes, "dim": name,
                     "kind": kind, "masked": ok})
    summ = {}
    for r in rows:
        key = f"{'lane' if r['lane'] else 'other token'} / {r['kind']}"
        s = summ.setdefault(key, [0, 0])
        s[0] += 1
        s[1] += (not r["masked"])
    res["C_fault_injection"] = {"trials": trials, "by_target": {k: {"faults": v[0], "detected": v[1]}
                                                                for k, v in summ.items()}, "rows": rows}
    for k, v in sorted(summ.items()):
        print(f"C  {k:28s}: {v[1]:3d} of {v[0]:3d} faults changed the digest", flush=True)

    # D: weight noise (relative, on nonzero weights)
    res["D_weight_noise"] = {}
    for e in range(-16, -1):
        eps = 10.0 ** e
        ok = pmap(job_D, [(s, eps, t) for s in range(seeds) for t in sample])
        res["D_weight_noise"][f"1e{e}"] = sum(ok) / len(ok)
        print(f"D  weight noise eps 1e{e:+d}: correct {sum(ok)}/{len(ok)}", flush=True)
        if not any(ok):
            break

    # E: float32 (the runner's numpy32 backend: every weight, activation and score in float32)
    res["E_float32"] = {t[:20] or "(empty)": ok for t, ok in zip(texts, pmap(job_E, [(t,) for t in texts]))}
    print(f"E  float32: correct {res['E_float32']}", flush=True)
    if POOL:
        POOL.close()
        POOL.join()

    res["net"] = os.path.relpath(a.net, HERE)
    res["seconds"] = time.time() - t0
    json.dump(res, open(os.path.join(HERE, a.out), "w"), indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
