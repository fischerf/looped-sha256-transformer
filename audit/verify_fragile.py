#!/usr/bin/env python3
"""Independent check of the audit's fragility findings with the networks' OWN runners.

Background (2026-11-26): the first audit reported parity, chains and graph as fragile (break at noise 1e-16, under
exact reordering and in float32). That turned out to be a harness bug in audit_wsp.py: after the reference run it
raised max_new from 1 to 10, so every later run crashed in generate() and each crash counted as "different". This
script checks the corrected picture without the audit's run_format_forward:

Part 1, weights/run.py networks (parity, chains, graph). Each run uses run.load() and run.generate() unchanged and is
judged against run.truth() (an independent answer), on N random inputs from run.random_input():
  base   the unchanged network
  D      every weight w -> w (1 + eps z) (the sparse values, embeddings and biases)
  A      Gaussian noise sigma added to the residual stream after every layer (a wrapper around run.layer, which is
         called unchanged)
  B2     exact reordering: signed permutation of the residual basis and inside heads, permuted MLP units with
         power-of-two scales (audit_wsp.transform(exact=True)); the result is stored again in run.py's sparse format
  B      dense random orthogonal change of basis (audit_wsp.transform(exact=False)), sparse format again
  E32    float32 rounding: every weight rounded to float32, and the residual stream rounded to float32 after the
         embedding and after every layer. run.py has no float32 path, so arithmetic inside a layer stays float64;
         this is a weaker test than full float32.

Part 2, clrs_mst_prim (the audit's "partly fragile" network): the generic runner's own backends (numpy, numpy32,
torch64) against each other and against the audit's re-implementation, on the network's example input.

  python audit/verify_fragile.py [--n 20]      -> prints a table; save the output as evidence
"""
import argparse
import math
import os
import random
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_wsp as AW  # noqa: E402  (also puts weights/ and the runner on sys.path)

RUN = AW.RUN
looped = AW.looped


# ------------------------------------------------------------------ run.py networks, perturbed in run.py's own format
def to_sparse(A):
    A = np.asarray(A, dtype=np.float64)
    flat = A.reshape(-1)
    idx = np.flatnonzero(flat)
    return RUN.Sparse(A.shape, idx, flat[idx])


def dense_to_run(dnet):
    """A dense net (audit format) back into run.py's format: Sparse matrices, dense biases and embeddings."""
    out = {"cfg": dnet["cfg"], "emb": [np.asarray(E, dtype=np.float64) for E in dnet["emb"]],
           "W_out": to_sparse(dnet["W_out"]), "b_out": np.asarray(dnet["b_out"], dtype=np.float64), "layers": []}
    for L in dnet["layers"]:
        M = {"heads": [list(h[:2]) for h in L["heads"]], "W1": to_sparse(L["W1"]), "b1": np.asarray(L["b1"], float),
             "W2": to_sparse(L["W2"]), "b2": np.asarray(L["b2"], float)}
        if L["heads"]:
            M.update({k: to_sparse(L[k]) for k in ("Wq", "Wk", "Wv", "Wo")})
        out["layers"].append(M)
    return out


def map_run_net(net, f):
    """Apply f to every weight array of a run.py net (Sparse values, embeddings, biases); returns a copy."""
    def sp(S):
        T = RUN.Sparse.__new__(RUN.Sparse)
        T.ncol, T.rows, T.cols, T.starts = S.ncol, S.rows, S.cols, S.starts
        T.vals = f(S.vals)
        return T
    out = {"cfg": net["cfg"], "emb": [f(E) for E in net["emb"]], "W_out": sp(net["W_out"]), "b_out": f(net["b_out"]),
           "layers": []}
    for L in net["layers"]:
        M = {"heads": L["heads"]}
        for k, v in L.items():
            if k != "heads":
                M[k] = sp(v) if isinstance(v, RUN.Sparse) else f(v)
        out["layers"].append(M)
    return out


class Hook:
    """Wraps run.layer (called unchanged) to add noise or to round the residual stream to float32 after each layer."""
    sigma, rng, round32 = 0.0, None, False


_orig_layer = RUN.layer


def _hooked_layer(L, h, cache):
    h = _orig_layer(L, h, cache)
    if Hook.sigma:
        h = h + Hook.rng.normal(0.0, Hook.sigma, h.shape)
    if Hook.round32:
        h = h.astype(np.float32).astype(np.float64)
    return h


_orig_forward = RUN.forward


def _hooked_forward(net, toks, p0, R, caches=None):
    # round the embedding sum too, when rounding to float32; otherwise run.forward unchanged
    if not Hook.round32:
        return _orig_forward(net, toks, p0, R, caches)
    T = np.asarray(toks, dtype=np.int64)
    if net["cfg"]["position_field"]:
        T = np.column_stack([T, p0 + np.arange(len(T))])
    h = net["emb"][0][T[:, 0]].copy()
    for f in range(1, T.shape[1]):
        h += net["emb"][f][T[:, f]]
    h = h.astype(np.float32).astype(np.float64)
    for t in range(R):
        for l, L in enumerate(net["layers"]):
            h = RUN.layer(L, h, caches[t][l] if caches else None)
    rows = h if net["cfg"]["readout"] == "all" else h[-1:]
    return rows @ net["W_out"] + net["b_out"]


RUN.layer = _hooked_layer
RUN.forward = _hooked_forward


def answer_ok(name, net, arg):
    io = net["cfg"]["io"]
    toks = RUN.prompt(name, io, arg)
    try:
        with np.errstate(all="ignore"):
            gen = RUN.generate(net, toks)
        return RUN.answer(name, io, gen) == RUN.truth(name, toks, io)
    except Exception as e:  # noqa: BLE001
        print(f"    crash: {type(e).__name__}: {e}")
        return False


SIZES = {"parity": 64, "chains": 8, "graph": 20}


def part1(n):
    rows = []
    for name in ("parity", "chains", "graph"):
        # run.random_input() makes an unseeded random.Random(); hand it a seeded one so the inputs are reproducible
        args, orig = [], random.Random
        for i in range(n):
            seeded = orig(1000 * i + 7)
            random.Random = lambda *_a, _r=seeded: _r
            try:
                args.append(RUN.random_input(name, SIZES[name]))
            finally:
                random.Random = orig
        net = RUN.load(name)
        dnet = AW.fix_shapes(AW.dense_run_net(name))
        res = {}
        res["base"] = sum(answer_ok(name, net, a) for a in args)
        # B2 and B: two seeds each, every input
        res["B2"] = sum(answer_ok(name, dense_to_run(AW.transform(dnet, np.random.default_rng(200 + s), True)), a)
                        for s in range(2) for a in args)
        res["B"] = sum(answer_ok(name, dense_to_run(AW.transform(dnet, np.random.default_rng(300 + s), False)), a)
                       for s in range(2) for a in args)
        for eps in (1e-12, 1e-8, 1e-6):
            g = np.random.default_rng(100)
            res[f"D {eps:.0e}"] = sum(
                answer_ok(name, map_run_net(net, lambda v: v * (1 + eps * g.normal(size=np.shape(v)))), a)
                for a in args)
        for sig in (1e-12, 1e-8, 1e-6):
            Hook.sigma, Hook.rng = sig, np.random.default_rng(0)
            try:
                res[f"A {sig:.0e}"] = sum(answer_ok(name, net, a) for a in args)
            finally:
                Hook.sigma = 0.0
        net32 = map_run_net(net, lambda v: np.asarray(v).astype(np.float32).astype(np.float64))
        Hook.round32 = True
        try:
            res["E32"] = sum(answer_ok(name, net32, a) for a in args)
        finally:
            Hook.round32 = False
        rows.append((name, res))
        print(name, res, flush=True)
    return rows


def part2():
    path = os.path.join(ROOT, "external", "LoopedWSP", "weights", "more_networks", "clrs_mst_prim")
    net = looped.load(path)
    tok = looped.load_tokenizer(path)
    text = open(os.path.join(path, "example_input.txt"), encoding="utf-8", newline="").read()
    out = {}
    for b in ("numpy", "numpy32", "torch64"):
        try:
            out[b] = looped.run(net, tok, text, backend=b)[0]
        except Exception as e:  # noqa: BLE001
            out[b] = f"ERROR {type(e).__name__}: {e}"
    # the audit's own re-implementation, float64 and float32
    case = AW.CASES["clrs_mst_prim"]
    anet, fwd, _ = case()
    alpha = anet["cfg"]["alphabet"]
    out["audit float64"] = "".join(alpha[i] for i in fwd(anet))
    out["audit float32"] = "".join(alpha[i] for i in fwd(AW.as_dtype(anet, np.float32)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    print(f"Part 1: weights/run.py networks, {a.n} random inputs each; B2 and B with 2 seeds (2 x {a.n} runs)\n")
    rows = part1(a.n)
    cols = list(rows[0][1])
    print("\n| Network | " + " | ".join(cols) + " |")
    print("|---|" + "---:|" * len(cols))
    for name, res in rows:
        tot = {c: (2 * a.n if c in ("B2", "B") else a.n) for c in cols}
        print(f"| {name} | " + " | ".join(f"{res[c]}/{tot[c]}" for c in cols) + " |")
    print("\nPart 2: clrs_mst_prim on its example input, the runner's own backends and the audit's re-implementation\n")
    out = part2()
    ref = out["numpy"]
    for k, v in out.items():
        same = "identical to numpy" if v == ref else "DIFFERS from numpy"
        print(f"  {k:14s} {same}   ({len(v)} chars)")
    print("\n  numpy output (first 300 chars):", repr(ref[:300]))
    for k, v in out.items():
        if v != ref:
            print(f"  {k} output (first 300 chars):", repr(v[:300]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
