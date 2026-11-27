#!/usr/bin/env python3
"""Numerical audit of the transformers of Looped Weight-Space Programming (weights/) and of the SHA-256 networks.

For every network and a fixed input, the reference is the network's own output in float64 with the unchanged
weights. Each perturbation is judged by one question: is the output still identical to the reference?

  A   Gaussian noise of standard deviation sigma added to the residual stream after every layer
  D   every weight w -> w (1 + eps z), z standard normal
  B2  exact reordering: signed permutations of the residual basis and inside heads, permuted MLP units with
      power-of-two scales (exact in floating point; only the order of summation changes)
  B   dense obfuscation: random orthogonal residual basis and head mixing, permuted units with positive scales
      (function-preserving in exact arithmetic; every weight matrix becomes dense)
  E   float32: every weight, activation and attention score in float32

  python audit/audit_wsp.py                 all networks (about an hour)
  python audit/audit_wsp.py --nets hanoi parity --seeds 3

Writes audit/results.json and prints a table. For networks with a checker in weights/run.py, the reference output
is also checked for correctness.
"""
import argparse
import importlib
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "external", "LoopedWSP", "weights"))
sys.path.insert(0, os.path.join(ROOT, "external", "LoopedWSP", "weights", "more_networks", "runner"))
RUN = importlib.import_module("run")            # weights/run.py: the ten networks of the paper's main results
import looped  # noqa: E402                     weights/more_networks/runner/looped.py: the other networks


# ------------------------------------------------------------------ a dense copy of a network, in either format
def dense_run_net(name):
    net = RUN.load(name)
    sp = lambda S: _sparse_to_dense(S, net["cfg"]["d_model"])
    L2 = []
    for L in net["layers"]:
        M = {"heads": [tuple(h) for h in L["heads"]], "W1": sp(L["W1"]), "b1": L["b1"], "W2": sp(L["W2"]),
             "b2": L["b2"]}
        if L["heads"]:
            M.update({k: sp(L[k]) for k in ("Wq", "Wk", "Wv", "Wo")})
        L2.append(M)
    return {"cfg": net["cfg"], "emb": net["emb"], "W_out": sp(net["W_out"]), "b_out": net["b_out"], "layers": L2}


def _sparse_to_dense(S, d):
    if isinstance(S, np.ndarray):
        return S
    nrow = int(S.rows.max()) + 1 if len(S.rows) else 1           # fix_shapes pads to the true number of rows
    A = np.zeros((nrow, S.ncol))
    cols = np.repeat(S.cols, np.diff(np.append(S.starts, len(S.vals))))
    A[S.rows, cols] = S.vals
    return A


def dense_looped_net(folder):
    net = looped.load(folder)
    for L in net["layers"]:
        L["heads"] = [(h["dk"], h["dv"], h["mask"]) for h in L["heads"]]
    return net


def fix_shapes(net):
    """Sparse matrices only know their nonzero rows: pad every input dimension to the true size."""
    d = net["cfg"]["d_model"]
    for L in net["layers"]:
        for k in ("Wq", "Wk", "Wv", "W1"):
            if k in L and L[k].shape[0] != d:
                A = np.zeros((d, L[k].shape[1]))
                A[:L[k].shape[0]] = L[k]
                L[k] = A
        if L["heads"]:
            sv = sum(h[1] for h in L["heads"])
            if L["Wo"].shape[0] != sv:
                A = np.zeros((sv, L["Wo"].shape[1]))
                A[:L["Wo"].shape[0]] = L["Wo"]
                L["Wo"] = A
        if L["W2"].shape[0] != L["W1"].shape[1]:
            A = np.zeros((L["W1"].shape[1], L["W2"].shape[1]))
            A[:L["W2"].shape[0]] = L["W2"]
            L["W2"] = A
    if net["W_out"].shape[0] != d:
        A = np.zeros((d, net["W_out"].shape[1]))
        A[:net["W_out"].shape[0]] = net["W_out"]
        net["W_out"] = A
    return net


# ------------------------------------------------------------------ running a (possibly perturbed) network
class Noise:
    sigma, rng = 0.0, None


class Cap:
    """Most tokens a generating network may write: twice the reference's length (a longer answer is wrong anyway;
    without a cap a perturbed network that never writes its end token would run up to 2 million tokens)."""
    n = None


def run_format_forward(net, toks):
    """weights/run.py's generate(), with run.layer replaced by the same computation that keeps the weights' dtype
    (run.layer divides by np.sqrt(dk), a float64 scalar, which would turn float32 into float64), adds the noise, and
    keeps the key/value cache in the weights' dtype."""
    orig_layer, orig_add = RUN.layer, RUN.Cache.add

    def layer(L, h, cache):
        dt = h.dtype
        if L["heads"]:
            Q, K, V = h @ L["Wq"], h @ L["Wk"], h @ L["Wv"]
            if cache is not None:
                K, V = cache.add(K, V)
            outs, q0, v0 = [], 0, 0
            for dk, dv in L["heads"]:
                s = Q[:, q0:q0 + dk] @ K[:, q0:q0 + dk].T / dt.type(np.sqrt(dk))
                outs.append(RUN.softmax(s) @ V[:, v0:v0 + dv])
                q0, v0 = q0 + dk, v0 + dv
            h = h + np.hstack(outs) @ L["Wo"]
        h = h + np.maximum(h @ L["W1"] + L["b1"], 0.0) @ L["W2"] + L["b2"]
        if Noise.sigma:
            h = h + Noise.rng.normal(0.0, Noise.sigma, h.shape).astype(dt)
        return h

    def add(self, K, V):
        n = self.n + len(K)
        if self.K is None or n > len(self.K):
            K2, V2 = np.empty((2 * n, K.shape[1]), K.dtype), np.empty((2 * n, V.shape[1]), V.dtype)
            if self.n:
                K2[:self.n], V2[:self.n] = self.K[:self.n], self.V[:self.n]
            self.K, self.V = K2, V2
        self.K[self.n:n], self.V[self.n:n] = K, V
        self.n = n
        return self.K[:n], self.V[:n]

    RUN.layer, RUN.Cache.add = layer, add
    try:
        # The cap may only lower max_new. Raising it (parity, chains and graph have max_new = 1 and no out_token) made
        # generate() try to append a token and crash, and the crash counted as "different" (bug found 2026-11-26).
        old = net["cfg"]["max_new"]
        cap = Cap.n if old is None or (Cap.n is not None and Cap.n < old) else old
        cfg = dict(net["cfg"], max_new=cap)
        net2 = dict(net, cfg=cfg, layers=[dict(L, heads=[tuple(h[:2]) for h in L["heads"]]) for L in net["layers"]])
        return tuple(RUN.generate(net2, toks))
    finally:
        RUN.layer, RUN.Cache.add = orig_layer, orig_add


def looped_forward(net, T):
    dt = net["emb"][0].dtype
    E = net["emb"]
    h = E[0][T[:, 0]].copy()
    for f in range(1, T.shape[1]):
        h += E[f][T[:, f]]
    n = len(T)
    causal = np.triu(np.ones((n, n), dtype=bool), 1)
    R = looped.loops(net["cfg"]["loops"], n)
    for _ in range(R):
        for L in net["layers"]:
            if L["heads"]:
                Q, K, V = h @ L["Wq"], h @ L["Wk"], h @ L["Wv"]
                outs, q0, v0 = [], 0, 0
                for dk, dv, mask in L["heads"]:
                    s = (Q[:, q0:q0 + dk] / dt.type(math.sqrt(dk))) @ K[:, q0:q0 + dk].T
                    if mask == "causal":
                        s[causal] = -np.inf
                    s = s - s.max(-1, keepdims=True)
                    e = np.exp(s)
                    outs.append((e / e.sum(-1, keepdims=True)) @ V[:, v0:v0 + dv])
                    q0, v0 = q0 + dk, v0 + dv
                h = h + np.hstack(outs) @ L["Wo"]
            h = h + np.maximum(h @ L["W1"] + L["b1"], 0) @ L["W2"] + L["b2"]
            if Noise.sigma:
                h = h + Noise.rng.normal(0.0, Noise.sigma, h.shape).astype(dt)
    return tuple((h @ net["W_out"] + net["b_out"]).argmax(-1))


# ------------------------------------------------------------------ perturbations of the weights
def mapnet(net, f_emb, f_mat):
    out = {"cfg": net["cfg"], "emb": [f_emb(E) for E in net["emb"]], "W_out": f_mat("W_out", net["W_out"]),
           "b_out": f_mat("b_out", net["b_out"]), "layers": []}
    for L in net["layers"]:
        out["layers"].append({k: (f_mat(k, v) if isinstance(v, np.ndarray) else v) for k, v in L.items()})
    return out


def as_dtype(net, dt):
    return mapnet(net, lambda E: E.astype(dt), lambda k, v: v.astype(dt))


def weight_noise(net, eps, rng):
    g = lambda v: v * (1 + eps * rng.normal(size=v.shape))
    return mapnet(net, g, lambda k, v: g(v))


def rand_orth(rng, n):
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.sign(np.diag(r))


def signed_perm(rng, n):
    P = np.zeros((n, n))
    P[np.arange(n), rng.permutation(n)] = rng.choice([-1.0, 1.0], n)
    return P


def transform(net, rng, exact):
    """B2 (exact=True) or B: residual basis h -> h Q, per head q,k -> q A, k A and v -> v C, units permuted+scaled."""
    mk = signed_perm if exact else rand_orth
    d = net["cfg"]["d_model"]
    Q = mk(rng, d)
    out = {"cfg": net["cfg"], "emb": [E @ Q for E in net["emb"]], "W_out": Q.T @ net["W_out"],
           "b_out": net["b_out"].copy(), "layers": []}
    for L in net["layers"]:
        M = {"heads": L["heads"]}
        if L["heads"]:
            sk, sv = sum(h[0] for h in L["heads"]), sum(h[1] for h in L["heads"])
            A, C = np.zeros((sk, sk)), np.zeros((sv, sv))
            q0 = v0 = 0
            for h in L["heads"]:
                A[q0:q0 + h[0], q0:q0 + h[0]] = mk(rng, h[0])
                C[v0:v0 + h[1], v0:v0 + h[1]] = mk(rng, h[1])
                q0, v0 = q0 + h[0], v0 + h[1]
            M["Wq"], M["Wk"] = Q.T @ L["Wq"] @ A, Q.T @ L["Wk"] @ A
            M["Wv"], M["Wo"] = Q.T @ L["Wv"] @ C, C.T @ L["Wo"] @ Q
        ff = L["W1"].shape[1]
        perm = rng.permutation(ff)
        sc = 2.0 ** rng.integers(-3, 4, ff) if exact else np.exp(rng.uniform(-1, 1, ff))
        M["W1"] = (Q.T @ L["W1"])[:, perm] * sc
        M["b1"] = L["b1"][perm] * sc
        M["W2"] = (L["W2"][perm, :] / sc[:, None]) @ Q
        M["b2"] = L["b2"] @ Q
        out["layers"].append(M)
    return out


# ------------------------------------------------------------------ the networks and their inputs
def run_net_case(name, arg_fn):
    def make():
        net = fix_shapes(dense_run_net(name))
        io = net["cfg"]["io"]
        arg = arg_fn()
        INPUTS[name] = arg
        toks = RUN.prompt(name, io, arg)
        return net, (lambda n: run_format_forward(n, toks)), (lambda out: run_check(name, io, toks, arg, out))
    return make


def run_check(name, io, toks, arg, out):
    gen = list(out)
    if name in ("hanoi", "checker"):
        valid, goal, m, best = RUN.check(name, int(arg), io, gen)
        return bool(valid and goal and m == best)
    if name == "maze":
        q = "".join(io["charset"][t[2]] for t in toks)
        return bool(RUN.maze_check(q, RUN.answer(name, io, gen).replace("\n", ""), math.isqrt(len(toks)))[1])
    if name in ("parity", "chains", "graph"):
        return RUN.answer(name, io, gen) == RUN.truth(name, toks, io)
    return None                                                   # no checker in run.py for the BIG-Bench tasks


def looped_case(folder, text=None):
    def make():
        path = os.path.join(ROOT, folder)
        net = dense_looped_net(path)
        tok = looped.load_tokenizer(path)
        t = text if text is not None else open(os.path.join(path, "example_input.txt"), encoding="utf-8",
                                               newline="").read()
        T = looped.tokens(net, tok, t)
        check = None
        if folder.startswith("sha256"):
            import hashlib
            want = hashlib.sha256(t.encode()).hexdigest()
            alpha = net["cfg"]["alphabet"]
            check = lambda out: "".join(alpha[i] for i in out) == want
        return net, (lambda n: looped_forward(n, T)), check
    return make


def seeded(fn, seed=0):
    """Make run.random_input() reproducible. It creates its own random.Random() without a seed, so seeding the global
    generator (as an earlier version did) had no effect, and every run drew a new input (bug found 2026-11-26).
    Hand it a seeded generator instead."""
    def g():
        import random as _r
        orig = _r.Random
        rng = orig(seed)
        _r.Random = lambda *_a: rng
        try:
            return fn()
        finally:
            _r.Random = orig
    return g


INPUTS = {}  # name -> the input text of run.py networks, saved into results.json


CASES = {
    "maze": run_net_case("maze", seeded(lambda: RUN.random_input("maze", 11))),
    "hanoi": run_net_case("hanoi", lambda: "5"),
    "checker": run_net_case("checker", lambda: "3"),
    "parity": run_net_case("parity", seeded(lambda: RUN.random_input("parity", 64))),
    "chains": run_net_case("chains", seeded(lambda: RUN.random_input("chains", 8))),
    "graph": run_net_case("graph", seeded(lambda: RUN.random_input("graph", 20))),
    "boolean_expressions": run_net_case("boolean_expressions", lambda: "( ( False ) ) or ( True ) is"),
    "dyck_languages": run_net_case("dyck_languages", lambda: (
        "Complete the rest of the sequence, making sure that the parentheses are closed properly. Input: [ { [ ( ) ] }")),
    "clrs_lcs_length": looped_case("external/LoopedWSP/weights/more_networks/clrs_lcs_length"),
    "clrs_scc": looped_case("external/LoopedWSP/weights/more_networks/clrs_scc"),
    "clrs_mst_prim": looped_case("external/LoopedWSP/weights/more_networks/clrs_mst_prim"),
    "planbench_blocksworld": looped_case("external/LoopedWSP/weights/more_networks/planbench_blocksworld"),
    "planbench_logistics": looped_case("external/LoopedWSP/weights/more_networks/planbench_logistics"),
    "satlib": looped_case("external/LoopedWSP/weights/more_networks/satlib"),
    "sha256_original": looped_case("sha256", "abc"),
    "sha256_k16": looped_case("sha256/limbs/k16", "abc"),
    "sha256_k8": looped_case("sha256/limbs/k8", "abc"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", default=list(CASES))
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"))
    a = ap.parse_args()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    levels = [10.0 ** e for e in range(-16, 0)]
    for name in a.nets:
        t0 = time.time()
        net, fwd, check = CASES[name]()
        Noise.sigma, Cap.n = 0.0, None
        ref = fwd(net)
        Cap.n = 2 * len(ref) + 8
        t_ref = time.time() - t0
        # Sanity check: the unperturbed network under the audit's own settings must reproduce the reference. Without
        # it, a crash in the harness would be counted as fragility of the network.
        if fwd(net) != ref:
            raise SystemExit(f"{name}: the unperturbed network does not reproduce its reference; harness error")
        r = {"reference_correct": check(ref) if check else None, "seconds_per_run": round(t_ref, 2),
             "d_model": net["cfg"]["d_model"], "layers": len(net["layers"])}
        if name in INPUTS:
            r["input"] = INPUTS[name]
        print(f"{name}: reference {'correct' if r['reference_correct'] else r['reference_correct']}, "
              f"{t_ref:.1f} s per run", flush=True)

        def same(n):
            try:
                with np.errstate(all="ignore"):
                    return fwd(n) == ref
            except Exception as e:                                     # noqa: BLE001 - a crash counts as different
                print(f"    (run crashed: {type(e).__name__}: {e})", flush=True)
                return False

        def sweep(make):
            best = None
            for lv in levels:
                if all(make(lv, s) for s in range(a.seeds)):
                    best = lv
                else:
                    break
            return best

        def act(lv, s):
            Noise.sigma, Noise.rng = lv, np.random.default_rng(s)
            try:
                return same(net)
            finally:
                Noise.sigma = 0.0
        r["A_max_activation_noise"] = sweep(act)
        r["D_max_weight_noise"] = sweep(lambda lv, s: same(weight_noise(net, lv, np.random.default_rng(100 + s))))
        r["B2_reorder_exact"] = all(same(transform(net, np.random.default_rng(200 + s), True)) for s in range(a.seeds))
        r["B_dense_obfuscation"] = all(same(transform(net, np.random.default_rng(300 + s), False))
                                       for s in range(a.seeds))
        r["E_float32"] = same(as_dtype(net, np.float32))
        r["seconds_total"] = round(time.time() - t0, 1)
        res[name] = r
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"  {json.dumps(r)}", flush=True)
    print("\n| Network | reference correct | A: max activation noise | D: max weight noise | B2 reorder | "
          "B dense obfuscation | E float32 |\n|---|---|---:|---:|---|---|---|")
    fmt = lambda x: "< 1e-16" if x is None else f"{x:.0e}"
    yn = lambda b: "exact" if b else "breaks"
    for name, r in res.items():
        print(f"| {name} | {'–' if r['reference_correct'] is None else ('yes' if r['reference_correct'] else 'NO')} | "
              f"{fmt(r['A_max_activation_noise'])} | {fmt(r['D_max_weight_noise'])} | {yn(r['B2_reorder_exact'])} | "
              f"{yn(r['B_dense_obfuscation'])} | {yn(r['E_float32'])} |")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
