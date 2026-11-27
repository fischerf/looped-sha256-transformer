#!/usr/bin/env python3
"""Localise a numerical fault: run the network in a lower precision and report the first loop and layer at which the
bit lanes' registers differ from a reference SHA-256, and by how much the bits have left 0 and 1 before that.

  python localize.py [--dtype float32] [--text abc]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "external", "LoopedWSP", "weights", "more_networks", "runner"))
import build as B  # noqa: E402
import check  # noqa: E402
import looped  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--text", default="abc")
    a = ap.parse_args()
    dt = np.dtype(a.dtype)
    net = check.NET
    c = lambda x: np.asarray(x, dtype=dt)
    E = [c(e) for e in net["emb"]]
    Ls = [{k: (c(v) if isinstance(v, np.ndarray) else v) for k, v in L.items()} for L in net["layers"]]
    data = a.text.encode()
    T = looped.tokens(net, check.TOK, a.text)
    R = looped.loops(net["cfg"]["loops"], len(T))
    ref = check.ref_states(data)
    lanes = slice(len(data) + B.LANE0, len(data) + B.LANE0 + 32)
    reg = [B.D(f"r{x}") for x in B.REG]
    n = len(T)
    causal = np.triu(np.ones((n, n), dtype=bool), 1)
    h = E[0][T[:, 0]].copy()
    for f in range(1, T.shape[1]):
        h += E[f][T[:, f]]
    worst = 0.0
    for t in range(min(R, len(ref))):
        for li, L in enumerate(Ls):
            if L["heads"]:
                Q, K, V = h @ L["Wq"], h @ L["Wk"], h @ L["Wv"]
                outs, q0, v0 = [], 0, 0
                for hd in L["heads"]:
                    dk, dv = hd["dk"], hd["dv"]
                    s = (Q[:, q0:q0 + dk] / dt.type(np.sqrt(dk))) @ K[:, q0:q0 + dk].T
                    if hd["mask"] == "causal":
                        s[causal] = -np.inf
                    s = s - s.max(-1, keepdims=True)
                    e = np.exp(s)
                    outs.append((e / e.sum(-1, keepdims=True)) @ V[:, v0:v0 + dv])
                    q0, v0 = q0 + dk, v0 + dv
                h = h + np.hstack(outs) @ L["Wo"]
            h = h + np.maximum(h @ L["W1"] + L["b1"], 0) @ L["W2"] + L["b2"]
        bits = h[lanes][:, reg].astype(np.float64)
        dev = float(np.abs(bits - np.round(bits)).max())
        words = [sum(int(round(v)) << i for i, v in enumerate(bits[:, k])) & 0xFFFFFFFF for k in range(8)]
        wrong = [B.REG[k] for k in range(8) if words[k] != ref[t][0][k]]
        if wrong:
            k = B.REG.index(wrong[0])
            bad = [i for i in range(32) if (words[k] >> i & 1) != (ref[t][0][k] >> i & 1)]
            print(f"{a.dtype}: first wrong round {t} (loop {t}); registers {wrong}; register {wrong[0]}: lanes "
                  f"{bad} differ. Largest |bit - round(bit)| before: {worst:.2e}, in this loop: {dev:.2e}")
            return
        worst = max(worst, dev)
    print(f"{a.dtype}: all {min(R, len(ref))} rounds correct; largest |bit - round(bit)| {worst:.2e}")


if __name__ == "__main__":
    main()
