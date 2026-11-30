#!/usr/bin/env python3
"""Precision ladder: which SHA-256 networks stay exact in which floating-point format?

  python precision_ladder.py                       all networks, float64 / float32 / float16 / bfloat16
  python precision_ladder.py --limbs k8_bp k1_bp   other variants from ../limbs (stored under their folder name)
                                                   (resumes: cells already in precision_ladder.json are kept)

The generic forward of runner/looped.py in torch on the CPU, with every weight, activation and attention score in the
given dtype (no mixed precision). Each cell: correct digests out of the test texts, checked against hashlib.
Writes precision_ladder.json.

  --device cuda --out precision_ladder_rtx3060.json   the same forward on a GPU (default: cpu), into another file
"""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SHA = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(SHA, "..", "external", "LoopedWSP", "weights", "more_networks", "runner"))
import looped  # noqa: E402

NETS = {"original": SHA, **{f"K={k}": os.path.join(SHA, "limbs", f"k{k}") for k in (32, 16, 8, 4, 2, 1)}}
DTYPES = {"float64": torch.float64, "float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
TEXTS = ["", "abc", "Grüße aus München — 日本語 🙂", "x" * 56]
DEVICE = "cpu"


def forward(net, T, dt):
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=dt, device=DEVICE)  # noqa: E731
    E = [t(e) for e in net["emb"]]
    Ls = [{k: (t(v) if isinstance(v, np.ndarray) else v) for k, v in L.items()} for L in net["layers"]]
    Tt = torch.as_tensor(T, device=DEVICE)
    h = E[0][Tt[:, 0]]
    for f in range(1, T.shape[1]):
        h = h + E[f][Tt[:, f]]
    n = len(T)
    causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=DEVICE), 1)
    R = looped.loops(net["cfg"]["loops"], n)
    with torch.no_grad():
        for _ in range(R):
            for L in Ls:
                if L["heads"]:
                    Q, K, V = h @ L["Wq"], h @ L["Wk"], h @ L["Wv"]
                    outs, q0, v0 = [], 0, 0
                    for hd in L["heads"]:
                        dk, dv = hd["dk"], hd["dv"]
                        s = (Q[:, q0:q0 + dk] / math.sqrt(dk)) @ K[:, q0:q0 + dk].T
                        if hd["mask"] == "causal":
                            s = s.masked_fill(causal, -math.inf)
                        s = s - s.max(dim=-1, keepdim=True).values
                        e = torch.exp(s)
                        outs.append((e / e.sum(dim=-1, keepdim=True)) @ V[:, v0:v0 + dv])
                        q0, v0 = q0 + dk, v0 + dv
                    h = h + torch.cat(outs, dim=1) @ L["Wo"]
                h = h + torch.relu(h @ L["W1"] + L["b1"]) @ L["W2"] + L["b2"]
        logits = (h @ t(net["W_out"]) + t(net["b_out"])).float()
    return looped.emit(net, logits.cpu().numpy())


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limbs", nargs="*", metavar="k8_bp",
                    help="test these folders of ../limbs instead of the default networks (e.g. k8_bp k1_ts_bp)")
    ap.add_argument("--lengths", type=int, nargs="*", metavar="N",
                    help="instead of the 4 test texts: one pseudo-random printable message of each length N (bytes, "
                         "at most 1975), stored as '<dtype> @ <N> B'")
    ap.add_argument("--dtypes", nargs="*", choices=list(DTYPES), help="only these formats")
    ap.add_argument("--device", default="cpu", help="torch device (default: cpu)")
    ap.add_argument("--out", default="precision_ladder.json", help="result file in this folder")
    a = ap.parse_args()
    global DEVICE
    DEVICE = a.device
    nets = {x: os.path.join(SHA, "limbs", x) for x in a.limbs} if a.limbs else NETS
    out = os.path.join(HERE, a.out)
    res = json.load(open(out)) if os.path.exists(out) else {}      # resume: keep the cells already measured
    if a.lengths:
        import random
        for name, path in nets.items():
            net, tok = looped.load(path), looped.load_tokenizer(path)
            for n in a.lengths:
                rng = random.Random(n)
                x = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,")
                            for _ in range(n))
                for dn in a.dtypes or DTYPES:
                    key = f"{dn} @ {n} B"
                    if key in res.setdefault(name, {}):
                        continue
                    t0 = time.time()
                    ok = forward(net, looped.tokens(net, tok, x), DTYPES[dn]) == hashlib.sha256(x.encode()).hexdigest()
                    res[name][key] = int(ok)
                    print(f"{name:9s} {key:20s}: {'correct' if ok else 'WRONG'}  ({time.time() - t0:.0f} s)", flush=True)
                    json.dump(res, open(out, "w"), indent=1)
        return
    for name, path in nets.items():
        net, tok = looped.load(path), looped.load_tokenizer(path)
        res.setdefault(name, {})
        for dn, dt in DTYPES.items():
            if dn in res[name]:
                continue
            t0 = time.time()
            ok = sum(forward(net, looped.tokens(net, tok, x), dt) == hashlib.sha256(x.encode()).hexdigest()
                     for x in TEXTS)
            res[name][dn] = ok
            print(f"{name:9s} {dn:9s}: {ok}/{len(TEXTS)} correct  ({time.time() - t0:.0f} s)", flush=True)
            json.dump(res, open(out, "w"), indent=1)
    print("\n| Network | " + " | ".join(DTYPES) + " |\n|---|" + "---:|" * len(DTYPES))
    for name, r in res.items():
        print(f"| {name} | " + " | ".join(f"{r[d]} / {len(TEXTS)}" for d in DTYPES) + " |")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
