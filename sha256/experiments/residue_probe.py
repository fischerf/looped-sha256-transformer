#!/usr/bin/env python3
"""Does noise pile up in the sum and carry dimensions? (analysis only; no network is changed)

  python residue_probe.py 8 2 1 8_ts     K values (k<K>/ or k<K>_ts/); text 'abc', seed 0

Gaussian noise (sigma 1e-6) goes only to the dimensions av*, cin*, co* after every layer, as in noise_probe.py. After
every loop the script records the smallest and largest value of these dimensions over all tokens. The builder clears
them with one ReLU unit, which subtracts relu(x): this removes positive leftovers but not negative ones, so negative
noise is expected to accumulate.
"""
import json, sys, os, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
import robustness as rb
import noise_probe as npb
for k in sys.argv[1:]:                      # "8", or "8_ts" for the two-sided variant
    d = f"../limbs/k{k}"
    net = rb.looped.load(d); dims = json.load(open(d + "/dims.json"))["dims"]
    g = npb.groups_for(dims)["sums and carries"]; mask = np.array(sorted(g))
    av = np.array(sorted(i for n, i in dims.items() if re.fullmatch(r"av[A-Z]|cin[A-Z]|co[A-Z]", n)))
    T = rb.looped.tokens(net, rb.TOK, "abc"); R = rb.looped.loops(net["cfg"]["loops"], len(T))
    # same forward as noise_probe, but record min and max of the sum/carry dims at the end of every loop
    E = net["emb"]; h = E[0][T[:, 0]].copy()
    for f in range(1, T.shape[1]): h += E[f][T[:, f]]
    n = len(T); causal = np.triu(np.ones((n, n), dtype=bool), 1); rng = np.random.default_rng(0)
    rec = []
    for t in range(R):
        for L in net["layers"]:
            if L["heads"]:
                Q, K, V = h @ L["Wq"], h @ L["Wk"], h @ L["Wv"]; outs, q0, v0 = [], 0, 0
                for hd in L["heads"]:
                    dk, dv = hd["dk"], hd["dv"]; s = (Q[:, q0:q0+dk] / np.sqrt(dk)) @ K[:, q0:q0+dk].T
                    if hd["mask"] == "causal": s[causal] = -np.inf
                    outs.append(rb.softmax(s) @ V[:, v0:v0+dv]); q0, v0 = q0+dk, v0+dv
                h = h + np.hstack(outs) @ L["Wo"]
            h = h + np.maximum(h @ L["W1"] + L["b1"], 0.0) @ L["W2"] + L["b2"]
            h[:, mask] += rng.normal(0.0, 1e-6, (n, len(mask)))
        rec.append((h[:, av].min(), h[:, av].max()))
    print(f"K={k}, {len(net['layers'])} layers, R={R}, sigma 1e-6 on sums/carries only; min/max of av,cin,co after loop:")
    for t in (0, 1, 3, 7, 15, 31, 63, 95, R - 1): print(f"  loop {t+1:4d}: min {rec[t][0]: .3e}  max {rec[t][1]: .3e}")
