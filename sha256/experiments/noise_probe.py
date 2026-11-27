#!/usr/bin/env python3
"""Where does the activation-noise plateau come from? Experiment A, restricted to named groups of dimensions.

  python noise_probe.py --net ../limbs/k1 --sigma 1e-6

Experiment A of robustness.py adds Gaussian noise of standard deviation sigma to every coordinate after every layer.
Here the noise goes only to the dimensions of chosen groups (names from the network's dims.json):
  only <group>    noise on that group alone: does this group break the digest by itself?
  all but <group> noise everywhere except that group: if the digest is then correct, the group is the bottleneck.
Same 4 texts as robustness.py --texts 4 and seeds 0..2 (the noise draws differ from robustness.py because the mask
changes the shapes drawn). Analysis only; no network is changed. Writes noise_probe_<net>_<sigma>.json.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import robustness as rb  # noqa: E402

GROUPS = {
    "position": r"pos|pos2|ptr|off",
    "lane geometry": r"cs|sn|g\dc|g\ds",
    "sums and carries": r"av[A-Z]|cin[A-Z]|co[A-Z]",
    "registers and operands": r"r[a-h]|H\d+|w\d+|pre|m\d+|S\d|s\d|ch|mj|wt|kt|gh\d|x[aewm]\d+",
}


CONTROL = {                     # --detail: the group "control and the rest", split further
    "constant indicators": r"one|is0|isl|iso|iscar|istop|rk|qsink|lm\d+|topm\d+|qtop\d+|sel\d|osel\d|thm\d|ge3|ge10"
                           r"|endc|off\d?",
    "round constants, position and byte bits": r"kc\d+|pb\d+|pf\d+|vb\d",
    "phase counter": r"ph\d+",
    "length, fetch and done": r"Lb\d+|lenb\d|fb\d|efs|done|gl|ctr\d+",
    "output": r"gth\d+|nib\d",
}


def groups_for(dims, detail=False):
    g = {k: {i for n, i in dims.items() if re.fullmatch(p, n)} for k, p in GROUPS.items()}
    used = set().union(*g.values())
    g["control and the rest"] = {i for i in dims.values() if i not in used}
    if detail:
        rest = g["control and the rest"]
        g = {k: {i for n, i in dims.items() if i in rest and re.fullmatch(p, n)} for k, p in CONTROL.items()}
        left = rest - set().union(*g.values())
        if left:
            g["other control"] = left
    return g


def forward(net, T, R, sigma, mask, rng):
    E = net["emb"]
    h = E[0][T[:, 0]].copy()
    for f in range(1, T.shape[1]):
        h += E[f][T[:, f]]
    n = len(T)
    causal = np.triu(np.ones((n, n), dtype=bool), 1)
    for _ in range(R):
        for L in net["layers"]:
            if L["heads"]:
                Q, K, V = h @ L["Wq"], h @ L["Wk"], h @ L["Wv"]
                outs, q0, v0 = [], 0, 0
                for hd in L["heads"]:
                    dk, dv = hd["dk"], hd["dv"]
                    s = (Q[:, q0:q0 + dk] / np.sqrt(dk)) @ K[:, q0:q0 + dk].T
                    if hd["mask"] == "causal":
                        s[causal] = -np.inf
                    outs.append(rb.softmax(s) @ V[:, v0:v0 + dv])
                    q0, v0 = q0 + dk, v0 + dv
                h = h + np.hstack(outs) @ L["Wo"]
            h = h + np.maximum(h @ L["W1"] + L["b1"], 0.0) @ L["W2"] + L["b2"]
            h[:, mask] += rng.normal(0.0, sigma, (n, len(mask)))
    logits = h @ net["W_out"] + net["b_out"]
    return "".join(net["cfg"]["alphabet"][i] for i in logits.argmax(-1))


def score(net, texts, sigma, mask, seeds):
    ok = 0
    for t in texts:
        T = rb.looped.tokens(net, rb.TOK, t)
        R = rb.looped.loops(net["cfg"]["loops"], len(T))
        ref = rb.hashlib.sha256(t.encode()).hexdigest()
        for s in range(seeds):
            ok += forward(net, T, R, sigma, mask, np.random.default_rng(s)) == ref
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default=os.path.join(HERE, "..", "limbs", "k1"))
    ap.add_argument("--sigma", type=float, default=1e-6)
    ap.add_argument("--texts", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--detail", action="store_true", help="split the group 'control and the rest' further")
    a = ap.parse_args()
    net = rb.looped.load(a.net)
    dims = json.load(open(os.path.join(a.net, "dims.json")))["dims"]
    texts = ["abc", "", "Grüße aus München", "x" * 120][:a.texts]     # as in robustness.py main()
    G = groups_for(dims, a.detail)
    allm = np.array(sorted(dims.values()))
    name = os.path.basename(os.path.normpath(a.net))
    total = len(texts) * a.seeds
    res = {"net": name, "sigma": a.sigma, "texts": texts, "seeds": a.seeds,
           "groups": {k: sorted(v) for k, v in G.items()}, "rows": {}}
    t0 = time.time()
    print(f"{name}, sigma {a.sigma:g}, {len(texts)} texts x {a.seeds} seeds\n")
    print("| Noise on | correct |\n|---|---:|")
    rows = [("all dimensions", allm)]
    for k, v in G.items():
        rows.append((f"only {k}", np.array(sorted(v))))
        rows.append((f"all but {k}", np.array(sorted(set(allm) - v))))
    for label, m in rows:
        ok = score(net, texts, a.sigma, m, a.seeds)
        res["rows"][label] = {"dims": int(len(m)), "correct": int(ok), "of": total}
        print(f"| {label} ({len(m)} dims) | {ok} / {total} |", flush=True)
        json.dump(res, open(os.path.join(HERE, f"noise_probe_{name}_{a.sigma:g}{'_detail' if a.detail else ''}.json"), "w"), indent=1)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(HERE, f"noise_probe_{name}_{a.sigma:g}{'_detail' if a.detail else ''}.json"), "w"), indent=1)
    print(f"\n{res['seconds']} s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
