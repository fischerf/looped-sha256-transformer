#!/usr/bin/env python3
"""Does the float32 result depend on the backend? (analysis only; no network is changed)

  python float32_backends.py                  K = 32, 16, 8
  python float32_backends.py --limbs k16      only these folders of ../limbs

Three float32 implementations of the same generic forward pass, every weight, activation and score in float32:
  numpy32   the runner's own backend, looped.forward_numpy(..., np.float32)   (experiment E of robustness.py).
            It scales the scores after the product: (q k^T) * (1 / sqrt(dk)), as a fused GPU kernel does
  numpy32q  numpy again, but the query is scaled first: (q / sqrt(dk)) k^T    (as audit/audit_wsp.py and torch32 do)
  torch32   torch on the CPU, the forward of precision_ladder.py, query scaled first   (the precision ladder)
numpy32 and numpy32q differ in nothing but the place of that one scale factor. On two sets of 4 texts: those of robustness.py --texts 4 and those of precision_ladder.py. Each digest is checked
against hashlib. Writes float32_backends.json next to this script.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import precision_ladder as pl  # noqa: E402  (puts the runner on sys.path)
import looped  # noqa: E402

SETS = {"robustness texts": ["abc", "", "Grüße aus München", "x" * 120], "ladder texts": pl.TEXTS}


def forward_np32q(net, T, R):
    """numpy float32 with the query scaled before the product; everything else as the runner's numpy32."""
    c = lambda x: np.asarray(x, dtype=np.float32)
    E = [c(e) for e in net["emb"]]
    Ls = [{k: (c(v) if isinstance(v, np.ndarray) else v) for k, v in L.items()} for L in net["layers"]]
    h = E[0][T[:, 0]].copy()
    for f in range(1, T.shape[1]):
        h += E[f][T[:, f]]
    n = len(T)
    causal = np.triu(np.ones((n, n), dtype=bool), 1)
    for _ in range(R):
        for L in Ls:
            if L["heads"]:
                Q, K, V = h @ L["Wq"], h @ L["Wk"], h @ L["Wv"]
                outs, q0, v0 = [], 0, 0
                for hd in L["heads"]:
                    dk, dv = hd["dk"], hd["dv"]
                    s = (Q[:, q0:q0 + dk] / np.float32(np.sqrt(dk))) @ K[:, q0:q0 + dk].T
                    if hd["mask"] == "causal":
                        s[causal] = -np.inf
                    outs.append(looped.softmax(s) @ V[:, v0:v0 + dv])
                    q0, v0 = q0 + dk, v0 + dv
                h = h + np.hstack(outs) @ L["Wo"]
            h = h + np.maximum(h @ L["W1"] + L["b1"], 0) @ L["W2"] + L["b2"]
    assert h.dtype == np.float32
    return (h @ c(net["W_out"]) + c(net["b_out"])).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limbs", nargs="*", default=["k32", "k16", "k8"])
    a = ap.parse_args()
    res = {}
    print(f"numpy {np.__version__}, torch {torch.__version__} (CPU, {torch.get_num_threads()} threads)\n")
    print("| Network | Texts | numpy32 (runner) | numpy32q | torch32 (CPU) | wrong: numpy32 / numpy32q / torch32 (bytes) |"
          "\n|---|---|---:|---:|---:|---|")
    for name in a.limbs:
        path = os.path.join(pl.SHA, "limbs", name)
        net, tok = looped.load(path), looped.load_tokenizer(path)
        res[name] = {}
        for sname, texts in SETS.items():
            rows = []
            for x in texts:
                T = looped.tokens(net, tok, x)
                R = looped.loops(net["cfg"]["loops"], len(T))
                ref = hashlib.sha256(x.encode()).hexdigest()
                rows.append({"bytes": len(x.encode()),
                             "numpy32": bool(looped.emit(net, looped.forward_numpy(net, T, R, np.float32)) == ref),
                             "numpy32q": bool(looped.emit(net, forward_np32q(net, T, R)) == ref),
                             "torch32": bool(pl.forward(net, T, torch.float32) == ref)})
            res[name][sname] = rows
            cnt = lambda k: f"{sum(r[k] for r in rows)} / {len(rows)}"
            bad = lambda k: ", ".join(str(r["bytes"]) for r in rows if not r[k]) or "none"
            print(f"| {name} | {sname} | {cnt('numpy32')} | {cnt('numpy32q')} | {cnt('torch32')} | "
                  f"{bad('numpy32')} / {bad('numpy32q')} / {bad('torch32')} |", flush=True)
    res["versions"] = {"numpy": np.__version__, "torch": torch.__version__}
    json.dump(res, open(os.path.join(HERE, "float32_backends.json"), "w"), indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
