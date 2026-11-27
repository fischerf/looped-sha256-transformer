#!/usr/bin/env python3
"""Why do float16 and bfloat16 fail? A diagnostic for one network and one text (analysis only, no network is changed).

  python precision_probe.py --net ../limbs/k8 --text abc            magnitudes and margins, then the swap test
  python precision_probe.py --net ../limbs/k8 --skip-swap           magnitudes and margins only

1. Magnitudes (float64, over all loops): per attention head the largest |score| (before the max is subtracted) and the
   smallest gap between the best and the second-best key of a query row; per MLP the largest |pre-activation| and the
   largest residual value. float16 overflows above 65,504; its spacing near x is about x / 1024 (bfloat16: x / 128).
2. Swap test: the digest with exactly one sublayer (one layer's attention, or one layer's MLP) computed in the low
   dtype and everything else in float64, as in precision_ladder.py (no mixed precision inside that sublayer).
   A sublayer that breaks the digest on its own is a cause; one that does not is at most a contributor.
3. Complement test (--keep L0.attn L3.mlp ...): every sublayer in the low dtype except the named ones. If the digest is
   then correct, the named sublayers are the whole cause (for this text). The embedding and the readout stay float64
   in every test.
Writes precision_probe_<net>_<text>.json next to this script.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "external", "LoopedWSP", "weights", "more_networks", "runner"))
import looped  # noqa: E402

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def prep(net, dt):
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=dt)
    return [{k: (t(v) if isinstance(v, np.ndarray) else v) for k, v in L.items()} for L in net["layers"]]


def attn(L, h, causal, stats=None, li=None):
    Q, K, V = h @ L["Wq"], h @ L["Wk"], h @ L["Wv"]
    outs, q0, v0 = [], 0, 0
    for hi, hd in enumerate(L["heads"]):
        dk, dv = hd["dk"], hd["dv"]
        s = (Q[:, q0:q0 + dk] / math.sqrt(dk)) @ K[:, q0:q0 + dk].T
        if hd["mask"] == "causal":
            s = s.masked_fill(causal, -math.inf)
        if stats is not None:
            fin = torch.isfinite(s)
            top2 = torch.topk(s, 2, dim=-1).values if s.shape[1] > 1 else None
            st = stats.setdefault(f"L{li}.head{hi}", {"dk": dk, "dv": dv, "mask": hd["mask"], "max_abs_score": 0.0,
                                                      "min_top_gap": math.inf, "max_abs_query": 0.0})
            st["max_abs_score"] = max(st["max_abs_score"], float(s[fin].abs().max()))
            st["max_abs_query"] = max(st["max_abs_query"], float(Q[:, q0:q0 + dk].abs().max()))
            if top2 is not None:
                gap = top2[:, 0] - top2[:, 1]
                gap = gap[torch.isfinite(gap)]
                if len(gap):
                    st["min_top_gap"] = min(st["min_top_gap"], float(gap.min()))
        s = s - s.max(dim=-1, keepdim=True).values
        e = torch.exp(s)
        outs.append((e / e.sum(dim=-1, keepdim=True)) @ V[:, v0:v0 + dv])
        q0, v0 = q0 + dk, v0 + dv
    return torch.cat(outs, dim=1) @ L["Wo"]


def attn_mixed(L64, Llo, h, causal, lowh, dt):
    """One attention sublayer in which only the heads in lowh run in dtype dt (each head through its own slice of Wo)."""
    out, q0, v0 = 0, 0, 0
    for hi, hd in enumerate(L64["heads"]):
        dk, dv = hd["dk"], hd["dv"]
        L, x = (Llo, h.to(dt)) if hi in lowh else (L64, h)
        Q, K, V = x @ L["Wq"][:, q0:q0 + dk], x @ L["Wk"][:, q0:q0 + dk], x @ L["Wv"][:, v0:v0 + dv]
        s = (Q / math.sqrt(dk)) @ K.T
        if hd["mask"] == "causal":
            s = s.masked_fill(causal, -math.inf)
        s = s - s.max(dim=-1, keepdim=True).values
        e = torch.exp(s)
        out = out + ((e / e.sum(dim=-1, keepdim=True)) @ V @ L["Wo"][v0:v0 + dv]).to(torch.float64)
        q0, v0 = q0 + dk, v0 + dv
    return out


def mlp(L, h, stats=None, li=None):
    pre = h @ L["W1"] + L["b1"]
    if stats is not None:
        st = stats.setdefault(f"L{li}.mlp", {"d_ff": int(pre.shape[1]), "max_abs_preact": 0.0, "max_abs_residual": 0.0})
        st["max_abs_preact"] = max(st["max_abs_preact"], float(pre.abs().max()))
        st["max_abs_residual"] = max(st["max_abs_residual"], float(h.abs().max()))
    return torch.relu(pre) @ L["W2"] + L["b2"]


def digest(net, T, low=(), dt=None, stats=None):
    """low = set of (layer index, 'attn' or 'mlp'): those sublayers run in dtype dt, the rest in float64."""
    L64 = prep(net, torch.float64)
    Llo = prep(net, dt) if low else None
    E = [torch.as_tensor(np.asarray(e), dtype=torch.float64) for e in net["emb"]]
    Tt = torch.as_tensor(T)
    h = E[0][Tt[:, 0]]
    for f in range(1, T.shape[1]):
        h = h + E[f][Tt[:, f]]
    n = len(T)
    causal = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
    R = looped.loops(net["cfg"]["loops"], n)
    with torch.no_grad():
        for _ in range(R):
            for li, L in enumerate(L64):
                if L["heads"]:
                    lowh = {hi for hi in range(len(L["heads"])) if (li, f"head{hi}") in low}
                    if lowh and (li, "attn") not in low:
                        h = h + attn_mixed(L, Llo[li], h, causal, lowh, dt)
                    elif (li, "attn") in low:
                        h = h + attn(Llo[li], h.to(dt), causal).to(torch.float64)
                    else:
                        h = h + attn(L, h, causal, stats, li)
                if (li, "mlp") in low:
                    h = h + mlp(Llo[li], h.to(dt)).to(torch.float64)
                else:
                    h = h + mlp(L, h, stats, li)
        logits = (h @ torch.as_tensor(net["W_out"], dtype=torch.float64) +
                  torch.as_tensor(net["b_out"], dtype=torch.float64)).float()
    return looped.emit(net, logits.numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default=os.path.join(HERE, "..", "limbs", "k8"))
    ap.add_argument("--text", default="abc")
    ap.add_argument("--ladder-text", type=int, default=None, metavar="I",
                    help="use text I (0-3) of precision_ladder.py instead of --text")
    ap.add_argument("--skip-swap", action="store_true")
    ap.add_argument("--keep", nargs="*", default=None, metavar="L3.mlp",
                    help="complement test: every sublayer in the low dtype except these (kept in float64)")
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    tag = None
    if a.ladder_text is not None:
        from precision_ladder import TEXTS
        a.text, tag = TEXTS[a.ladder_text], f"ladder{a.ladder_text}"
    net, tok = looped.load(a.net), looped.load_tokenizer(a.net)
    T = looped.tokens(net, tok, a.text)
    ref = hashlib.sha256(a.text.encode()).hexdigest()
    name = os.path.basename(os.path.normpath(a.net))
    out = os.path.join(HERE, f"precision_probe_{name}_{tag or a.text or 'empty'}.json")
    res = json.load(open(out)) if os.path.exists(out) else {}     # keep earlier swap and complement results
    res.update({"net": name, "text": a.text, "tokens": int(len(T))})

    t0 = time.time()
    stats = {}
    ok = digest(net, T, stats=stats) == ref
    res["float64_correct"], res["magnitudes"] = ok, stats
    print(f"{name}, text {a.text!r}, {len(T)} tokens; float64 correct: {ok} ({time.time() - t0:.0f} s)")
    print("\n| Sublayer | max abs score / pre-activation | min top-1 minus top-2 score | max abs residual |")
    print("|---|---:|---:|---:|")
    for k, s in stats.items():
        if "head" in k:
            print(f"| {k} (dk {s['dk']}, dv {s['dv']}, {s['mask']}) | {s['max_abs_score']:.4g} | "
                  f"{s['min_top_gap']:.4g} | |")
        else:
            print(f"| {k} (d_ff {s['d_ff']}) | {s['max_abs_preact']:.4g} | | {s['max_abs_residual']:.4g} |")
    json.dump(res, open(out, "w"), indent=1)

    subs = [(li, kind) for li, L in enumerate(net["layers"]) for kind in (("attn", "mlp") if L["heads"] else ("mlp",))]
    if a.keep is not None:
        keep = {(int(x.split(".")[0][1:]), x.split(".")[1]) for x in a.keep}
        low = set(subs) - keep
        for li, kind in sorted(keep):                  # "L0.head12" keeps one head; the other heads go low
            if kind.startswith("head") and (li, "attn") in low:
                low.discard((li, "attn"))
                low |= {(li, f"head{hi}") for hi in range(len(net["layers"][li]["heads"])) if (li, f"head{hi}") not in keep}
        row = {dn: digest(net, T, low=low, dt=dt) == ref for dn, dt in DTYPES.items()}
        res.setdefault("complement", []).append({"kept_float64": sorted(a.keep), **row})
        print(f"\nAll sublayers in the low dtype except {sorted(a.keep)}: " +
              ", ".join(f"{d} {'correct' if row[d] else 'WRONG'}" for d in DTYPES), flush=True)
        a.skip_swap = True
    if not a.skip_swap:
        res["swap"] = {}
        print("\n| Sublayer in low precision | " + " | ".join(DTYPES) + " |\n|---|" + "---|" * len(DTYPES))
        for li, kind in subs:
            row = {}
            for dn, dt in DTYPES.items():
                row[dn] = digest(net, T, low={(li, kind)}, dt=dt) == ref
            res["swap"][f"L{li}.{kind}"] = row
            print(f"| L{li}.{kind} | " + " | ".join("correct" if row[d] else "WRONG" for d in DTYPES) + " |", flush=True)
            json.dump(res, open(out, "w"), indent=1)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(out, "w"), indent=1)
    print(f"\n{res['seconds']} s -> {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
