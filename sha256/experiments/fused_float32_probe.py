#!/usr/bin/env python3
"""Which heads make the fused float32 path (the runner's torch32 backend) fail on long messages? Analysis only.

  python fused_float32_probe.py --net ../limbs/k8 --cases 1800:0 1975:0 --keep "" L0.h12,L0.h13 L0.h12 L0.h13

A copy of looped.forward_torch's torch32 path (float32, fused scaled_dot_product_attention pinned to the
memory-efficient kernel, TF32 off), in which the named heads (L<layer>.h<head>) are computed in float64 with the exact
chunked softmax of the torch64 path; their output is rounded back to float32. Everything else is unchanged.
The messages are those of random_messages.py (same seed, length L, repetition r).

Control: with no head kept (--keep ""), the logits must be bitwise equal to looped.forward_torch(..., "torch32");
this is checked for the first case (--control) and printed.
Also prints, in float64 over all loops, the largest |score| and the smallest gap between the best and second-best key
of the named heads (--magnitudes; slow on long messages).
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
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "external", "LoopedWSP", "weights", "more_networks", "runner"))
import looped  # noqa: E402
from random_messages import byte_tokens, message  # noqa: E402


def exact_attention(q, k, v, causal, dk, dt):
    o = torch.empty((q.shape[0], v.shape[1]), dtype=dt, device=q.device)
    step = looped._rows(k.shape[0])
    for a in range(0, q.shape[0], step):
        b = min(a + step, q.shape[0])
        s = (q[a:b] / math.sqrt(dk)) @ k.T
        if causal:
            s = s.masked_fill(torch.arange(a, b, device=q.device)[:, None]
                              < torch.arange(k.shape[0], device=q.device)[None, :], -math.inf)
        s = s - s.max(dim=-1, keepdim=True).values
        e = torch.exp(s)
        o[a:b] = (e / e.sum(dim=-1, keepdim=True)) @ v
    return o


def forward32(net, T, R, keep=frozenset(), stats=None):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = "cuda"
    dt = torch.float32
    t = lambda a: torch.as_tensor(a, dtype=dt, device=dev)
    Tt = torch.as_tensor(T, device=dev)
    h = t(net["emb"][0])[Tt[:, 0]]
    for f in range(1, T.shape[1]):
        h = h + t(net["emb"][f])[Tt[:, f]]
    Ls = [{k: (t(v) if isinstance(v, np.ndarray) else v) for k, v in L.items()} for L in net["layers"]]
    pad8 = lambda x: F.pad(x, (0, (-x.shape[-1]) % 8))
    with torch.no_grad():
        for _ in range(R):
            for li, L in enumerate(Ls):
                if L["heads"]:
                    Q, K, V = h @ L["Wq"], h @ L["Wk"], h @ L["Wv"]
                    outs, q0, v0 = [], 0, 0
                    for hi, hd in enumerate(L["heads"]):
                        dk, dv, causal = hd["dk"], hd["dv"], hd["mask"] == "causal"
                        q, k, v = Q[:, q0:q0 + dk], K[:, q0:q0 + dk], V[:, v0:v0 + dv]
                        if (li, hi) in keep:
                            # float64 from the float64 residual: recompute q, k, v from h in float64
                            W = net["layers"][li]
                            h64 = h.double()
                            g = lambda key, a, b: torch.as_tensor(W[key][:, a:b], dtype=torch.float64, device=dev)
                            q64, k64 = h64 @ g("Wq", q0, q0 + dk), h64 @ g("Wk", q0, q0 + dk)
                            v64 = h64 @ g("Wv", v0, v0 + dv)
                            if stats is not None:
                                s = (q64 / math.sqrt(dk)) @ k64.T
                                top = torch.topk(s, 2, dim=-1).values
                                st = stats.setdefault(f"L{li}.h{hi}", {"max_abs_score": 0.0, "min_gap": math.inf})
                                st["max_abs_score"] = max(st["max_abs_score"], s.abs().max().item())
                                st["min_gap"] = min(st["min_gap"], (top[:, 0] - top[:, 1]).min().item())
                            o = exact_attention(q64, k64, v64, causal, dk, torch.float64).to(dt)
                        else:
                            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                                o = F.scaled_dot_product_attention(pad8(q)[None, None], pad8(k)[None, None],
                                                                   pad8(v)[None, None], is_causal=causal,
                                                                   scale=1.0 / math.sqrt(dk))[0, 0, :, :dv]
                        outs.append(o)
                        q0, v0 = q0 + dk, v0 + dv
                    h = h + torch.cat(outs, dim=1) @ L["Wo"]
                h = h + torch.relu(h @ L["W1"] + L["b1"]) @ L["W2"] + L["b2"]
        return (h @ t(net["W_out"]) + t(net["b_out"])).double().cpu().numpy()


def parse_keep(s):
    out = set()
    for part in filter(None, s.split(",")):
        l, hh = part.split(".")
        out.add((int(l[1:]), int(hh[1:])))
    return frozenset(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default=os.path.join(HERE, "..", "limbs", "k8"))
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--cases", nargs="+", default=["1975:0"], help="L:r")
    ap.add_argument("--keep", nargs="+", default=["", "L0.h12,L0.h13"])
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--magnitudes", action="store_true", help="also record score magnitudes of the kept heads")
    ap.add_argument("--out")
    a = ap.parse_args()
    net = looped.load(a.net)
    ws = len(looped.load_tokenizer(a.net)(""))
    res = {"net": a.net, "seed": a.seed, "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "runs": []}
    for case in a.cases:
        L, r = map(int, case.split(":"))
        msg = message(a.seed, L, r)
        T = np.asarray(byte_tokens(msg, ws), dtype=np.int64)
        R = looped.loops(net["cfg"]["loops"], T.shape[0])
        want = hashlib.sha256(msg).hexdigest()
        if a.control and case == a.cases[0]:
            t0 = time.perf_counter()
            ref = looped.forward_torch(net, T, R, "torch32")
            mine = forward32(net, T, R)
            row = {"L": L, "r": r, "control_bitwise_equal": bool(np.array_equal(ref, mine)),
                   "runner_correct": looped.emit(net, ref) == want, "s": round(time.perf_counter() - t0, 1)}
            res["runs"].append(row)
            print(json.dumps(row), flush=True)
        for ks in a.keep:
            keep = parse_keep(ks)
            stats = {} if (a.magnitudes and keep) else None
            t0 = time.perf_counter()
            out = looped.emit(net, forward32(net, T, R, keep, stats))
            row = {"L": L, "r": r, "R": R, "float64_heads": ks or "(none)", "correct": out == want,
                   "s": round(time.perf_counter() - t0, 1)}
            if stats:
                row["magnitudes_float64"] = stats
            res["runs"].append(row)
            print(json.dumps(row), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
