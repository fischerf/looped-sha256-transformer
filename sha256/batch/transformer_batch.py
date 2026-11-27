#!/usr/bin/env python3
"""Batch SHA-256 with the looped transformer on the GPU: the generic forward of runner/looped.py (torch64 path: float64,
exact softmax with the maximum subtracted), with a batch dimension. Nothing here knows about SHA-256.

  python transformer_batch.py <messages.bin> <B> <L> <sub-batch> <result.json> [--loops R]

The B messages run in sub-batches (attention scores are sub-batch x n x n per head). One run is timed in parts:
  tokenize   text -> token ids on the CPU
  h2d        token ids to the GPU
  compute    per sub-batch: embedding, R loops, readout, argmax (synchronised)
  d2h        per sub-batch: the written symbols back to the CPU
--loops overrides R for a quick timing estimate (then the digests are not checked).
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
NET_DIR = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(HERE, "..", "..", "external", "LoopedWSP", "weights", "more_networks", "runner"))
import looped  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("messages")
    ap.add_argument("B", type=int)
    ap.add_argument("L", type=int)
    ap.add_argument("sub", type=int)
    ap.add_argument("result")
    ap.add_argument("--loops", type=int)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda"
    dt = torch.float64
    net, tok = looped.load(NET_DIR), looped.load_tokenizer(NET_DIR)
    cfg = net["cfg"]
    raw = open(a.messages, "rb").read()
    texts = [raw[i * a.L:(i + 1) * a.L].decode("ascii") for i in range(a.B)]

    t = lambda x: torch.as_tensor(x, dtype=dt, device=dev)
    E = [t(e) for e in net["emb"]]
    Ls = [{k: (t(v) if isinstance(v, np.ndarray) else v) for k, v in L.items()} for L in net["layers"]]
    W_out, b_out = t(net["W_out"]), t(net["b_out"])

    def forward(T, R):
        h = E[0][T[:, :, 0]]
        for f in range(1, T.shape[2]):
            h = h + E[f][T[:, :, f]]
        n = T.shape[1]
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=dev), diagonal=1)
        for _ in range(R):
            for L in Ls:
                if L["heads"]:
                    Q, K, V = h @ L["Wq"], h @ L["Wk"], h @ L["Wv"]
                    outs, q0, v0 = [], 0, 0
                    for hd in L["heads"]:
                        dk, dv = hd["dk"], hd["dv"]
                        s = (Q[:, :, q0:q0 + dk] / math.sqrt(dk)) @ K[:, :, q0:q0 + dk].transpose(1, 2)
                        if hd["mask"] == "causal":
                            s.masked_fill_(causal, -math.inf)
                        s.sub_(s.amax(dim=-1, keepdim=True))
                        s.exp_()
                        s.div_(s.sum(dim=-1, keepdim=True))
                        outs.append(s @ V[:, :, v0:v0 + dv])
                        q0, v0 = q0 + dk, v0 + dv
                    h = h + torch.cat(outs, dim=2) @ L["Wo"]
                h = h + torch.relu(h @ L["W1"] + L["b1"]) @ L["W2"] + L["b2"]
        return (h @ W_out + b_out).argmax(dim=-1).to(torch.uint8)      # the symbol each position writes

    sync = torch.cuda.synchronize
    forward(torch.zeros((2, 80, 3), dtype=torch.int64, device=dev), 1)  # warm-up: kernels, allocator
    sync()

    t0 = time.perf_counter()
    T = np.stack([np.asarray(tok(x), dtype=np.int64) for x in texts])
    t_tok = time.perf_counter() - t0
    n = T.shape[1]
    R = a.loops or looped.loops(cfg["loops"], n)

    sync()
    t0 = time.perf_counter()
    Td = torch.as_tensor(T, device=dev)
    sync()
    t_h2d = time.perf_counter() - t0

    ids, comp, d2h = [], [], []
    for s0 in range(0, a.B, a.sub):
        t0 = time.perf_counter()
        out = forward(Td[s0:s0 + a.sub], R)
        sync()
        t1 = time.perf_counter()
        ids.append(out.cpu().numpy())
        t2 = time.perf_counter()
        comp.append(t1 - t0)
        d2h.append(t2 - t1)
        print(f"  sub-batch {s0 // a.sub + 1}/{-(-a.B // a.sub)}: compute {t1 - t0:.2f}s", file=sys.stderr, flush=True)
    ids = np.concatenate(ids)
    alphabet = cfg["alphabet"]
    digests = ["".join(alphabet[i] for i in row) for row in ids]
    ok = sum(d == hashlib.sha256(x.encode()).hexdigest() for d, x in zip(digests, texts)) if not a.loops else None

    # completion latency of each hash: when its sub-batch is done, from the start of the batch
    lat_k, lat_x, ck, cx = [], [], 0.0, t_h2d
    for k, (c, d) in enumerate(zip(comp, d2h)):
        ck, cx = ck + c, cx + c + d
        m = min(a.sub, a.B - k * a.sub)
        lat_k += [ck] * m
        lat_x += [cx] * m
    res = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "B": a.B, "L": a.L, "n_tokens": n,
           "R": R, "sub_batch": a.sub, "tokenize_s": t_tok, "h2d_s": t_h2d, "compute_s": comp, "d2h_s": d2h,
           "kernel": {"batch_s": sum(comp), "hashes_per_s": a.B / sum(comp),
                      "latency_s_p50": float(np.percentile(lat_k, 50)), "latency_s_p95": float(np.percentile(lat_k, 95))},
           "transfer": {"batch_s": t_h2d + sum(comp) + sum(d2h), "hashes_per_s": a.B / (t_h2d + sum(comp) + sum(d2h)),
                        "latency_s_p50": float(np.percentile(lat_x, 50)),
                        "latency_s_p95": float(np.percentile(lat_x, 95))},
           "correct": ok}
    json.dump(res, open(a.result, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("R", "sub_batch", "kernel", "transfer", "correct")}))


if __name__ == "__main__":
    main()
