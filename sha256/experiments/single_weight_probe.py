#!/usr/bin/env python3
"""Does the original network break when ONE weight changes by ONE rounding step? (analysis only; no file is changed)

  python single_weight_probe.py                    the original network (..): 150 block, 100 step-unit, 50 embedding weights
  python single_weight_probe.py --net ../limbs/k8  a limb network, block and embedding weights only

Experiment D of robustness.py perturbs every nonzero weight at once. Here exactly one nonzero weight w is replaced by
its float64 neighbour (np.nextafter, up or down at random, i.e. a relative change of 1.1e-16 or 2.2e-16), everything
else stays as built, and the digest is compared with hashlib on each test text (the runner's float64 numpy backend).

Three samples, drawn with a fixed seed:
  block       weights drawn uniformly from the nonzero entries of the shared block and the readout (every layer
              matrix and bias, out.W, out.b)
  step units  (original network only) first-layer weights of the bit-extraction MLP of layer 1, those of size RAMP:
              the units whose large pre-activations must cancel
  embeddings  nonzero embedding entries, only from rows that at least one test text uses (most rows of the position
              table belong to positions these short texts never reach; changing them cannot matter)
Writes single_weight_probe_<net>.json next to this script.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "external", "LoopedWSP", "weights", "more_networks", "runner"))
import looped  # noqa: E402

TEXTS = ["abc", "Grüße aus München"]
RAMP = 2.0 * (2 ** 32 - 1)                                         # as in ../build.py


def arrays_of(net):
    """name -> array (the arrays the runner computes with; edited in place and restored)."""
    out = {f"emb.{i}": e for i, e in enumerate(net["emb"])}
    for l, L in enumerate(net["layers"]):
        for k, v in L.items():
            if isinstance(v, np.ndarray):
                out[f"L{l}.{k}"] = v
    out["out.W"], out["out.b"] = net["W_out"], net["b_out"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default=os.path.join(HERE, ".."))
    ap.add_argument("--block", type=int, default=150)
    ap.add_argument("--emb", type=int, default=50)
    ap.add_argument("--steps", type=int, default=100)
    a = ap.parse_args()
    net, tok = looped.load(a.net), looped.load_tokenizer(a.net)
    name = os.path.basename(os.path.normpath(a.net))
    name = "original" if name in ("sha256", "..") else name
    arrs = arrays_of(net)
    jobs = [(x, looped.tokens(net, tok, x), hashlib.sha256(x.encode()).hexdigest()) for x in TEXTS]

    def correct():
        return [bool(looped.emit(net, looped.forward_numpy(net, T, looped.loops(net["cfg"]["loops"], len(T)))) == ref)
                for _, T, ref in jobs]

    assert all(correct()), "the unperturbed network must be correct"
    rng = np.random.default_rng(2026)
    nz = [(k, int(i)) for k, v in arrs.items() for i in np.flatnonzero(v.reshape(-1))]
    blk = [x for x in nz if not x[0].startswith("emb.")]
    samples = {"block": [blk[i] for i in rng.choice(len(blk), a.block, replace=False)]}
    used = [{int(T[r, f]) for _, T, _ in jobs for r in range(len(T))} for f in range(len(net["emb"]))]
    emb = [(k, i) for k, i in nz if k.startswith("emb.") and i // arrs[k].shape[1] in used[int(k[4:])]]
    if name == "original" and a.steps:
        st = [(k, i) for k, i in nz if k == "L1.W1" and abs(arrs[k].reshape(-1)[i]) == RAMP]
        samples["step units"] = [st[i] for i in rng.choice(len(st), a.steps, replace=False)]
    samples["embeddings"] = [emb[i] for i in rng.choice(len(emb), min(a.emb, len(emb)), replace=False)]
    out = os.path.join(HERE, f"single_weight_probe_{name}.json")
    res = {"net": name, "texts": TEXTS, "nonzero_weights": len(nz), "samples": {}}
    t0 = time.time()
    print(f"{name}: {len(nz):,} nonzero weights; one weight moved to its float64 neighbour; texts {TEXTS}\n")
    for label, sample in samples.items():
        rows, by = [], {}
        for k, i in sample:
            flat = arrs[k].reshape(-1)
            old = flat[i]
            flat[i] = np.nextafter(old, np.inf if rng.random() < 0.5 else -np.inf)
            ok = correct()
            new, flat[i] = float(flat[i]), old
            rows.append({"array": k, "index": i, "value": float(old), "relative_change": (new - float(old)) / float(old),
                         "correct": ok})
            b = by.setdefault(k, [0, 0])
            b[0] += 1
            b[1] += not all(ok)
        broke = sum(not all(r["correct"]) for r in rows)
        res["samples"][label] = {"weights": len(rows), "digest_wrong": broke,
                                 "by_array": {k: {"weights": v[0], "digest_wrong": v[1]} for k, v in sorted(by.items())},
                                 "rows": rows}
        print(f"{label}: {broke} of {len(rows)} single-weight changes give a wrong digest (on at least one text)")
        for k, v in sorted(by.items()):
            print(f"  {k:8s} {v[1]:3d} of {v[0]:3d}")
        sys.stdout.flush()
        json.dump(res, open(out, "w"), indent=1)
    assert all(correct()), "the network must be restored"
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(out, "w"), indent=1)
    print(f"\n{res['seconds']} s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
