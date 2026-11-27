#!/usr/bin/env python3
"""Ground truth for every benchmark level, derived from the readable network (L0) and the answer keys.

  python benchmark/ground_truth.py            writes answer_keys/ground_truth_L{0,1,2,3}.json

For each level:
  heads       layer, head index -> role (e.g. "rotation by 6 lanes of e", "message fetch", "carry sum")
  units       layer, released unit index -> role of the source unit ("decoy" in L3)
  directions  residual dimension name -> its direction in the released basis (row of Q), for the named state that a
              method should find (round counter, registers, H, schedule window)
Roles come from what each head and unit reads and writes in L0, using the names in dims.json.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BENCH = os.path.join(ROOT, "benchmark")
sys.path.insert(0, os.path.join(ROOT, "external", "LoopedWSP", "weights", "more_networks", "runner"))
import looped  # noqa: E402

ROT = {"xe6": "Sigma1: e rotated by 6", "xe11": "Sigma1: e rotated by 11", "xe25": "Sigma1: e rotated by 25",
       "xa2": "Sigma0: a rotated by 2", "xa13": "Sigma0: a rotated by 13", "xa22": "Sigma0: a rotated by 22",
       "xw147": "sigma0: W[t-14] rotated by 7", "xw1418": "sigma0: W[t-14] rotated by 18",
       "xm143": "sigma0: W[t-14] shifted by 3", "xw117": "sigma1: W[t-1] rotated by 17",
       "xw119": "sigma1: W[t-1] rotated by 19", "xm110": "sigma1: W[t-1] shifted by 10"}
UNIT_ROLES = [  # (prefix of a written dimension, role); the first match wins
    ("S1", "Sigma1 parity"), ("S0", "Sigma0 parity"), ("s0", "sigma0 parity"), ("s1", "sigma1 parity"),
    ("ch", "Ch"), ("mj", "Maj"), ("wt", "W[t] select"), ("kt", "K[t] select"), ("gh", "H gated into the sums"),
    ("gl", "last-round gate"), ("done", "end-of-message flag"), ("ptr", "byte pointer"), ("ph", "round counter"),
    ("lenb", "length bytes"), ("co", "carry-out step"), ("m14", "shift mask"), ("m1", "shift mask"),
    ("w", "schedule window shift"), ("H", "H update"), ("nib", "output nibble select")]


def head_role(dims_by_index, Wv, Wo, sv0, dv):
    targets = {dims_by_index[int(t)] for t in np.flatnonzero(np.abs(Wo[sv0:sv0 + dv]).sum(0))}
    t = sorted(targets)[0]
    if t in ROT:
        return "rotation: " + ROT[t]
    return {"fb": "message byte fetch", "ef": "end-of-message lookup", "Lb": "message length lookup",
            "av": "carry sum (geometric weights inside a limb)", "ci": "carry copy to the next limb",
            "gt": "output: gather a hex digit's bits"}.get(t[:2], "other: " + ", ".join(sorted(targets)))


def unit_role(dims_by_index, w1col, w2row):
    reads = {dims_by_index[int(i)] for i in np.flatnonzero(w1col)}
    writes = {dims_by_index[int(i)] for i in np.flatnonzero(w2row)}
    if writes and all(w in reads for w in writes) and len(writes) == 1 and w2row[np.flatnonzero(w2row)[0]] < 0 \
            and len(reads) == 1:
        w = next(iter(writes))
        return f"replace or clear {w}"
    if any(r.startswith("av") for r in reads):
        sums = sorted(r[2:] for r in reads if r.startswith("av"))
        if any(w.startswith("co") for w in writes):
            return f"carry-out step of sum {sums[0]}"
        return f"sum-bit step of sum {sums[0]}"
    if reads == {"wt"} and "w1" in writes:                         # moves W[t] into the window (it also clears wt)
        return "schedule window shift"
    for prefix, role in UNIT_ROLES:
        if any(w.startswith(prefix) for w in writes):
            return role
    if any(w[0] == "r" and len(w) == 2 for w in writes) or "pre" in writes:
        return "register update"
    return "other: writes " + ", ".join(sorted(writes))


def main():
    L0 = os.path.join(BENCH, "releases", "L0")
    meta = json.load(open(os.path.join(L0, "dims.json")))
    dims = meta["dims"]
    by_index = {v: k for k, v in dims.items()}
    net = looped.load(L0)
    cfg = net["cfg"]
    heads, units = {}, {}
    for l, L in enumerate(net["layers"]):
        v0 = 0
        for h, hd in enumerate(cfg["layers"][l]["heads"]):
            heads[f"{l}.{h}"] = head_role(by_index, L["Wv"], L["Wo"], v0, hd["dv"])
            v0 += hd["dv"]
        for u in range(L["W1"].shape[1]):
            units[f"{l}.{u}"] = unit_role(by_index, L["W1"][:, u], L["W2"][u])
    named = [n for n in dims if n in {f"r{x}" for x in "abcdefgh"} or (n[0] in "Hw" and n[1:].isdigit())
             or (n.startswith("ph") and n[2:].isdigit()) or n in ("ptr", "done", "pre")]
    keys = os.path.join(BENCH, "answer_keys")
    decoys = json.load(open(os.path.join(keys, "L3_decoys.json")))
    for level in ("L0", "L1", "L2", "L3"):
        if level == "L0":
            Q, perms = np.eye(cfg["d_model"]), {l: np.arange(len(net["layers"][l]["b1"])) for l in range(len(net["layers"]))}
        else:
            k = np.load(os.path.join(keys, f"{level}.npz"))
            Q = k["Q"]
            perms = {l: k[f"L{l}.unit_perm"] for l in range(len(net["layers"]))}
        u_out = {}
        for l, perm in perms.items():
            for j, src in enumerate(perm):
                src = int(src)
                if level == "L3" and src in decoys["decoy_units_before_permutation"][l]:
                    u_out[f"{l}.{j}"] = "decoy"
                else:
                    u_out[f"{l}.{j}"] = units[f"{l}.{src}"]
        gt = {"level": level, "heads": heads, "units": u_out,
              "directions": {n: Q[dims[n]].round(12).tolist() for n in named}}
        if level == "L3":
            gt["decoy_dimensions_before_rotation"] = decoys["decoy_dims"]
        json.dump(gt, open(os.path.join(keys, f"ground_truth_{level}.json"), "w"))
        roles = {}
        for r in u_out.values():
            key = r.split(" of sum")[0].split(":")[0]
            roles[key] = roles.get(key, 0) + 1
        print(f"{level}: {len(heads)} heads, {len(u_out)} units; unit roles: "
              + ", ".join(f"{k} {v}" for k, v in sorted(roles.items(), key=lambda x: -x[1])[:8]), flush=True)


if __name__ == "__main__":
    main()
