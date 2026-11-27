#!/usr/bin/env python3
"""Check the SHA-256 transformer against hashlib, through the unchanged generic runner of Looped Weight-Space
Programming (submodule external/LoopedWSP, weights/more_networks/runner).

  python check.py                     a test suite: block boundaries, UTF-8, random texts; prints one line per text
  python check.py --text "abc"        one text
  python check.py --trace "abc"       compare the lanes' a..h with a reference SHA-256 after every loop
  python check.py --fixed-point       readout at R, 2 R and 4 R must be identical (and correct)
  python check.py --padding           the padded byte stream the network builds, for lengths up to the maximum
"""
import argparse
import hashlib
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "external", "LoopedWSP", "weights", "more_networks", "runner"))
import looped  # noqa: E402

NET = looped.load(HERE)
TOK = looped.load_tokenizer(HERE)


def run(text, R=None):
    T = looped.tokens(NET, TOK, text)
    R = R if R is not None else looped.loops(NET["cfg"]["loops"], len(T))
    return looped.emit(NET, looped.forward_numpy(NET, T, R)), R


# ------------------------------------------------------------------ reference with every round's state
def ref_states(data):
    import build as B
    rotr = lambda x, r: ((x >> r) | (x << (32 - r))) & 0xFFFFFFFF
    L = len(data)
    m = data + b"\x80" + b"\0" * ((55 - L) % 64) + (8 * L).to_bytes(8, "big")
    H, states = list(B.IV), []
    for blk in range(len(m) // 64):
        W = [int.from_bytes(m[64 * blk + 4 * t: 64 * blk + 4 * t + 4], "big") for t in range(16)]
        for t in range(16, 64):
            s0 = rotr(W[t - 15], 7) ^ rotr(W[t - 15], 18) ^ (W[t - 15] >> 3)
            s1 = rotr(W[t - 2], 17) ^ rotr(W[t - 2], 19) ^ (W[t - 2] >> 10)
            W.append((W[t - 16] + s0 + W[t - 7] + s1) & 0xFFFFFFFF)
        a, b, c, d, e, f, g, h = H
        for t in range(64):
            S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
            ch = (e & f) ^ (~e & g)
            T1 = (h + S1 + ch + B.K[t] + W[t]) & 0xFFFFFFFF
            T2 = ((rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) & 0xFFFFFFFF
            a, b, c, d, e, f, g, h = (T1 + T2) & 0xFFFFFFFF, a, b, c, (d + T1) & 0xFFFFFFFF, e, f, g
            if t == 63:
                H = [(x + y) & 0xFFFFFFFF for x, y in zip(H, [a, b, c, d, e, f, g, h])]
                a, b, c, d, e, f, g, h = H
            states.append(([a, b, c, d, e, f, g, h], list(H)))
    return states


def states(T, R):
    """The generic forward of runner/looped.py (numpy, float64), yielding the residual stream after every loop."""
    E = NET["emb"]
    h = E[0][T[:, 0]].copy()
    for f in range(1, T.shape[1]):
        h += E[f][T[:, f]]
    for _ in range(R):
        for L in NET["layers"]:
            if L["heads"]:
                Q, K_, V = h @ L["Wq"], h @ L["Wk"], h @ L["Wv"]
                outs, q0, v0 = [], 0, 0
                for hd in L["heads"]:
                    dk, dv = hd["dk"], hd["dv"]
                    outs.append(looped._attend_np(Q[:, q0:q0 + dk], K_[:, q0:q0 + dk], V[:, v0:v0 + dv],
                                                  hd["mask"] == "causal", dk))
                    q0, v0 = q0 + dk, v0 + dv
                h = h + np.hstack(outs) @ L["Wo"]
            h = h + np.maximum(h @ L["W1"] + L["b1"], 0) @ L["W2"] + L["b2"]
        yield h


def trace(text):
    import build as B
    data = text.encode("utf-8")
    T = looped.tokens(NET, TOK, text)
    R = looped.loops(NET["cfg"]["loops"], len(T))
    lanes = slice(len(data) + B.LANE0, len(data) + B.LANE0 + 32)
    reg_cols = [B.D(f"r{x}") for x in B.REG]
    ref = ref_states(data)
    for loop, h in enumerate(states(T, R)):
        word = lambda col: sum(int(round(v)) << i for i, v in enumerate(h[lanes, col]))
        regs = [word(B.D(f"r{x}")) for x in B.REG]
        Hs = [word(B.D(f"H{k}")) for k in range(8)]
        dev = np.abs(h[lanes][:, reg_cols] - np.round(h[lanes][:, reg_cols])).max()
        if loop < len(ref):
            ok = (regs, Hs) == tuple(ref[loop])
            if not ok or loop % 16 == 15:
                print(f"loop {loop:4d}: {'ok ' if ok else 'BAD'} max |bit - round(bit)| = {dev:.1e}  "
                      f"a={regs[0]:08x} ref a={ref[loop][0][0]:08x}")
            if not ok:
                print("  regs", [f"{x:08x}" for x in regs])
                print("  ref ", [f"{x:08x}" for x in ref[loop][0]])
                print("  H   ", [f"{x:08x}" for x in Hs])
                print("  refH", [f"{x:08x}" for x in ref[loop][1]])
                return
        elif Hs != ref[-1][1]:
            print(f"loop {loop}: H changed after the last block")
            return
    print("trace ok:", "".join(f"{x:08x}" for x in Hs), "max |h| =", f"{np.abs(h).max():.3g}")


def padding(lengths):
    """After one loop, the byte every token offers to the message fetch (its byte, or the padding byte the
    workspace token wrote) must be the padded message, at every position of every block. Cheap for any length."""
    import build as B
    vb = [B.D(f"vb{m}") for m in range(8)]
    lb = [B.D(f"lenb{m}") for m in range(8)]
    bad = 0
    for L in lengths:
        data = bytes(random.Random(L).choice(b"abcxyz") for _ in range(L))
        m = data + b"\x80" + b"\0" * ((55 - L) % 64) + (8 * L).to_bytes(8, "big")
        h = next(states(looped.tokens(NET, TOK, data.decode()), 1))
        bits = np.round(h[:len(m), vb] + h[:len(m), lb]).astype(int)
        got = bytes(int(sum(int(b) << k for k, b in enumerate(row))) for row in bits)
        if got != m:
            bad += 1
            i = next(k for k in range(len(m)) if got[k] != m[k])
            print(f"L = {L}: first wrong byte at {i}: {got[i]:#04x}, want {m[i]:#04x}")
    print(f"padding: {len(lengths) - bad} of {len(lengths)} lengths correct")
    return bad == 0


def suite():
    rng = random.Random(0)
    texts = ["", "abc", "The quick brown fox jumps over the lazy dog", "Grüße aus München — 日本語 🙂"]
    texts += ["x" * n for n in (54, 55, 56, 57, 63, 64, 65, 119, 120, 128)]
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:!?\n\täöüß€"
    texts += ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 200))) for _ in range(12)]
    bad = 0
    for t in texts:
        t0 = time.time()
        out, R = run(t)
        want = hashlib.sha256(t.encode("utf-8")).hexdigest()
        ok = out == want
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {len(t.encode()):4d} bytes  R={R:4d}  {time.time() - t0:5.1f}s  {out}"
              + ("" if ok else f"\n    want {want}"))
    print(f"{len(texts) - bad} of {len(texts)} correct")
    return bad == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text")
    ap.add_argument("--trace")
    ap.add_argument("--fixed-point", action="store_true")
    ap.add_argument("--padding", action="store_true")
    a = ap.parse_args()
    if a.trace is not None:
        trace(a.trace)
    elif a.text is not None:
        out, R = run(a.text)
        print(out, "R =", R, "ok" if out == hashlib.sha256(a.text.encode()).hexdigest() else "WRONG")
    elif a.padding:
        maxlen = looped.load_tokenizer(HERE).__globals__["NPOS"] - 73
        sys.exit(0 if padding(list(range(0, 200)) + list(range(200, maxlen + 1, 37)) + [1023, 1024, maxlen]) else 1)
    elif a.fixed_point:
        for t in ["", "abc", "y" * 100]:
            T = looped.tokens(NET, TOK, t)
            R = looped.loops(NET["cfg"]["loops"], len(T))
            outs = [run(t, k * R)[0] for k in (1, 2, 4)]
            print(len(set(outs)) == 1 and outs[0] == hashlib.sha256(t.encode()).hexdigest(), R, outs[0])
    else:
        sys.exit(0 if suite() else 1)
