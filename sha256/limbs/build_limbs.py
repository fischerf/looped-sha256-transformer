#!/usr/bin/env python3
"""SHA-256 looped transformer with the 32-bit additions split into limbs of K bits: every weight set by a formula.

  python build_limbs.py --bits 16        writes k16/: network.json, weights.npz, tokenizer.py, dims.json
  python build_limbs.py --bits 8 --two-sided   writes k8_ts/: every clear or move unit mirrored by relu(-x)
  python build_limbs.py --bits 8 --bin-pos     writes k8_bp/: binary position lookup, no pos^2 (both: k8_ts_bp/)
  python build_limbs.py --bits 8 --stream      writes k8_st/: the streaming variant (stream_tokenizer.py, stream_hash.py)

Streaming variant: one call hashes one chunk of a message of any length. The text is the chaining value H (64 hex
digits), the number of bits already hashed (16 hex digits, a multiple of 512) and the chunk; the output is the new
chaining value, which is the first 64 characters of the next call's text. Changes against the default build:
  * the tokenizer puts the input hex digits of H on the 64 output slots and those of the count on workspace tokens
    1..16, as two extra fields; their embeddings turn an ASCII hex digit into its 4 bits
  * one initial loop (phase phI) before round 0: 8 heads let lane i gather bit i of each input word, and layer M2
    writes it into a..h and H (instead of the IV in the embedding); R = 64 (blocks + 1) leaves room for that loop
  * 2 heads bring the count's bytes to the length-field tokens, where they are added to the bits of 8 L (they never
    overlap: the count is a multiple of 512 and a last chunk after the first is shorter than 64 bytes)
  * a block that starts exactly at the 0x80 token, other than the first block, is skipped: a chunk of a positive
    multiple of 64 bytes is an update without padding
Positions stay below the chunk length plus 73 however long the message is, so the attention scores stay bounded.

The original network (../build.py) adds 32-bit words in one step: lane j is weighted 2^j, so the sums reach 2^35 and
the bit extraction uses step units with pre-activations up to ~1e11 that cancel only when summed next to each other.
Here every 32-bit addition is done in M = 32 / K limbs of K bits with an explicit carry between limbs:

  * one carry token sits in front of the K lanes of each limb (causal order: carry_m, lanes of limb m, carry_m+1, ...)
  * the sum head weighs, inside a limb, the carry token 1 and lane r = i - mK by 2^r. Lane i therefore receives
    av = (S_r + c_in) / 2^(r+1), where S_r = sum_{j <= r} count_j 2^j: the denominator is a power of two and
    bit i of the sum is floor(2 av) mod 2, with the same thresholds k / 2 in every lane (no per-lane constants)
  * the top lane of limb m computes its carry-out floor(av) (0..7); a carry head copies it to carry token m+1. The
    carry ripples through M passes of (sum head, MLP) with M - 1 carry heads between them
  * every unit that writes a lane quantity is gated by "is a lane" (or "is the top lane"), so all other tokens keep
    exact zeros there, and gated units have negative pre-activations (exact zeros after ReLU)

The step slope is RAMP = 2^(K+1) instead of ~2^33. On an active token a step unit's pre-activation stays below
~8 RAMP, but its terms (the gate 16 RAMP plus the sum, up to ~7 RAMP) reach ~23 RAMP before they cancel; on gated-off
tokens the pre-activation is negative, down to -23 RAMP in the carry stages and -27 RAMP in the last stage (measured
at K = 8: 11,775.5 and 13,823.5 in absolute value, experiments/precision_probe_k8_abc.json).
Everything else (rotations by attention, message fetch, padding, round counter, H update, output) is as in ../build.py.
"""
import argparse
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NPOS, WS = 2048, 73
PB = (NPOS - 1).bit_length()
OUT0, END0 = 9, 9
BETA_ROT, BETA_POS, BETA_LEN = 4000.0, 60.0, 100.0
BETA_SUM, BETA_CAR = 100.0, 100.0
BETA_BIN, NCTR = 24.0, 10       # binary position lookup (--bin-pos): scores are multiples of 24 up to 264
BETA_ST, BETA_CNT = 400.0, 100.0  # streaming variant (--stream): state gather and count gather
C_EMPTY = 100.0
G0 = 16.0                       # gate for the operand units (pre-activations of order 1)

K_CONST = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]
IV = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]
REG = "abcdefgh"
ROT = [("e", 6), ("e", 11), ("e", 25), ("a", 2), ("a", 13), ("a", 22),
       ("w14", 7), ("w14", 18), ("m14", 3), ("w1", 17), ("w1", 19), ("m1", 10)]
SUMS = ["A", "B", "C", "D", "E", "F", "G", "H", "W"]
COUNT = {
    "A": ["S1", "ch", "rh", "kt", "wt", "S0", "mj", "gh0"],
    "E": ["S1", "ch", "rh", "kt", "wt", "rd", "gh4"],
    "B": ["ra", "gh1"], "C": ["rb", "gh2"], "D": ["rc", "gh3"],
    "F": ["re", "gh5"], "G": ["rf", "gh6"], "H": ["rg", "gh7"],
    "W": ["s1", "w6", "s0", "w15"],
}
TARGET = {"A": "ra", "B": "rb", "C": "rc", "D": "rd", "E": "re", "F": "rf", "G": "rg", "H": "rh", "W": "pre"}


def bit(x, i):
    return (x >> i) & 1


class Dims:
    def __init__(self):
        self.ix, self.frozen = {}, False

    def __call__(self, name):
        if name not in self.ix:
            assert not self.frozen, f"unknown dim {name}"
            self.ix[name] = len(self.ix)
        return self.ix[name]


def build(Kb, two_sided=False, bin_pos=False, stream=False, requant=False):
    assert 32 % Kb == 0
    M = 32 // Kb
    RAMP = 2.0 ** (Kb + 1)
    G = 16.0 * RAMP                                   # gate for the step units (the sum term stays below 8 RAMP)
    start = WS - (32 + M)                              # carry_0 at start, then K lanes, carry_1, ...
    lane_pos = {m * Kb + r: start + m * (Kb + 1) + 1 + r for m in range(M) for r in range(Kb)}
    carry_pos = {m: start + m * (Kb + 1) for m in range(M)}
    D = Dims()
    for nm in (["one", "pos", "pos2", "is0", "endc", "isl", "cs", "sn", "off", "ge3", "ge10", "iso", "iscar",
                "istop", "rk", "qsink"] + [f"lm{m}" for m in range(M)] + [f"topm{m}" for m in range(M - 1)]
               + [f"qtop{m}" for m in range(M - 1)]
               + [f"vb{m}" for m in range(8)] + [f"pb{b}" for b in range(PB)] + [f"pf{k}" for k in range(8)]
               + [f"thm{k}" for k in range(8)] + [f"sel{m}" for m in range(8)] + [f"kc{t}" for t in range(64)]
               + [f"osel{k}" for k in range(8)] + [f"g{q}{x}" for q in range(4) for x in "cs"]):
        D(nm)
    for nm in ([f"r{x}" for x in REG] + [f"H{k}" for k in range(8)] + [f"w{k}" for k in range(1, 16)]
               + ["m14", "m1", "pre", "ptr", "done"] + [f"ph{t}" for t in range(64)] + [f"lenb{m}" for m in range(8)]):
        D(nm)
    for nm in ([f"x{s}{r}" for s, r in ROT] + [f"fb{m}" for m in range(8)] + ["efs"] + [f"Lb{b}" for b in range(PB)]
               + ["S1", "S0", "s0", "s1", "ch", "mj", "wt", "kt", "gl"] + [f"gh{k}" for k in range(8)]
               + [f"av{s}" for s in SUMS] + [f"co{s}" for s in SUMS] + [f"cin{s}" for s in SUMS]
               + [f"gth{q}{k}" for q in range(4) for k in range(8)] + [f"nib{q}" for q in range(4)]):
        D(nm)
    if bin_pos:                                        # bits of the byte offset, and a binary counter k = ptr / 4
        for nm in ["off0", "off1"] + [f"ctr{j}" for j in range(NCTR)]:
            D(nm)
    if stream:
        # constants: the lane's nibble bit q = i % 4 and nibble angle (7 - i // 4) / 8 (query of the state gather);
        # the output slot's nibble angle (o % 8) / 8 (key); count digit d on workspace token 1 + d; the two hex fields
        for nm in ([f"nq{q}" for q in range(4)] + ["lqc", "lqs", "nc", "ns"] + [f"cnt{d}" for d in range(16)]
                   + [f"sx{q}" for q in range(4)] + [f"cx{q}" for q in range(4)]):
            D(nm)
        for nm in ["phI", "first"]:                    # state: the initial loop, and "still in the first block"
            D(nm)
        for nm in (["e0s", "ini"] + [f"sg{k}{q}" for k in range(8) for q in range(4)] + [f"stb{k}" for k in range(8)]
                   + [f"cgh{q}" for q in range(4)] + [f"cgl{q}" for q in range(4)]):
            D(nm)
    DM = len(D.ix)
    D.frozen = True

    # ------------------------------------------------------------ embeddings
    E_byte = np.zeros((257, DM))
    for v in range(256):
        for m in range(8):
            E_byte[v, D(f"vb{m}")] = bit(v, m)
    E_pos = np.zeros((NPOS, DM))
    for p in range(NPOS):
        if not bin_pos:                                # the binary lookup needs neither pos nor pos^2
            E_pos[p, D("pos")], E_pos[p, D("pos2")] = p, p * p
        for b in range(PB):
            E_pos[p, D(f"pb{b}")] = bit(p, b)
        if p % 64 >= 56:
            E_pos[p, D(f"pf{p % 64 - 56}")] = 1
    E_slot = np.zeros((WS + 1, DM))
    E_slot[:, D("one")] = 1
    E_slot[:, D("ph0")] = 1
    E_slot[:, D("qsink")] = 1                          # carry head: everyone reads the sink (zero carry) ...
    for j in range(WS):
        r = E_slot[1 + j]
        for k in range(8):
            r[D(f"thm{k}")] = int(j >= k + 1)
        r[D("endc")] = int(j >= END0)
        if j == 0:
            r[D("is0")], r[D("vb7")] = 1, 1
        if OUT0 <= j < OUT0 + 64:
            o = j - OUT0
            k, nib = divmod(o, 8)
            r[D("iso")], r[D(f"osel{k}")] = 1, 1
            for q in range(4):
                th = 2 * math.pi * (4 * (7 - nib) + q) / 32
                r[D(f"g{q}c")], r[D(f"g{q}s")] = math.cos(th), math.sin(th)
    for m, j in carry_pos.items():
        r = E_slot[1 + j]
        r[D("iscar")], r[D(f"lm{m}")], r[D("rk")] = 1, 1, 0
        if m >= 1:                                     # ... except carry token m >= 1: the top lane of limb m - 1
            r[D("qsink")], r[D(f"qtop{m - 1}")] = 0, 1
    for i, j in lane_pos.items():
        r = E_slot[1 + j]
        m, rr = divmod(i, Kb)
        th = 2 * math.pi * i / 32
        r[D("isl")], r[D("cs")], r[D("sn")] = 1, math.cos(th), math.sin(th)
        r[D("off")], r[D(f"sel{i % 8}")] = 3 - i // 8, 1
        if bin_pos:
            r[D("off0")], r[D("off1")] = bit(3 - i // 8, 0), bit(3 - i // 8, 1)
        r[D("ge3")], r[D("ge10")] = int(i >= 3), int(i >= 10)
        r[D(f"lm{m}")], r[D("rk")] = 1, rr
        if rr == Kb - 1:
            r[D("istop")] = 1
            if m < M - 1:
                r[D(f"topm{m}")] = 1
        for t in range(64):
            r[D(f"kc{t}")] = bit(K_CONST[t], i)
        if not stream:                                 # the streaming variant reads H from its input instead
            for k in range(8):
                r[D(f"r{REG[k]}")] = r[D(f"H{k}")] = bit(IV[k], i)
        else:
            th = 2 * math.pi * (7 - i // 4) / 8
            r[D(f"nq{i % 4}")], r[D("lqc")], r[D("lqs")] = 1, math.cos(th), math.sin(th)
    extra_emb = []
    if stream:
        E_slot[:, D("ph0")], E_slot[:, D("phI")], E_slot[:, D("first")] = 0, 1, 1
        for j in range(WS):
            r = E_slot[1 + j]
            if OUT0 <= j < OUT0 + 64:                  # output slot o: also holds input hex digit o of H
                th = 2 * math.pi * ((j - OUT0) % 8) / 8
                r[D("nc")], r[D("ns")] = math.cos(th), math.sin(th)
            if 1 <= j <= 16:                           # count digit d = j - 1
                r[D(f"cnt{j - 1}")] = 1
        for name in ("sx", "cx"):                      # fields 3 and 4: an ASCII code, 0 = none
            E = np.zeros((128, DM))
            for v, ch in enumerate("0123456789abcdef"):
                for q in range(4):
                    E[ord(ch), D(f"{name}{q}")] = bit(v, q)
            extra_emb.append(E)

    # ------------------------------------------------------------ layer helpers
    class Attn:
        def __init__(self):
            self.heads, self.q, self.k, self.v, self.o, self.sk, self.sv = [], [], [], [], [], 0, 0

        def head(self, dk, dv, mask, q, k, v):
            for d_, vals in q.items():
                for c, x in enumerate(vals):
                    if x:
                        self.q.append((D(d_), self.sk + c, x * math.sqrt(dk)))
            for d_, vals in k.items():
                for c, x in enumerate(vals):
                    if x:
                        self.k.append((D(d_), self.sk + c, x))
            targets = []
            for s, t in v:
                if t not in targets:
                    targets.append(t)
                self.v.append((D(s), self.sv + targets.index(t), 1.0))
            assert len(targets) == dv
            for c, t in enumerate(targets):
                self.o.append((self.sv + c, D(t), 1.0))
            self.heads.append({"dk": dk, "dv": dv, "mask": mask})
            self.sk, self.sv = self.sk + dk, self.sv + dv

    class MLP:
        def __init__(self):
            self.w1, self.b1, self.w2 = [], [], []

        def unit(self, inp, bias, out):
            u = len(self.b1)
            self.w1 += [(D(d_), u, x) for d_, x in inp.items() if x]
            self.b1.append(bias)
            self.w2 += [(u, D(d_), x) for d_, x in out.items() if x]
            (x, c), = inp.items() if len(inp) == 1 else ((None, None),)
            if two_sided and bias == 0 and c == 1 and out.get(x) == -1:
                # A clear or move: relu(x) is subtracted from x (and perhaps added elsewhere). On its own it removes
                # only positive leftovers. The mirrored unit relu(-x) handles the negative part, so that together they
                # move x exactly (x = relu(x) - relu(-x)): negative noise no longer piles up.
                self.unit({x: -1}, 0, {d_: -v for d_, v in out.items()})

        def gated(self, inp, bias, out, gate="isl", g=G0):
            """A unit that is active only on tokens with gate = 1 (elsewhere its pre-activation is <= -g + ...)."""
            self.unit({**inp, gate: inp.get(gate, 0) + g}, bias - g, out)

        def clear(self, *names):
            for nm in names:
                self.unit({nm: 1}, 0, {nm: -1})

        def snap(self, name, max_val=1):
            """Exact integer re-quantisation for x in {0, ..., max_val} with |noise| < 0.25 (error-correction step of
            Giannou et al. 2023): subtracts x = relu(x) - relu(-x) and adds sum_{j=0}^{max_val-1} [2 relu(x - j - 0.25)
            - 2 relu(x - j - 0.75)]. All weights and biases are exact powers of two."""
            self.unit({name: 1}, 0, {name: -1})
            if not two_sided:
                self.unit({name: -1}, 0, {name: 1})
            for j in range(max_val):
                self.unit({name: 1}, -(j + 0.25), {name: 2})
                self.unit({name: 1}, -(j + 0.75), {name: -2})

    def rot_query(phi):
        c, s = math.cos(2 * math.pi * phi / 32), math.sin(2 * math.pi * phi / 32)
        return {"cs": [BETA_ROT * c, BETA_ROT * s], "sn": [-BETA_ROT * s, BETA_ROT * c]}

    LANE_KEY = {"cs": [1, 0], "sn": [0, 1]}
    POS_KEY = {"pos": [1, 0], "pos2": [0, 1]}
    msg = {f"ph{t}": 1 for t in range(16)}
    layers = []

    # ---- layer 0: operands (as in ../build.py, operand units gated to the lanes)
    A0, M0 = Attn(), MLP()
    end_v = [("endc", "efs")] + ([("is0", "e0s")] if stream else [])   # e0s: the block starts at the 0x80 token
    for s, r in ROT:
        src = {"e": "re", "a": "ra"}.get(s, s)
        A0.head(2, 1, "none", rot_query(r), LANE_KEY, [(src, f"x{s}{r}")])
    if not bin_pos:
        # Quadratic lookup: score 2 beta t pos - beta pos^2 peaks at pos = t, with values up to beta t^2.
        A0.head(2, 8, "none", {"ptr": [2 * BETA_POS, 0], "off": [2 * BETA_POS, 0], "one": [0, -BETA_POS]}, POS_KEY,
                [(f"vb{m}", f"fb{m}") for m in range(8)] + [(f"lenb{m}", f"fb{m}") for m in range(8)])
        A0.head(2, len(end_v), "none", {"ptr": [2 * BETA_POS, 0], "one": [0, -BETA_POS]}, POS_KEY, end_v)
    else:
        # Binary lookup: key = the position bits as +-1, query = beta * (the bits of t = 4 k + off as +-1), so the score
        # is beta (PB - 2 * Hamming(t, pos)): at most PB beta, gap 2 beta, independent of the message length. The low
        # two bits of t are the bits of off, the others the counter k (ptr is always a multiple of 4).
        key = {f"pb{b}": [2 if c == b else 0 for c in range(PB)] for b in range(PB)}
        key["one"] = [-1] * PB

        def bin_query(with_off):
            q = {"one": [-BETA_BIN] * PB}
            for b in range(PB):
                src = (f"off{b}" if with_off else None) if b < 2 else f"ctr{b - 2}"
                if src:
                    q.setdefault(src, [0] * PB)[b] = 2 * BETA_BIN
            return q

        A0.head(PB, 8, "none", bin_query(True), key,
                [(f"vb{m}", f"fb{m}") for m in range(8)] + [(f"lenb{m}", f"fb{m}") for m in range(8)])
        A0.head(PB, len(end_v), "none", bin_query(False), key, end_v)
    A0.head(1, PB, "none", {"one": [BETA_LEN]}, {"is0": [1]}, [(f"pb{b}", f"Lb{b}") for b in range(PB)])
    if stream:
        # State gather: lane i reads, for each word k, the input hex digit 8 k + 7 - i // 4 from the output slots:
        # score BETA_ST (cos of the nibble-angle difference + [slot of word k]); gap >= 0.29 BETA_ST.
        for k in range(8):
            A0.head(3, 4, "none", {"lqc": [BETA_ST, 0, 0], "lqs": [0, BETA_ST, 0], "one": [0, 0, BETA_ST]},
                    {"nc": [1, 0, 0], "ns": [0, 1, 0], f"osel{k}": [0, 0, 1]}, [(f"sx{q}", f"sg{k}{q}") for q in range(4)])
        # Count gather: the token of length byte k (pf_k) reads count digits 2 k (high nibble) and 2 k + 1 (low).
        for half, tgt in ((0, "cgh"), (1, "cgl")):
            q = {f"pf{k}": [BETA_CNT if c == 2 * k + half else 0 for c in range(16)] for k in range(8)}
            kk = {f"cnt{d}": [1 if c == d else 0 for c in range(16)] for d in range(16)}
            A0.head(16, 4, "none", q, kk, [(f"cx{q_}", f"{tgt}{q_}") for q_ in range(4)])

    def parity3(xs, out):
        for b, c in ((0, 1), (-1, -2), (-2, 2)):
            M0.gated({x: 1 for x in xs}, b, {out: c})

    parity3(["xe6", "xe11", "xe25"], "S1")
    parity3(["xa2", "xa13", "xa22"], "S0")
    parity3(["xw147", "xw1418", "xm143"], "s0")
    parity3(["xw117", "xw119", "xm110"], "s1")
    M0.gated({"re": 1, "rf": 1}, -1, {"ch": 1})
    M0.gated({"rg": 1, "re": -1}, 0, {"ch": 1})
    M0.gated({"ra": 1, "rb": 1, "rc": 1}, -1, {"mj": 1})
    M0.gated({"ra": 1, "rb": 1, "rc": 1}, -2, {"mj": -1})
    for m in range(8):
        M0.gated({f"fb{m}": 1, f"sel{m}": 1, **msg}, -2, {"wt": 1})
    M0.gated({"pre": 1, **{k: -1 for k in msg}}, 0, {"wt": 1})
    for t in range(64):
        M0.gated({f"ph{t}": 1, f"kc{t}": 1}, -1, {"kt": 1})
    M0.unit({"ph63": 1, "done": -1}, 0, {"gl": 1})
    for k in range(8):
        M0.gated({f"H{k}": 1, "ph63": 1, "done": -1}, -1, {f"gh{k}": 1})
    M0.unit({"ph0": 1, "efs": 1, "done": -1}, -1, {"done": 1})
    if not bin_pos:
        M0.unit(msg, 0, {"ptr": 4})
    else:
        # k += 1 in every message round. With U_j = [ctr_0 .. ctr_j all 1 and a message round] (U_-1 = [message
        # round]), bit b changes by U_(b-1) - 2 U_b: it flips exactly when all lower bits are 1. Small integers only.
        M0.unit(msg, 0, {"ctr0": 1})
        for j in range(NCTR):
            out = {f"ctr{j}": -2, **({f"ctr{j + 1}": 1} if j + 1 < NCTR else {})}
            M0.unit({**{f"ctr{i}": 1 for i in range(j + 1)}, **msg}, -(j + 1), out)
    for t in range(64):
        M0.unit({f"ph{t}": 1}, 0, {f"ph{t}": -1, f"ph{(t + 1) % 64}": 1})
    for m in range(8):
        for k in range(8):
            b = 8 * (7 - k) + m - 3
            if 0 <= b < PB:
                M0.unit({f"pf{k}": 1, f"thm{k}": 1, f"Lb{b}": 1}, -2, {f"lenb{m}": 1})
            if stream:                                 # + the count's bits (they never overlap those of 8 L)
                cg = f"cgh{m - 4}" if m >= 4 else f"cgl{m}"
                M0.unit({f"pf{k}": 1, f"thm{k}": 1, cg: 1}, -2, {f"lenb{m}": 1})
        M0.unit({f"lenb{m}": 1}, 0, {f"lenb{m}": -1})
    if stream:
        M0.unit({"phI": 1}, 0, {"phI": -1, "ph0": 1, "ini": 1})     # the initial loop: then round 0
        for k in range(8):                             # the lane's bit of input word k
            for q in range(4):
                M0.unit({f"sg{k}{q}": 1, f"nq{q}": 1, "phI": 1}, -2, {f"stb{k}": 1})
        # A block that starts exactly at the 0x80 token after the first block does not exist: a chunk of a positive
        # multiple of 64 bytes is an update (no padding); any other chunk is the last one and is padded.
        M0.unit({"ph0": 1, "e0s": 1, "first": -1, "done": -1}, -1, {"done": 1})
        M0.unit({"first": 1, "ph63": 1}, -1, {"first": -1})
    M0.clear(*[f"x{s}{r}" for s, r in ROT], *[f"fb{m}" for m in range(8)], "efs", *[f"Lb{b}" for b in range(PB)],
             *[f"gth{q}{k}" for q in range(4) for k in range(8)], *[f"nib{q}" for q in range(4)],
             *(["e0s", *[f"sg{k}{q}" for k in range(8) for q in range(4)], *[f"cgh{q}" for q in range(4)],
                *[f"cgl{q}" for q in range(4)]] if stream else []))
    layers.append((A0, M0))

    # ---- the additions: M passes of (sum head, MLP), with a carry head between passes
    def sum_head():
        A = Attn()
        q = {f"lm{m}": [BETA_SUM if c == m else 0 for c in range(M + 1)] for m in range(M)}
        q["one"] = [0] * M + [math.log(2)]
        k = {f"lm{m}": [1 if c == m else 0 for c in range(M + 1)] for m in range(M)}
        k["rk"] = [0] * M + [1]
        A.head(M + 1, 9, "causal", q, k, [(x, f"av{s}") for s in SUMS for x in COUNT[s] + [f"cin{s}"]])
        return A

    def step(Mx, s, thr, out, sign, gate):
        """sign * [av_s >= thr] (exact 0/1 within half a unit of the sum), only on tokens with gate = 1."""
        Mx.gated({f"av{s}": RAMP}, -RAMP * thr + 1.5, {out: sign}, gate=gate, g=G)
        Mx.gated({f"av{s}": RAMP}, -RAMP * thr + 0.5, {out: -sign}, gate=gate, g=G)

    for p in range(M):
        A, Mx = sum_head(), MLP()
        if p < M - 1:                                  # carry-out of every limb, at its top lane: floor(av)
            for s in SUMS:
                for kk in range(1, 8):
                    step(Mx, s, kk, f"co{s}", 1, "istop")
            Mx.clear(*[f"av{s}" for s in SUMS], *[f"cin{s}" for s in SUMS])
            layers.append((A, Mx))
            C, Mc = Attn(), MLP()                      # carry token m + 1 <- carry-out of limb m; the rest: 0
            qd = {"qsink": [BETA_CAR if c == 0 else 0 for c in range(M)]}
            kd = {"is0": [1 if c == 0 else 0 for c in range(M)]}
            for m in range(M - 1):
                qd[f"qtop{m}"] = [BETA_CAR if c == 1 + m else 0 for c in range(M)]
                kd[f"topm{m}"] = [1 if c == 1 + m else 0 for c in range(M)]
            C.head(M, 9, "none", qd, kd, [(f"co{s}", f"cin{s}") for s in SUMS])
            Mc.clear(*[f"co{s}" for s in SUMS])
            layers.append((C, Mc))
        else:                                          # last pass: bit i = floor(2 av) mod 2; commit the round
            for s in SUMS:
                for kk in range(1, 2 * len(COUNT[s]) + 7):
                    step(Mx, s, kk / 2, TARGET[s], 1 if kk % 2 else -1, "isl")
                Mx.unit({TARGET[s]: 1}, 0, {TARGET[s]: -1})
            for k in range(15, 0, -1):
                Mx.unit({f"w{k}": 1}, 0, {f"w{k}": -1, **({f"w{k + 1}": 1} if k < 15 else {})})
            Mx.unit({"wt": 1}, 0, {"wt": -1, "w1": 1})
            Mx.unit({"w13": 1, "ge3": 1}, -1, {"m14": 1})
            Mx.unit({"m14": 1}, 0, {"m14": -1})
            Mx.unit({"wt": 1, "ge10": 1}, -1, {"m1": 1})
            Mx.unit({"m1": 1}, 0, {"m1": -1})
            Mx.clear("S1", "S0", "s0", "s1", "ch", "mj", "kt", *[f"gh{k}" for k in range(8)],
                     *[f"av{s}" for s in SUMS], *[f"cin{s}" for s in SUMS])
            layers.append((A, Mx))

    # ---- H update, then the output slots read their hex digit
    M2 = MLP()
    for k in range(8):
        M2.unit({f"r{REG[k]}": 1, "gl": 1}, -1, {f"H{k}": 1})
        M2.unit({f"H{k}": 1, "gl": 1}, -1, {f"H{k}": -1})
    if stream:                                         # initial loop: a..h and H <- the input chaining value
        for k in range(8):
            M2.unit({f"r{REG[k]}": 1, "ini": 1}, -1, {f"r{REG[k]}": -1})
            M2.unit({f"stb{k}": 1, "ini": 1}, -1, {f"r{REG[k]}": 1, f"H{k}": 1})
        M2.clear("ini", *[f"stb{k}" for k in range(8)])
    M2.clear("gl")
    if requant:
        # Snap binary constant indicators, the limb-rank rk (0..K-1), the phase counter and done back to exact integers
        # once per loop to prevent noise accumulation across loops.
        bin_dims = (["one", "is0", "endc", "isl", "ge3", "ge10", "iso", "iscar", "istop", "qsink", "done"]
                    + [f"lm{m}" for m in range(M)] + [f"topm{m}" for m in range(M - 1)]
                    + [f"qtop{m}" for m in range(M - 1)] + [f"sel{m}" for m in range(8)]
                    + [f"osel{k}" for k in range(8)] + [f"thm{k}" for k in range(8)]
                    + [f"ph{t}" for t in range(64)])
        if bin_pos:
            bin_dims += ["off0", "off1"]
        if stream:
            bin_dims += ([f"nq{q}" for q in range(4)] + [f"cnt{d}" for d in range(16)]
                         + [f"sx{q}" for q in range(4)] + [f"cx{q}" for q in range(4)] + ["phI", "first"])
        for nm in bin_dims:
            M2.snap(nm, 1)
        M2.snap("rk", Kb - 1)
    layers.append((None, M2))
    A3, M3 = Attn(), MLP()
    for q in range(4):
        A3.head(2, 8, "none", {f"g{q}c": [BETA_ROT, 0], f"g{q}s": [0, BETA_ROT]}, LANE_KEY,
                [(f"H{k}", f"gth{q}{k}") for k in range(8)])
        for k in range(8):
            M3.unit({f"gth{q}{k}": 1, f"osel{k}": 1}, -1, {f"nib{q}": 1})
    layers.append((A3, M3))

    W_out, b_out = np.zeros((DM, 17)), np.zeros(17)
    W_out[D("iso"), 0], b_out[0] = -C_EMPTY, C_EMPTY
    for d_ in range(16):
        sg = [2 * bit(d_, q) - 1 for q in range(4)]
        for q in range(4):
            W_out[D(f"nib{q}"), d_ + 1] = 2 * sg[q]
        b_out[d_ + 1] = -sum(sg)

    def dense(entries, shape):
        a = np.zeros(shape)
        for r_, c_, x in entries:
            a[r_, c_] += x
        return a

    arrays = {"emb.0": E_byte, "emb.1": E_pos, "emb.2": E_slot, "out.W": W_out, "out.b": b_out}
    for f, E in enumerate(extra_emb, start=3):
        arrays[f"emb.{f}"] = E
    cfg_layers = []
    for l, (A, Mx) in enumerate(layers):
        dff = len(Mx.b1)
        if A is not None:
            arrays[f"L{l}.Wq"] = dense(A.q, (DM, A.sk))
            arrays[f"L{l}.Wk"] = dense(A.k, (DM, A.sk))
            arrays[f"L{l}.Wv"] = dense(A.v, (DM, A.sv))
            arrays[f"L{l}.Wo"] = dense(A.o, (A.sv, DM))
        arrays[f"L{l}.W1"] = dense(Mx.w1, (DM, dff))
        arrays[f"L{l}.b1"] = np.array(Mx.b1, dtype=np.float64)
        arrays[f"L{l}.W2"] = dense(Mx.w2, (dff, DM))
        arrays[f"L{l}.b2"] = np.zeros(DM)
        cfg_layers.append({"heads": A.heads if A is not None else [], "d_ff": dff})
    meta = {"bits": Kb, "limbs": M, **({"two_sided_clear": True} if two_sided else {}),
            **({"binary_position_lookup": True} if bin_pos else {}), **({"stream": True} if stream else {}),
            **({"requantise": True} if requant else {}), "d_model": DM, "lanes": {str(i): p for i, p in lane_pos.items()},
            "carry_tokens": {str(m): p for m, p in carry_pos.items()}, "ramp": RAMP}
    return arrays, cfg_layers, dict(D.ix), meta


def write(Kb, out, two_sided=False, bin_pos=False, stream=False, requant=False):
    arrays, cfg_layers, dims, meta = build(Kb, two_sided, bin_pos, stream, requant)
    os.makedirs(out, exist_ok=True)
    store, nonzero, total = {}, 0, 0
    for k, a in arrays.items():
        flat = a.reshape(-1)
        idx = np.flatnonzero(flat)
        store[k + ".shape"], store[k + ".idx"], store[k + ".val"] = np.array(a.shape), idx.astype(np.int64), flat[idx]
        nonzero, total = nonzero + len(idx), total + flat.size
    np.savez_compressed(os.path.join(out, "weights.npz"), **store)
    fields = ["byte (256 = blank)", "position", "slot (0 = text, 1 + j = workspace token j)"]
    if stream:
        fields += ["input hex digit of H (ASCII code; 0 = none)", "input hex digit of the bit count (ASCII code; 0 = none)"]
    cfg = {"d_model": meta["d_model"],
           "fields": fields,
           "layers": cfg_layers, "loops": {"const": 0, "lin": 64, "div": 64, "log2": 0},
           "alphabet": [""] + list("0123456789abcdef")}
    json.dump(cfg, open(os.path.join(out, "network.json"), "w"), indent=1)
    json.dump({"dims": dims, **meta}, open(os.path.join(out, "dims.json"), "w"), indent=1)
    if stream:
        src = open(os.path.join(HERE, "stream_tokenizer.py")).read()
    else:
        src = open(os.path.join(HERE, "..", "tokenizer.py")).read()        # the same tokenizer as the original
    open(os.path.join(out, "tokenizer.py"), "w").write(src)
    print(f"K = {Kb}: {meta['limbs']} limbs, d_model {meta['d_model']}, {len(cfg_layers)} layers "
          f"{[(len(L['heads']), L['d_ff']) for L in cfg_layers]}, weights {total:,} ({nonzero:,} nonzero)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, nargs="+", default=[16])
    ap.add_argument("--two-sided", action="store_true",
                    help="mirror every clear or move unit with relu(-x); adds _ts to the folder name")
    ap.add_argument("--bin-pos", action="store_true",
                    help="binary position lookup instead of the quadratic one (no pos^2); adds _bp to the folder name")
    ap.add_argument("--stream", action="store_true",
                    help="streaming variant: chaining value and bit count in, new chaining value out; adds _st")
    ap.add_argument("--requant", action="store_true",
                    help="snap constant indicators, rk and the phase counter to exact integers each loop; adds _rq")
    a = ap.parse_args()
    for kb in a.bits:
        name = (f"k{kb}" + ("_st" if a.stream else "") + ("_ts" if a.two_sided else "")
                + ("_bp" if a.bin_pos else "") + ("_rq" if a.requant else ""))
        write(kb, os.path.join(HERE, name), a.two_sided, a.bin_pos, a.stream, a.requant)
