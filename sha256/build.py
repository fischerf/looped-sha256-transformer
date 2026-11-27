#!/usr/bin/env python3
"""Write the SHA-256 looped transformer: every weight is set by a formula below, nothing is trained.

Output: network.json, weights.npz (sparse storage) and tokenizer.py next to this file, in the format of the generic
runner of Looped Weight-Space Programming (submodule external/LoopedWSP, weights/more_networks/runner): one shared
block of layers, softmax attention, ReLU MLPs, no norm, "emit" readout.

One loop = one SHA-256 compression round. 64 loops = one 512-bit block. See README.md for the full design.

Token layout (tokenizer.py): one token per UTF-8 byte of the text, then a fixed suffix of WS = 73 blank workspace
tokens j = 0..72. Roles of the workspace tokens (a token may hold several roles; each role uses its own dims):
  j = 0          the padding byte 0x80; its position is L (the message length), read for the length field
  j = 1..71      the zero padding and the 8 length bytes (the network writes these itself)
  j >= 9         "past the end" flag: a block whose first byte lands here does not exist
  j = 9..72      64 output slots, one hex digit each
  j = 41..72     32 bit lanes: lane i holds bit i of every 32-bit word (a..h, H0..H7, the message schedule)
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

NPOS = 2048                     # position table size = context window (message bytes + 73 workspace tokens)
WS = 73                         # workspace tokens; 73 = 9 + 64 makes R = 64 * ceil(n / 64) = 64 * (blocks + 1)
PB = (NPOS - 1).bit_length()    # bits of a position (and so of the length L)
LANE0, OUT0, END0 = 41, 9, 9    # first lane, first output slot, first "past the end" workspace token

BETA_ROT = 4000.0               # lane-to-lane hard attention (angle gap 1 - cos(2 pi / 32) = 0.0192 -> 77 nats)
BETA_POS = 60.0                 # position lookup: score -BETA_POS (p - target)^2 -> 60 nats per step
BETA_SUM = 60.0                 # carry head: lanes score BETA_SUM + i ln 2, everything else 0
BETA_LEN = 100.0                # length head: the j = 0 token scores BETA_LEN, everything else 0
RAMP = 2.0 * (2 ** 32 - 1)      # slope of the clean step functions in the bit-extraction MLP
C_EMPTY = 100.0                 # logit of "" on non-output tokens

K = [0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
     0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
     0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
     0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
     0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
     0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
     0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
     0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]
IV = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]
REG = "abcdefgh"


class Dims:
    """Named residual dimensions."""

    def __init__(self):
        self.ix, self.frozen = {}, False

    def __call__(self, name):
        if name not in self.ix:
            assert not self.frozen, f"unknown dim {name}"
            self.ix[name] = len(self.ix)
        return self.ix[name]

    def __len__(self):
        return len(self.ix)


D = Dims()

# ---------------------------------------------------------------- residual layout (allocation order = index order)
# constants written by the embedding
for nm in (["one", "pos", "pos2", "is0", "endc", "isl", "li", "cs", "sn", "off", "ge3", "ge10", "iso"]
           + [f"vb{m}" for m in range(8)] + [f"pb{b}" for b in range(PB)] + [f"pf{k}" for k in range(8)]
           + [f"thm{k}" for k in range(8)] + [f"sel{m}" for m in range(8)] + [f"kc{t}" for t in range(64)]
           + [f"tau{k}" for k in range(1, 16)] + [f"osel{k}" for k in range(8)]
           + [f"g{q}{x}" for q in range(4) for x in "cs"]):
    D(nm)
# state, carried from loop to loop
for nm in ([f"r{x}" for x in REG] + [f"H{k}" for k in range(8)] + [f"w{k}" for k in range(1, 16)]
           + ["m14", "m1", "pre", "ptr", "done"] + [f"ph{t}" for t in range(64)] + [f"lenb{m}" for m in range(8)]):
    D(nm)
# scratch, written and cleared inside one loop (gth*, nib* live from the end of one loop to the start of the next)
ROT = [("e", 6), ("e", 11), ("e", 25), ("a", 2), ("a", 13), ("a", 22),            # Sigma1(e), Sigma0(a)
       ("w14", 7), ("w14", 18), ("m14", 3), ("w1", 17), ("w1", 19), ("m1", 10)]   # sigma0(W[t-14]), sigma1(W[t-1])
SUMS = ["A", "B", "C", "D", "E", "F", "G", "H", "W"]
for nm in ([f"x{s}{r}" for s, r in ROT] + [f"fb{m}" for m in range(8)] + ["efs"] + [f"Lb{b}" for b in range(PB)]
           + ["S1", "S0", "s0", "s1", "ch", "mj", "wt", "kt", "gl"] + [f"gh{k}" for k in range(8)]
           + [f"av{s}" for s in SUMS] + [f"gth{q}{k}" for q in range(4) for k in range(8)] + [f"nib{q}" for q in range(4)]):
    D(nm)
DM = len(D)
D.frozen = True


def bit(x, i):
    return (x >> i) & 1


# ---------------------------------------------------------------- embeddings: byte, position, slot
E_byte = np.zeros((257, DM))                       # 0..255 a byte, 256 a blank workspace token
for v in range(256):
    for m in range(8):
        E_byte[v, D(f"vb{m}")] = bit(v, m)

E_pos = np.zeros((NPOS, DM))
for p in range(NPOS):
    E_pos[p, D("pos")], E_pos[p, D("pos2")] = p, p * p
    for b in range(PB):
        E_pos[p, D(f"pb{b}")] = bit(p, b)
    if p % 64 >= 56:
        E_pos[p, D(f"pf{p % 64 - 56}")] = 1

E_slot = np.zeros((WS + 1, DM))                    # 0 a message byte, 1 + j workspace token j
E_slot[:, D("one")] = 1
E_slot[:, D("ph0")] = 1                            # every token starts at round 0, pointer 0, not done
for j in range(WS):
    r = E_slot[1 + j]
    for k in range(8):
        r[D(f"thm{k}")] = int(j >= k + 1)
    r[D("endc")] = int(j >= END0)
    if j == 0:
        r[D("is0")], r[D("vb7")] = 1, 1            # the 0x80 byte
    if OUT0 <= j < OUT0 + 64:                      # output slot o: hex digit o of the digest
        o = j - OUT0
        k, nib = divmod(o, 8)
        r[D("iso")], r[D(f"osel{k}")] = 1, 1
        for q in range(4):
            th = 2 * math.pi * (4 * (7 - nib) + q) / 32
            r[D(f"g{q}c")], r[D(f"g{q}s")] = math.cos(th), math.sin(th)
    if LANE0 <= j < LANE0 + 32:                    # bit lane i
        i = j - LANE0
        th = 2 * math.pi * i / 32
        r[D("isl")], r[D("li")], r[D("cs")], r[D("sn")] = 1, i, math.cos(th), math.sin(th)
        r[D("off")], r[D(f"sel{i % 8}")] = 3 - i // 8, 1
        r[D("ge3")], r[D("ge10")] = int(i >= 3), int(i >= 10)
        for t in range(64):
            r[D(f"kc{t}")] = bit(K[t], i)
        for kk in range(1, 16):
            r[D(f"tau{kk}")] = kk * 2.0 ** i / (2.0 ** (i + 1) - 1)
        for k in range(8):
            r[D(f"r{REG[k]}")] = r[D(f"H{k}")] = bit(IV[k], i)


# ---------------------------------------------------------------- layer builders
class Attn:
    def __init__(self):
        self.heads, self.q, self.k, self.v, self.o = [], [], [], [], []   # q/k/v: (dim, col, val); o: (col, dim, val)
        self.sk = self.sv = 0

    def head(self, dk, dv, mask, q, k, v):
        """q, k: {dim: [val per column]}; v: list of (source dim, target dim) or (source dim, target dim, val)."""
        for d_, vals in q.items():
            for c, x in enumerate(vals):
                if x:
                    self.q.append((d_, self.sk + c, x * math.sqrt(dk)))   # the runner divides scores by sqrt(dk)
        for d_, vals in k.items():
            for c, x in enumerate(vals):
                if x:
                    self.k.append((d_, self.sk + c, x))
        targets = []
        for e in v:
            s, t = e[0], e[1]
            if t not in targets:
                targets.append(t)
            self.v.append((s, self.sv + targets.index(t), e[2] if len(e) > 2 else 1.0))
        assert len(targets) == dv
        for c, t in enumerate(targets):
            self.o.append((self.sv + c, t, 1.0))
        self.heads.append({"dk": dk, "dv": dv, "mask": mask})
        self.sk, self.sv = self.sk + dk, self.sv + dv


class MLP:
    def __init__(self):
        self.w1, self.b1, self.w2 = [], [], []

    def unit(self, inp, bias, out):
        """One hidden unit relu(sum inp[d] h[d] + bias), added to h[d'] with weight out[d']."""
        u = len(self.b1)
        self.w1 += [(D(d_), u, x) for d_, x in inp.items() if x]
        self.b1.append(bias)
        self.w2 += [(u, D(d_), x) for d_, x in out.items() if x]

    def clear(self, *names):
        """h[d] -= relu(h[d]) for dims that are >= 0: sets them back to 0."""
        for nm in names:
            self.unit({nm: 1}, 0, {nm: -1})


def rot_query(phi):
    """Query that makes lane i look at lane i + phi (in units of 2 pi / 32): rotates (cos, sin) by phi."""
    c, s = math.cos(2 * math.pi * phi / 32), math.sin(2 * math.pi * phi / 32)
    return {D("cs"): [BETA_ROT * c, BETA_ROT * s], D("sn"): [-BETA_ROT * s, BETA_ROT * c]}


LANE_KEY = {D("cs"): [1, 0], D("sn"): [0, 1]}
POS_KEY = {D("pos"): [1, 0], D("pos2"): [0, 1]}

# ---- layer 0: gather (rotations, message byte, end flag, length) and compute the round's operand bits
A0, M0 = Attn(), MLP()
for s, r in ROT:                                   # ROTR_r / SHR_r: lane i reads lane i + r (mod 32)
    src = {"e": "re", "a": "ra"}.get(s, s)
    A0.head(2, 1, "none", rot_query(r), LANE_KEY, [(D(src), D(f"x{s}{r}"))])
# message byte: lane i reads the byte at position ptr + (3 - i // 8); score -beta (p - target)^2 + const
A0.head(2, 8, "none", {D("ptr"): [2 * BETA_POS, 0], D("off"): [2 * BETA_POS, 0], D("one"): [0, -BETA_POS]}, POS_KEY,
        [(D(f"vb{m}"), D(f"fb{m}")) for m in range(8)] + [(D(f"lenb{m}"), D(f"fb{m}")) for m in range(8)])
# end flag of the byte at position ptr (= 64 b at the start of block b)
A0.head(2, 1, "none", {D("ptr"): [2 * BETA_POS, 0], D("one"): [0, -BETA_POS]}, POS_KEY, [(D("endc"), D("efs"))])
# the length L: the position bits of workspace token 0
A0.head(1, PB, "none", {D("one"): [BETA_LEN]}, {D("is0"): [1]}, [(D(f"pb{b}"), D(f"Lb{b}")) for b in range(PB)])

msg = {f"ph{t}": 1 for t in range(16)}             # rounds 0..15 take W[t] from the message


def parity3(xs, out):
    """out += parity of three bits x: s - 2 relu(s - 1) + 2 relu(s - 2), s = their sum."""
    for b, c in ((0, 1), (-1, -2), (-2, 2)):
        M0.unit({x: 1 for x in xs}, b, {out: c})


parity3(["xe6", "xe11", "xe25"], "S1")
parity3(["xa2", "xa13", "xa22"], "S0")
parity3(["xw147", "xw1418", "xm143"], "s0")
parity3(["xw117", "xw119", "xm110"], "s1")
M0.unit({"re": 1, "rf": 1}, -1, {"ch": 1})          # Ch = e f + (1 - e) g
M0.unit({"rg": 1, "re": -1}, 0, {"ch": 1})
M0.unit({"ra": 1, "rb": 1, "rc": 1}, -1, {"mj": 1})  # Maj = [a + b + c >= 2]
M0.unit({"ra": 1, "rb": 1, "rc": 1}, -2, {"mj": -1})
for m in range(8):                                 # W[t] = message bit (rounds 0..15) or the precomputed word
    M0.unit({f"fb{m}": 1, f"sel{m}": 1, **msg}, -2, {"wt": 1})
M0.unit({"pre": 1, **{k: -1 for k in msg}}, 0, {"wt": 1})
for t in range(64):                                # K[t]: the lane's constant bit for the current round
    M0.unit({f"ph{t}": 1, f"kc{t}": 1}, -1, {"kt": 1})
M0.unit({"ph63": 1, "done": -1}, 0, {"gl": 1})     # last round of a real block
for k in range(8):                                 # H_k joins the sums only in the last round
    M0.unit({f"H{k}": 1, "ph63": 1, "done": -1}, -1, {f"gh{k}": 1})
M0.unit({"ph0": 1, "efs": 1, "done": -1}, -1, {"done": 1})   # a block that starts past the end: stop for good
M0.unit(msg, 0, {"ptr": 4})                        # 4 bytes per message round: ptr = 64 b + 4 min(t, 16)
for t in range(64):                                # round counter: one-hot, rotated by one
    M0.unit({f"ph{t}": 1}, 0, {f"ph{t}": -1, f"ph{(t + 1) % 64}": 1})
for m in range(8):                                 # the length bytes, written by the padding tokens themselves
    for k in range(8):
        b = 8 * (7 - k) + m - 3                    # bit m of byte k of the 64-bit big-endian 8 L is bit b of L
        if 0 <= b < PB:
            M0.unit({f"pf{k}": 1, f"thm{k}": 1, f"Lb{b}": 1}, -2, {f"lenb{m}": 1})
    M0.unit({f"lenb{m}": 1}, 0, {f"lenb{m}": -1})   # (replace, not add: the same value every loop)
M0.clear(*[f"x{s}{r}" for s, r in ROT], *[f"fb{m}" for m in range(8)], "efs", *[f"Lb{b}" for b in range(PB)],
         *[f"gth{q}{k}" for q in range(4) for k in range(8)], *[f"nib{q}" for q in range(4)])

# ---- layer 1: carry head (all nine 32-bit additions at once) and bit extraction; commit the round
A1, M1 = Attn(), MLP()
COUNT = {  # operand bits of each sum (mod 2^32)
    "A": ["S1", "ch", "rh", "kt", "wt", "S0", "mj", "gh0"],      # a' = T1 + T2 (+ H0 in the last round)
    "E": ["S1", "ch", "rh", "kt", "wt", "rd", "gh4"],            # e' = d + T1 (+ H4)
    "B": ["ra", "gh1"], "C": ["rb", "gh2"], "D": ["rc", "gh3"],  # b' = a (+ H1) ...
    "F": ["re", "gh5"], "G": ["rf", "gh6"], "H": ["rg", "gh7"],
    "W": ["s1", "w6", "s0", "w15"],                              # W[t + 1] = s1(W[t-1]) + W[t-6] + s0(W[t-14]) + W[t-15]
}
# causal; lane i weighs lanes j <= i by 2^j: av = sum_j<=i count_j 2^j / (2^(i+1) - 1) = S_i / (2^(i+1) - 1)
A1.head(2, 9, "causal", {D("one"): [BETA_SUM, math.log(2)]}, {D("isl"): [1, 0], D("li"): [0, 1]},
        [(D(x), D(f"av{s}")) for s in SUMS for x in COUNT[s]])
TARGET = {"A": "ra", "B": "rb", "C": "rc", "D": "rd", "E": "re", "F": "rf", "G": "rg", "H": "rh", "W": "pre"}
for s in SUMS:   # bit i of S_i = sum_k (-1)^(k+1) [S_i >= k 2^i]; each step is exact 0/1 within 0.25 of an integer
    for kk in range(1, 2 * len(COUNT[s])):
        sign = 1 if kk % 2 else -1
        M1.unit({f"av{s}": RAMP, f"tau{kk}": -RAMP}, 1.5, {TARGET[s]: sign})
        M1.unit({f"av{s}": RAMP, f"tau{kk}": -RAMP}, 0.5, {TARGET[s]: -sign})
    M1.unit({TARGET[s]: 1}, 0, {TARGET[s]: -1})    # replace the old value
for k in range(15, 0, -1):                         # message schedule window: W[t-k] -> W[t-k-1]
    M1.unit({f"w{k}": 1}, 0, {f"w{k}": -1, **({f"w{k + 1}": 1} if k < 15 else {})})
M1.unit({"wt": 1}, 0, {"wt": -1, "w1": 1})
M1.unit({"w13": 1, "ge3": 1}, -1, {"m14": 1})      # masked copies for SHR: m14 = W[t-14] if i >= 3 else 0
M1.unit({"m14": 1}, 0, {"m14": -1})
M1.unit({"wt": 1, "ge10": 1}, -1, {"m1": 1})       # m1 = W[t-1] if i >= 10 else 0
M1.unit({"m1": 1}, 0, {"m1": -1})
M1.clear("S1", "S0", "s0", "s1", "ch", "mj", "kt", *[f"gh{k}" for k in range(8)], *[f"av{s}" for s in SUMS])

# ---- layer 2: in the last round of a real block, H <- the new a..h (which then already hold H + a..h)
M2 = MLP()
for k in range(8):
    M2.unit({f"r{REG[k]}": 1, "gl": 1}, -1, {f"H{k}": 1})
    M2.unit({f"H{k}": 1, "gl": 1}, -1, {f"H{k}": -1})
M2.clear("gl")

# ---- layer 3: output slots gather the 4 bits of their hex digit from the lanes
A3, M3 = Attn(), MLP()
for q in range(4):
    A3.head(2, 8, "none", {D(f"g{q}c"): [BETA_ROT, 0], D(f"g{q}s"): [0, BETA_ROT]}, LANE_KEY,
            [(D(f"H{k}"), D(f"gth{q}{k}")) for k in range(8)])
    for k in range(8):
        M3.unit({f"gth{q}{k}": 1, f"osel{k}": 1}, -1, {f"nib{q}": 1})

# ---- readout: "" everywhere except the 64 output slots, which write the hex digit sum_q 2^q nib_q
ALPHABET = [""] + list("0123456789abcdef")
W_out, b_out = np.zeros((DM, 17)), np.zeros(17)
W_out[D("iso"), 0], b_out[0] = -C_EMPTY, C_EMPTY
for d_ in range(16):
    sg = [2 * bit(d_, q) - 1 for q in range(4)]
    for q in range(4):
        W_out[D(f"nib{q}"), d_ + 1] = 2 * sg[q]
    b_out[d_ + 1] = -sum(sg)


# ---------------------------------------------------------------- write
def dense(entries, shape):
    a = np.zeros(shape)
    for r, c, x in entries:
        a[r, c] += x
    return a


arrays = {"emb.0": E_byte, "emb.1": E_pos, "emb.2": E_slot, "out.W": W_out, "out.b": b_out}
layers = []
for l, (A, M) in enumerate([(A0, M0), (A1, M1), (None, M2), (A3, M3)]):
    dff = len(M.b1)
    if A is not None:
        arrays[f"L{l}.Wq"] = dense(A.q, (DM, A.sk))
        arrays[f"L{l}.Wk"] = dense(A.k, (DM, A.sk))
        arrays[f"L{l}.Wv"] = dense(A.v, (DM, A.sv))
        arrays[f"L{l}.Wo"] = dense(A.o, (A.sv, DM))
    arrays[f"L{l}.W1"] = dense(M.w1, (DM, dff))
    arrays[f"L{l}.b1"] = np.array(M.b1, dtype=np.float64)
    arrays[f"L{l}.W2"] = dense(M.w2, (dff, DM))
    arrays[f"L{l}.b2"] = np.zeros(DM)
    layers.append({"heads": A.heads if A is not None else [], "d_ff": dff})

TOKENIZER = f'''"""Byte-level tokenizer: one token per UTF-8 byte of the text, then {WS} blank workspace tokens.

Fields: (byte value 0..255, or 256 for a blank token; position; slot: 0 for a text byte, 1 + j for workspace
token j). The suffix is the same for every text: the network writes its padding, its registers and its 64 hex
digits into these tokens. Nothing here depends on the content of the text beyond its bytes.
"""
NPOS = {NPOS}
WS = {WS}


def tokenize(text: str):
    b = text.encode("utf-8")
    if len(b) + WS > NPOS:
        raise ValueError(f"at most {{NPOS - WS}} bytes")
    return [(x, i, 0) for i, x in enumerate(b)] + [(256, len(b) + j, 1 + j) for j in range(WS)]
'''


def write():
    """Write weights.npz, network.json and tokenizer.py next to this file."""
    store, nonzero, total = {}, 0, 0
    for k, a in arrays.items():
        flat = a.reshape(-1)
        idx = np.flatnonzero(flat)
        store[k + ".shape"], store[k + ".idx"], store[k + ".val"] = np.array(a.shape), idx.astype(np.int64), flat[idx]
        nonzero, total = nonzero + len(idx), total + flat.size
    np.savez_compressed(os.path.join(HERE, "weights.npz"), **store)

    cfg = {"d_model": DM, "fields": ["byte (256 = blank)", "position", "slot (0 = text, 1 + j = workspace token j)"],
           "layers": layers, "loops": {"const": 0, "lin": 64, "div": 64, "log2": 0}, "alphabet": ALPHABET}
    with open(os.path.join(HERE, "network.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    with open(os.path.join(HERE, "tokenizer.py"), "w") as f:
        f.write(TOKENIZER)
    return total, nonzero


if __name__ == "__main__":
    total, nonzero = write()
    print(f"d_model {DM}; layers {[(len(L['heads']), L['d_ff']) for L in layers]}; "
          f"weights {total:,} ({nonzero:,} nonzero)")
