#!/usr/bin/env python3
"""Export a SHA-256 network (LoopedWSP runner format) to one self-contained ONNX file.

The ONNX graph does everything the runner and the network's tokenizer do, so a user needs only an ONNX runtime:

  input   message  uint8 [n]          the message bytes (any bytes; n <= 1,975 for the SHA-256 networks)
  output  digest   uint8 [64]         the emitted characters as ASCII codes (for SHA-256: 64 hex digits)
          logits   float [n + 73, A]  the readout at every position (A = alphabet size)
          loops    int64 []           R, the number of loops the graph ran

Inside the graph, exactly as in external/LoopedWSP/weights/more_networks/runner/looped.py and tokenizer.py:
  tokens   (byte, position, slot) for each message byte, then WS workspace tokens (256, n + j, 1 + j)
  h        E_byte[byte] + E_pos[position] + E_slot[slot]
  R        const + lin * ceil((n + WS) / div)                          (one ONNX Loop node, R iterations)
  layer    h += concat_heads(softmax((q / sqrt(dk)) k^T [causal mask]) v) W_o
           h += relu(h W1 + b1) W2 + b2
  readout  argmax over the alphabet (lowest index on ties); positions whose symbol is "" are dropped

Streaming networks (build_limbs.py --stream, e.g. sha256/limbs/k8_st; detected by their 5 token fields) get the
inputs of ../sha256/limbs/stream_tokenizer.py instead of 'message':
  state    uint8 [64]   ASCII codes of the chaining value's 64 hex digits (the IV for the first chunk)
  count    uint8 [16]   ASCII codes of the 16 hex digits of the message bits before the chunk
  chunk    uint8 [n]    the chunk's bytes
and 'digest' is the new chaining value, the next call's 'state' (onnx/stream_onnx.py runs the loop over chunks).

Precision: --dtype float64 (default) holds the same arithmetic as the runner's numpy backend. float32 is exact only
for the limb networks with K <= 8 (measured: precision ladder, experiment E); the original network and K = 32 fail
silently in float32. The query is scaled before the product, as in torch and in the audit (see README).

Weights: sparse initializers by default (the weights are > 99 % zeros; ONNX Runtime densifies them at load time).
--dense writes dense initializers for runtimes without sparse-initializer support (files are about 100x larger).

  python onnx/export_onnx.py --net sha256 --dtype float64 --out onnx/models/sha256_original_f64.onnx
"""
import argparse
import importlib.util
import json
import math
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper as H, numpy_helper as NH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "external", "LoopedWSP", "weights", "more_networks", "runner"))
import looped  # noqa: E402

OPSET = 17
IR_VERSION = 8          # readable by ONNX Runtime >= 1.10

# Written into every export (metadata and description); approved by the author on 2026-11-27.
AUTHOR = {"author": "Florian Fischer", "author_url": "https://fischerf.github.io/",
          "author_github": "https://github.com/fischerf/",
          "license": "All rights reserved; the license is still to be decided"}

# Networks known to give wrong digests in some runtimes; their exports carry this warning in the model itself.
_FRAGILE = ("FRAGILE, FOR RESEARCH ONLY: this network has no numerical headroom and gives wrong SHA-256 digests "
            "when a runtime changes the order of its additions (measured: ONNX Runtime with its default threading, "
            "8 of 119 messages wrong). Do not use it to compute hashes; use the K = 8 model. See onnx/README.md.")
_SMALL_K = ("FRAGILE, FOR RESEARCH ONLY: this network has little numerical headroom; it fails under a dense "
            "obfuscation and in float32 (K = 32 always, K = 16 depending on the backend), and it has not been tested in ONNX. Do not use it to compute hashes; use the K = 8 "
            "model. See onnx/README.md.")
FRAGILE = {"sha256": _FRAGILE, "sha256/limbs/k32": _SMALL_K, "sha256/limbs/k16": _SMALL_K}


class Graph:
    """A tiny builder: nodes, initializers and unique names."""

    def __init__(self, np_dtype, sparse):
        self.nodes, self.inits, self.sparse_inits = [], [], []
        self.np_dtype, self.sparse, self.n = np_dtype, sparse, 0

    def name(self, base):
        self.n += 1
        return f"{base}_{self.n}"

    def op(self, op_type, inputs, base=None, **attrs):
        out = self.name(base or op_type.lower())
        self.nodes.append(H.make_node(op_type, inputs, [out], name=out, **attrs))
        return out

    def const(self, name, arr, allow_sparse=False):
        arr = np.ascontiguousarray(arr)
        nz = np.count_nonzero(arr)
        if allow_sparse and self.sparse and arr.ndim >= 1 and nz < 0.25 * arr.size:
            flat = arr.reshape(-1)
            idx = np.flatnonzero(flat).astype(np.int64)
            values = NH.from_array(flat[idx], name)
            indices = NH.from_array(idx, name + ".indices")
            self.sparse_inits.append(H.make_sparse_tensor(values, indices, list(arr.shape)))
        else:
            self.inits.append(NH.from_array(arr, name))
        return name

    def w(self, name, arr):
        """A weight in the model's dtype (sparse if worthwhile)."""
        return self.const(name, np.asarray(arr, dtype=self.np_dtype), allow_sparse=True)


def check_tokenizer(net_dir, cfg):
    """The graph builds the tokens itself; make sure the network's own tokenizer is the one it re-implements."""
    spec = importlib.util.spec_from_file_location("net_tokenizer", os.path.join(net_dir, "tokenizer.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ws, npos = int(mod.WS), int(mod.NPOS)
    if len(cfg["fields"]) == 5:                # the streaming variant (build_limbs.py --stream)
        rng = np.random.default_rng(0)
        for L, bits in [(0, 0), (3, 0), (200, 0), (64, 512), (128, 1024), (0, 4096), (63, 2 ** 40)]:
            chunk = rng.integers(0, 256, L, dtype=np.uint8).tobytes()
            state = "".join(rng.choice(list("0123456789abcdef"), 64))
            count = f"{bits:016x}"
            want = [(x, i, 0, 0, 0) for i, x in enumerate(chunk)] + [
                (256, L + j, 1 + j, ord(state[j - 9]) if 9 <= j < 73 else 0, ord(count[j - 1]) if 1 <= j <= 16 else 0)
                for j in range(ws)]
            got = [tuple(t) for t in mod.tokens_from_bytes(state, count, chunk)]
            assert got == want, "stream tokenizer differs from the one the graph builds"
        assert ws == 73, "the graph places H on workspace tokens 9..72 and the count on 1..16"
        return ws, npos
    assert len(cfg["fields"]) == 3, "expected the fields (byte, position, slot)"
    for text in ["", "abc", "äöü €", "x" * 200]:
        b = text.encode("utf-8")
        want = [(x, i, 0) for i, x in enumerate(b)] + [(256, len(b) + j, 1 + j) for j in range(ws)]
        assert [tuple(t) for t in mod.tokenize(text)] == want, "tokenizer differs from the one the graph builds"
    return ws, npos


def build(net_dir, dtype, sparse):
    net = looped.load(net_dir)
    cfg = net["cfg"]
    ws, npos = check_tokenizer(net_dir, cfg)
    rule = cfg["loops"]
    assert rule.get("log2", 0) == 0, "loop rules with a log2 term are not supported"
    alphabet = cfg["alphabet"]
    assert all(len(s) <= 1 and (s == "" or ord(s) < 128) for s in alphabet), "alphabet must be '' or ASCII chars"
    assert len(net["emb"][1]) == npos

    npd = {"float64": np.float64, "float32": np.float32}[dtype]
    tpd = {"float64": TensorProto.DOUBLE, "float32": TensorProto.FLOAT}[dtype]
    g = Graph(npd, sparse)
    i64 = lambda name, v: g.const(name, np.asarray(v, dtype=np.int64))

    stream = len(cfg["fields"]) == 5
    msg = "chunk" if stream else "message"

    # ---------------------------------------------------------------- tokens (the network's tokenizer, in-graph)
    byte = g.op("Cast", [msg], "byte", to=TensorProto.INT64)
    n = g.op("Shape", [msg], "n")                                               # [1]
    N = g.op("Add", [n, i64("WS", [ws])], "N")                                  # [1]  tokens incl. workspace
    N0 = g.op("Squeeze", [N, i64("axis0", [0])], "N_scalar")
    tok_byte = g.op("Concat", [byte, i64("ws_byte", np.full(ws, 256))], "tok_byte", axis=0)
    tok_pos = g.op("Range", [i64("zero", 0), N0, i64("one", 1)], "tok_pos")
    zeros_n = g.op("ConstantOfShape", [n], "zeros_n", value=NH.from_array(np.zeros(1, np.int64)))
    tok_slot = g.op("Concat", [zeros_n, i64("ws_slot", np.arange(1, ws + 1))], "tok_slot", axis=0)

    # ---------------------------------------------------------------- embedding (summed in the runner's order)
    h = g.op("Gather", [g.w("emb.byte", net["emb"][0]), tok_byte], "emb_byte", axis=0)
    h = g.op("Add", [h, g.op("Gather", [g.w("emb.position", net["emb"][1]), tok_pos], "emb_pos", axis=0)], "h0")
    h = g.op("Add", [h, g.op("Gather", [g.w("emb.slot", net["emb"][2]), tok_slot], "emb_slot", axis=0)], "h0")
    if stream:
        # Fields 3 and 4 (stream_tokenizer.py): the ASCII codes of H's 64 hex digits on workspace tokens 9..72, those
        # of the count's 16 hex digits on workspace tokens 1..16, 0 on every other token.
        st = g.op("Cast", ["state"], "state_codes", to=TensorProto.INT64)
        ct = g.op("Cast", ["count"], "count_codes", to=TensorProto.INT64)
        tok_s = g.op("Concat", [zeros_n, i64("ws_zeros9", np.zeros(9)), st], "tok_state", axis=0)
        tok_c = g.op("Concat", [zeros_n, i64("ws_zeros1", np.zeros(1)), ct, i64("ws_zeros56", np.zeros(56))],
                     "tok_count", axis=0)
        h = g.op("Add", [h, g.op("Gather", [g.w("emb.state", net["emb"][3]), tok_s], "emb_state", axis=0)], "h0")
        h = g.op("Add", [h, g.op("Gather", [g.w("emb.count", net["emb"][4]), tok_c], "emb_count", axis=0)], "h0")

    # ---------------------------------------------------------------- loop count R
    div = int(rule["div"])
    blocks = g.op("Div", [g.op("Add", [N, i64("div_minus_1", [div - 1])]), i64("div", [div])], "ceil_N_div")
    R = g.op("Add", [g.op("Mul", [blocks, i64("lin", [int(rule["lin"])])]), i64("const", [int(rule["const"])])])
    R = g.op("Squeeze", [R, "axis0"], "loops_scalar")

    # ---------------------------------------------------------------- causal mask (outer scope, used in the loop)
    any_causal = any(hd["mask"] == "causal" for L in cfg["layers"] for hd in L["heads"])
    if any_causal:
        row = g.op("Unsqueeze", [tok_pos, i64("axis1", [1])], "row")
        col = g.op("Unsqueeze", [tok_pos, "axis0"], "col")
        future = g.op("Less", [row, col], "future")                             # key index > query index
        neg_inf = g.const("neg_inf", np.asarray(-np.inf, dtype=npd))

    # ---------------------------------------------------------------- loop body: the shared block of layers
    outer_nodes = g.nodes
    g.nodes = []
    hb = "h_in"
    for l, (L, W) in enumerate(zip(cfg["layers"], net["layers"])):
        if L["heads"]:
            outs, q0, v0 = [], 0, 0
            for j, hd in enumerate(L["heads"]):
                dk, dv = hd["dk"], hd["dv"]
                assert dk > 0 and dv > 0
                p = f"L{l}.h{j}"
                q = g.op("MatMul", [hb, g.w(p + ".Wq", W["Wq"][:, q0:q0 + dk])], p + ".q")
                q = g.op("Div", [q, g.const(p + ".sqrt_dk", np.asarray(math.sqrt(dk), dtype=npd))], p + ".q_scaled")
                k = g.op("MatMul", [hb, g.w(p + ".Wk", W["Wk"][:, q0:q0 + dk])], p + ".k")
                v = g.op("MatMul", [hb, g.w(p + ".Wv", W["Wv"][:, v0:v0 + dv])], p + ".v")
                # q k^T as Gemm(transB=1), not Transpose + MatMul: ONNX Runtime 1.24 fuses the latter into
                # FusedMatMul, which has no float64 kernel there, and then refuses to load the model.
                s = g.op("Gemm", [q, k], p + ".scores", transB=1)
                if hd["mask"] == "causal":
                    s = g.op("Where", [future, neg_inf, s], p + ".masked")
                else:
                    assert hd["mask"] == "none"
                a = g.op("Softmax", [s], p + ".softmax", axis=-1)
                outs.append(g.op("MatMul", [a, v], p + ".out"))
                q0, v0 = q0 + dk, v0 + dv
            cat = outs[0] if len(outs) == 1 else g.op("Concat", outs, f"L{l}.heads", axis=1)
            hb = g.op("Add", [hb, g.op("MatMul", [cat, g.w(f"L{l}.Wo", W["Wo"])], f"L{l}.attn")], f"L{l}.h_attn")
        pre = g.op("Add", [g.op("MatMul", [hb, g.w(f"L{l}.W1", W["W1"])]), g.w(f"L{l}.b1", W["b1"])], f"L{l}.pre")
        mlp = g.op("MatMul", [g.op("Relu", [pre], f"L{l}.relu"), g.w(f"L{l}.W2", W["W2"])], f"L{l}.mlp")
        hb = g.op("Add", [g.op("Add", [hb, mlp]), g.w(f"L{l}.b2", W["b2"])], f"L{l}.h_mlp")    # (h + mlp) + b2
    body_nodes = g.nodes + [H.make_node("Identity", ["cond_in"], ["cond_out"], name="cond_identity"),
                            H.make_node("Identity", [hb], ["h_out"], name="h_identity")]
    body = H.make_graph(
        body_nodes, "shared_block",
        [H.make_tensor_value_info("iter", TensorProto.INT64, []),
         H.make_tensor_value_info("cond_in", TensorProto.BOOL, []),
         H.make_tensor_value_info("h_in", tpd, ["N", cfg["d_model"]])],
        [H.make_tensor_value_info("cond_out", TensorProto.BOOL, []),
         H.make_tensor_value_info("h_out", tpd, ["N", cfg["d_model"]])])
    g.nodes = outer_nodes
    g.nodes.append(H.make_node("Loop", [R, "", h], ["h_final"], name="loop", body=body))

    # ---------------------------------------------------------------- readout "emit"
    logits = g.op("Add", [g.op("MatMul", ["h_final", g.w("out.W", net["W_out"])]), g.w("out.b", net["b_out"])])
    g.nodes.append(H.make_node("Identity", [logits], ["logits"], name="logits_out"))
    sym = g.op("ArgMax", ["logits"], "symbol", axis=1, keepdims=0, select_last_index=0)
    codes = np.asarray([ord(s) if s else 0 for s in alphabet], dtype=np.uint8)
    chars = g.op("Gather", [g.const("alphabet_ascii", codes), sym], "chars", axis=0)
    keep = g.op("Gather", [g.const("alphabet_nonempty", np.asarray([s != "" for s in alphabet])), sym], "keep",
                axis=0)
    g.nodes.append(H.make_node("Compress", [chars, keep], ["digest"], name="digest_out"))
    g.nodes.append(H.make_node("Identity", [R], ["loops"], name="loops_out"))

    inputs = [H.make_tensor_value_info(msg, TensorProto.UINT8, ["n"])]
    if stream:
        inputs = [H.make_tensor_value_info("state", TensorProto.UINT8, [64]),
                  H.make_tensor_value_info("count", TensorProto.UINT8, [16])] + inputs
    graph = H.make_graph(
        g.nodes, "looped_transformer",
        inputs,
        [H.make_tensor_value_info("digest", TensorProto.UINT8, ["d"]),
         H.make_tensor_value_info("logits", tpd, ["N", len(alphabet)]),
         H.make_tensor_value_info("loops", TensorProto.INT64, [])],
        initializer=g.inits, sparse_initializer=g.sparse_inits)
    model = H.make_model(graph, opset_imports=[H.make_opsetid("", OPSET)], producer_name="looped-sha256-transformer export_onnx.py")
    model.ir_version = IR_VERSION
    rel = os.path.relpath(net_dir, ROOT).replace("\\", "/")
    model.doc_string = ("Looped transformer with weights written by formula (no training). Input: message bytes "
                        f"(uint8, at most {npos - ws}). Output 'digest': ASCII codes of the emitted string.")
    if stream:
        model.doc_string = (
            "Looped transformer with weights written by formula (no training); streaming SHA-256, one call per chunk. "
            "Inputs: 'state' = ASCII codes of the chaining value's 64 lowercase hex digits (the SHA-256 IV "
            "6a09e667...5be0cd19 for the first chunk); 'count' = ASCII codes of 16 lowercase hex digits, the number "
            "of message bits before the chunk (a multiple of 512); 'chunk' = the chunk's bytes. A chunk of a positive "
            "multiple of 64 bytes (at most 30 blocks) is an update; any other chunk is the last one (after the first "
            "chunk shorter than 64 bytes; a message whose length is a multiple of 64 ends with an empty chunk). "
            "Output 'digest': the new chaining value as 64 ASCII hex digits, the next call's 'state'; after the last "
            "chunk, the SHA-256 digest of the whole message. The caller must keep to these rules; the graph does "
            "not check them.")
    meta = {"network": rel, "dtype": dtype,
            "max_message_bytes": str(npos - ws), "workspace_tokens": str(ws), "loops_rule": json.dumps(rule),
            **({"mode": "stream", "max_chunk_bytes": str(npos - ws), "max_update_blocks": str((npos - ws) // 64)}
               if stream else {}),
            "alphabet": json.dumps(alphabet), "d_model": str(cfg["d_model"]), "layers": str(len(cfg["layers"])),
            "weights": "sparse" if sparse else "dense", **AUTHOR}
    if stream:                                 # the limit is per chunk, not per message
        del meta["max_message_bytes"]
    model.doc_string += f" Author: {AUTHOR['author']} ({AUTHOR['author_url']}). {AUTHOR['license']}."
    if rel in FRAGILE:                         # the warning travels with the file (metadata, Netron's description)
        meta["warning"] = FRAGILE[rel]
        model.doc_string = "WARNING: " + FRAGILE[rel] + " " + model.doc_string
    onnx.helper.set_model_props(model, meta)
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", required=True, help="network folder, e.g. sha256 or sha256/limbs/k8")
    ap.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    ap.add_argument("--dense", action="store_true", help="dense initializers instead of sparse ones")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model = build(os.path.abspath(a.net), a.dtype, sparse=not a.dense)
    # ONNX's shape inference types sparse initializers as sparse tensors and then rejects them as Gather/MatMul
    # inputs; ONNX Runtime densifies them at load time. So the full check (with shape inference) runs on dense files.
    onnx.checker.check_model(model, full_check=a.dense)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    onnx.save(model, a.out)
    print(f"{a.out}: {os.path.getsize(a.out):,} bytes ({a.dtype}, {'dense' if a.dense else 'sparse'} weights)")


if __name__ == "__main__":
    main()
