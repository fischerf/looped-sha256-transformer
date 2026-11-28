# The SHA-256 transformer as an ONNX model

Author: [Florian Fischer](https://fischerf.github.io/) ([GitHub](https://github.com/fischerf/)). All rights reserved; the license is still
to be decided (see `NOTICE`).

A network is exported to **one self-contained ONNX file** of only 315–437 kB. The file holds the weights, the
tokenizer, the loop and the readout, so any ONNX runtime can run it: message bytes in, SHA-256 hex digest out. No
code from this repository is needed to use it; ONNX Runtime exists for Python, C, C++, C#, Java, JavaScript (Node.js
and the browser), Rust and others.

The models to use are in [`models/`](models/):

| File | Network | Precision | Size | Status |
|---|---|---|---|---|
| [`models/sha256_k8_f64.onnx`](models/) | limb network K = 8 | float64 | 413,590 bytes | **recommended**: correct in every runtime and setting tested |
| [`models/sha256_k8_f32.onnx`](models/) | limb network K = 8 | float32 | 315,267 bytes | correct in every runtime and setting tested (CPU only); also runs where float64 kernels are missing, but see the warning on long messages below |
| [`models/sha256_k8_stream_f64.onnx`](models/) | streaming variant of K = 8 (`k8_st`), one call per chunk | float64 | 437,274 bytes | messages longer than one call, chunk by chunk; see [Streaming](#streaming-long-messages-chunk-by-chunk) |
| [`models/sha256_k8_stream_f32.onnx`](models/) | streaming variant of K = 8 (`k8_st`), one call per chunk | float32 | 334,955 bytes | messages longer than one call, chunk by chunk; see [Streaming](#streaming-long-messages-chunk-by-chunk) |

> **Not for use:** [`research_only/sha256_original_f64_FRAGILE_not_for_use.onnx`](research_only/) is the original
> network, exported only so that the finding below can be reproduced. It gives **wrong digests** in ONNX Runtime with
> its default threading (8 of 119 test messages), and on all 17 test messages in onnxruntime-node with default
> options. The file says so itself, in its metadata (`warning`) and in its
> description. See [`research_only/README.md`](research_only/README.md).

## Use

```python
import numpy as np, onnxruntime as ort
session = ort.InferenceSession("onnx/models/sha256_k8_f64.onnx")
digest, logits, loops = session.run(None, {"message": np.frombuffer(b"abc", dtype=np.uint8)})
print(bytes(digest).decode())     # ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
```

```bash
python onnx/example.py "abc"                                            # Python: numpy + onnxruntime
cd onnx/examples/node && npm install && node index.mjs "abc"            # JavaScript: onnxruntime-node
```

**Interface**

| Name | Type | Meaning |
|---|---|---|
| input `message` | uint8 [n] | the message bytes, any bytes; n ≤ 1,975 (31 SHA-256 blocks) |
| output `digest` | uint8 [64] | the 64 hex digits the network writes, as ASCII codes |
| output `logits` | float [n + 73, 17] | the readout at every position (alphabet: "", 0–9, a–f) |
| output `loops` | int64 [] | R, the number of times the shared block ran: 64 · ⌈(n + 73) / 64⌉ |

The model metadata (`custom_metadata_map`) names the network, the precision, the loop rule, the alphabet, the
maximal message length, the author (`author`, `author_url`, `author_github`) and the license status (`license`). The
description (`doc_string`) ends with the author and the license as well. The author fields were added after the
measurements below; the graphs are byte-identical to the measured ones (checked), only the metadata and the
description changed. Longer messages are rejected by the runtime (the position lookup has 2,048 entries).

## Streaming: long messages, chunk by chunk

The streaming models hash a message chunk by chunk, one model call per chunk, so the message no longer has to fit
into one call and the file never has to be in memory as a whole. Each call gets the chaining value and returns the
next one; the network is `sha256/limbs/k8_st` ([`../sha256/limbs/README.md`](../sha256/limbs/README.md#streaming-variant---stream-folder-k8_st)).

```bash
python onnx/stream_onnx.py big_file.bin                         # prints the SHA-256 of the file (2 blocks per call)
python onnx/stream_onnx.py --test 0,64,1000,5000 --blocks 1 8    # random messages against hashlib
```

| Name | Type | Meaning |
|---|---|---|
| input `state` | uint8 [64] | the chaining value as 64 lowercase hex digits (ASCII codes); for the first chunk the SHA-256 initial value `6a09e667bb67ae853c6ef372a54ff53a510e527f9b05688c1f83d9ab5be0cd19` |
| input `count` | uint8 [16] | the number of message bits before this chunk as 16 lowercase hex digits (ASCII codes); a multiple of 512 |
| input `chunk` | uint8 [n] | the chunk's bytes: a positive multiple of 64 bytes (at most 1,920, 30 blocks) is an update; anything else is the last chunk (after the first chunk 0 to 63 bytes; a message whose length is a multiple of 64 ends with an empty chunk) |
| output `digest` | uint8 [64] | the new chaining value as 64 hex digits, the next call's `state`; after the last chunk, the SHA-256 digest |
| outputs `logits`, `loops` | | as above |

The loop around the model ([`stream_onnx.py`](stream_onnx.py)) does no SHA-256 arithmetic: it reads
the next chunk, passes the model's output back in as `state` and counts the bits. Reading the hex digits, the length
field, the padding, the decision between update and last chunk, and the compression all happen in the model. The
graph does not check the rules for `count` and `chunk`; a caller that breaks them gets a wrong digest. The metadata
carries `mode: stream`, `max_chunk_bytes` and `max_update_blocks`.

**Measured** (ONNX Runtime 1.32.0 for Python, CPU, default threads; random messages
`numpy.random.default_rng([20261128, L, 0])`, the same bytes as in `sha256/experiments/stream/`; every digest compared
with `hashlib`; [`results/stream/`](results/stream/), script `run_stream_onnx_tests.cmd`):

| Model | Messages | Blocks per update call | Correct |
|---|---|---|---|
| stream, float32 | 20 lengths from 0 to 10,000 bytes (every padding boundary around 55, 56, 63, 64, 119, 120, 127, 128, 191 and 192 bytes; 1,000, 1,694, 1,975, 2,000, 5,000, 10,000) | 1 and 2 | **40/40** |
| stream, float32 | 2,000 bytes | 30 (the maximum) | **1/1** |
| stream, float32 | 100,000 bytes (782 calls) | 2 | **1/1** |
| stream, float64 | 16 lengths from 0 to 1,975 bytes (the same boundaries; 1,000, 1,975) | 2 | **16/16** |

So 58 of 58 streamed messages are correct, among them 1,694 and 1,975 bytes, where the one-call K = 8 network fails
in PyTorch's fused float32 attention (on ONNX Runtime's CPU path the one-call float32 file was correct at 1,975 bytes
as well; see the warning below). Only the CPU was tested, not GPU execution providers.

**Speed: use small chunks.** One call costs R loops over n + 73 tokens, and attention grows with the square of the
tokens, so large chunks are slow. Median time per update call in float32: 1.9 s for 1 block (R = 192), 3.2 s for
2 blocks (R = 256), 651 s for 30 blocks (R = 2,048). Per byte that is 30 ms with 1 block, 25–26 ms with 2 blocks
(100,000 bytes in 2,534 s) and 327 ms with 30 blocks (2,000 bytes in 654 s). float64 with 2 blocks: 79 ms per byte
(1,975 bytes in 157 s). `stream_onnx.py` therefore uses 2 blocks per call by default, the fastest of the settings
measured here. This is a demonstration of a transformer computing SHA-256, not a fast hash.

## What the graph contains

The same arithmetic as LoopedWSP's generic runner (`external/LoopedWSP/weights/more_networks/runner/looped.py`) and
the network's own `tokenizer.py`, written as ONNX operators (opset 17, IR version 8):

1. **Tokens:** one token per message byte, (byte, position, 0), then 73 workspace tokens (256, n + j, 1 + j).
2. **Embedding:** the sum of three table lookups (`Gather`).
3. **Loop:** one ONNX `Loop` node runs the shared block R times. Each layer is softmax attention per head
   (`(q / √dk) kᵀ`, a causal mask where the head has one) followed by a ReLU MLP, both added to the residual stream.
   There is no normalisation.
4. **Readout:** the argmax over the 17-symbol alphabet at every position (lowest index on ties); positions that write
   the empty symbol are dropped (`Compress`).

The weights are stored as sparse initializers (more than 99 % of them are zero); ONNX Runtime makes them dense when it
loads the model. `export_onnx.py --dense` writes dense weights for runtimes without sparse-initializer support (about
7–15 MB per file); on `abc` the dense and the sparse file give bit-identical logits.

## Which precision?

**float64 is not the whole answer; the network is.**
- The original network needs float64 *and* the exact order of its additions: its paired step units cancel
  pre-activations of up to about 10¹¹, so a single rounding step can flip a bit (paper, Section 5). A runtime may
  legally reorder or fuse operations, and then the digest is wrong even in float64.
- The limb network K = 8 has headroom: it is exact in float32 and survives reordering and dense obfuscation (paper,
  Section 6). In float64 it has even more headroom.

So the recommended file is K = 8 in float64; K = 8 in float32 is the choice for runtimes or devices without float64
kernels (many GPU execution providers, WebGPU).

> **Warning, float32 on long messages.** In PyTorch with the runner's fused float32 GPU attention, K = 8 is wrong on
> every random message tested from 1,694 bytes on (13 of 13; correct on all 32 up to 1,600 bytes; paper, Section 6).
> The cause is the quadratic position lookup, whose scores reach 2.5·10⁸ with a gap of 60. This ONNX file was
> correct at 1,975 bytes on ONNX Runtime's CPU path, but GPU execution providers were not tested: there, check long
> messages yourself. The binary-lookup variant `sha256/limbs/k8_bp` fixes it in PyTorch; it has not been exported. Neither 16-bit format works for K = 8 (precision ladder). The
binary-position variants with K ≤ 4 (`sha256/limbs/k*_bp`) are exact in float16 in torch; they have not been
exported to ONNX.

## Measured

`check_onnx.py` (ONNX Runtime 1.32.0 for Python, CPU, default settings) runs every model on a fixed suite (17
messages: empty, `abc`, UTF-8 text, every padding boundary around 55, 56, 64, 119 and 120 bytes), 100 random byte
messages of random length up to 300 bytes (seed 0) and two random messages of 600 and 1,975 bytes, and compares each
digest with `hashlib`. On the fixed suite it also compares the logits with the runner's numpy backend in the same
precision.

| Model | Correct | Fixed suite | 100 random (≤ 300 B) | 600 B, 1,975 B | Logits against the runner (fixed suite) |
|---|---|---|---|---|---|
| K = 8, float64 | **119/119** | 17/17 | 100/100 | 2/2 | identical (largest difference 0) |
| K = 8, float32 | **119/119** | 17/17 | 100/100 | 2/2 | largest difference 1.7·10⁻³³ (`numpy32`) |
| original, float64 | **111/119** | 16/17 | 93/100 | 2/2 | up to 8 on the wrong message |

**The original network fails on 8 messages, and the failure is deterministic.** (These runs used the file under its
first name, `models/sha256_original_f64.onnx`. It was then moved to `research_only/` and re-exported with the
warning; its graph is byte-identical, only the metadata and the description differ. The renamed file gives the same
result on the fixed suite: 16/17 with the same failing message, 17/17 with 1 thread;
`log_fragile_original_suite*.txt`.)
- All 8 are two-block messages of 56 to 85 bytes (R = 192): 8 of the 23 two-block messages tested (6 in the suite,
  17 random). Every one-block message and every message of three or more blocks was correct, including 600 and
  1,975 bytes.
- A second run gave exactly the same 8 failures (`log_sha256_original_f64_repeat.txt`, 109/117 without the two long
  messages).
- With one intra-op thread all 117 are correct (`log_sha256_original_f64_threads1.txt`). So the thread count
  decides; most likely through how ONNX Runtime splits the matrix products across threads, which changes the order
  of the additions. float64 alone does not save the original network.

`runtime_matrix.py` and `examples/node/runtime_matrix.mjs` run the fixed suite at all four graph-optimization levels
(all, extended, basic, disabled), each with all threads and with 1 thread:

| Runtime | K = 8 float64 | K = 8 float32 | original float64 |
|---|---|---|---|
| onnxruntime 1.24.1 (Python) | 17/17 in all 8 cells | 17/17 in all 8 cells | 16/17 with all threads (every level), 17/17 with 1 thread |
| onnxruntime 1.32.0 (Python) | 17/17 in all 8 cells | 17/17 in all 8 cells | 16/17 with all threads (every level), 17/17 with 1 thread |
| onnxruntime-node 1.31.1 | 17/17 in all 8 cells and with default options | 17/17 in all 8 cells and with default options | **0/17** at "all" and "extended" (both thread settings) and with default options; at "basic" and "disabled" 16/17 with all threads, 17/17 with 1 thread |

- **"Default options"** is a session created without any options, as most users create it
  (`runtime_matrix.mjs --defaults`, `log_runtime_matrix_node_ort1.31.1_defaults.txt`). In Node.js that is the level
  "all", so the original network gets all 17 messages wrong there.
- **Why Node.js differs** (`fusion_probe.py`, `log_fusion_probe.txt`; 1 thread, no further optimization, Python
  runtime 1.32.0): at "extended", onnxruntime-node fuses each query product and its division by √dk into one
  `FusedMatMul` (19 times); the Python runtime 1.32.0 keeps them apart in float64. Node's optimized graph, run in
  Python, also gets 0/17, so the cause is the fused operator, not Node.js itself. Replacing the division by a
  multiplication with 1/√dk alone keeps 17/17, so the difference lies in how the fused kernel computes the scaled
  product, not in the reciprocal.
- **An export detail found on the way:** the first export wrote q kᵀ as `Transpose` + `MatMul`. onnxruntime 1.24.1
  fuses that into `FusedMatMul`, which has no float64 kernel there, and refused to load the float64 models at the
  levels "all" and "extended". The exporter now writes `Gemm` with `transB = 1`; all results above are for this
  version.

## Files

| File | What |
|---|---|
| `export_onnx.py` | the exporter: `--net <network folder> --dtype float64|float32 [--dense] --out <file>` |
| `check_onnx.py` | correctness against hashlib, and logits against the runner |
| `runtime_matrix.py`, `examples/node/runtime_matrix.mjs` | correctness at every optimization level and thread setting |
| `fusion_probe.py`, `examples/node/save_optimized.mjs` | why the original fails in onnxruntime-node |
| `example.py`, `examples/node/index.mjs` | minimal use from Python and from Node.js |
| `stream_onnx.py` | the host loop for the streaming models: hash a file chunk by chunk, or `--test` random messages |
| `models/` | the exported models to use |
| `research_only/` | the fragile original network, only to reproduce the finding |
| `results/` | JSON results and logs of the runs above |

Rebuild the models (needs `onnx` and `numpy`; the export is deterministic, so the files match
`evidence/SHA256SUMS`):

```bash
python onnx/export_onnx.py --net sha256/limbs/k8 --dtype float64 --out onnx/models/sha256_k8_f64.onnx
python onnx/export_onnx.py --net sha256/limbs/k8 --dtype float32 --out onnx/models/sha256_k8_f32.onnx
python onnx/export_onnx.py --net sha256/limbs/k8_st --dtype float64 --out onnx/models/sha256_k8_stream_f64.onnx
python onnx/export_onnx.py --net sha256/limbs/k8_st --dtype float32 --out onnx/models/sha256_k8_stream_f32.onnx
python onnx/export_onnx.py --net sha256          --dtype float64 \
       --out onnx/research_only/sha256_original_f64_FRAGILE_not_for_use.onnx
```

The exporter writes the warning into every export of the original network and of K = 32 and K = 16.

The measurements used a separate virtual environment with `onnx` 1.23.2, `onnxruntime` 1.32.0 and numpy 2.5.5
(because the default environment's protobuf is too old for `onnx`), plus the default environment's `onnxruntime`
1.24.1 and `onnxruntime-node` 1.31.1 for the runtime matrix.
