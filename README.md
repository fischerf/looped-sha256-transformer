# A looped transformer that computes SHA-256

A transformer whose weights are **written by formula, not trained**, computes SHA-256 bit-exactly.

- **What it is.** One block of 4 standard transformer layers (softmax attention and ReLU MLPs) is applied again and
  again. Each pass is one SHA-256 compression round.
- **What it does.** The network pads the message itself, handles messages of up to 1,975 bytes in one call (31
  blocks; tested on one random message of every length from 0 to 1,975 bytes, all 1,976 correct in float64) and
  writes the 64 hex digits of the digest.
- **Longer messages.** A streaming variant hashes a message chunk by chunk: its output, the chaining value as 64 hex
  digits, is the start of its next input. Tested up to 100,000 bytes ([below](#longer-messages-a-streaming-variant)).
- **How it runs.** It needs no special operators: it runs on a generic transformer runtime with numpy or PyTorch, on
  a CPU and on NVIDIA and AMD GPUs.
- **How it is checked.** Every answer is compared with Python's `hashlib`.

The example runs the K = 8 variant of the network (10 layers per loop instead of 4), which is the robust one; both
variants are described below.

```text
$ python -I external/LoopedWSP/weights/more_networks/runner/looped.py sha256/limbs/k8 sha256/example_input.txt
{"n_chars": 10, "n_tokens": 83, "R": 128, "flops": 20307934447, "backend": "numpy"}
2d2da19605a34e037dbe82173f98a992a530a5fdd53dad882f570d4ba204ef30
$ python -c "import hashlib; print(hashlib.sha256(open('sha256/example_input.txt','rb').read()).hexdigest())"
2d2da19605a34e037dbe82173f98a992a530a5fdd53dad882f570d4ba204ef30
```

*Research in progress, not peer-reviewed. All measurements come from one machine, and sample sizes are stated with
each result.*

**Author:** [Florian Fischer](https://fischerf.github.io/) ([GitHub](https://github.com/fischerf/))

## How it works, in one picture

```mermaid
flowchart TB
    IN["Text: 'abc'"] --> TOK["Tokenizer: one token per byte + 73 workspace tokens"]
    TOK --> EMB["Embedding"]
    EMB --> BLOCK
    subgraph BLOCK["One block of 4 layers: the same weights in every loop"]
        direction LR
        L0["Layer 0 · gather<br/>12 heads rotate words<br/>across 32 bit lanes<br/>MLP: Σ0, Σ1, σ0, σ1, Ch, Maj"]
        L1["Layer 1 · add mod 2³²<br/>one head weighs<br/>lane j by 2^j<br/>MLP extracts the sum bits"]
        L2["Layer 2 · H ← a…h<br/>at the end of<br/>each block"]
        L3["Layer 3 · write<br/>64 hex digits"]
        L0 --> L1 --> L2 --> L3
        L3 -- "next round" --> L0
    end
    BLOCK -- "after R = 64 · (blocks + 1) loops" --> OUT["Readout: ba7816bf…f20015ad"]
    OUT --> OK(["✓ equal to hashlib.sha256('abc'), bit for bit"])
```

One loop is one SHA-256 compression round. The network pads the message, runs 64 rounds per block, adds the
result into H at the end of each block, and writes the digest, all inside the same four layers.

## Why SHA-256

SHA-256 is about the least forgiving program you can ask a network to run. Every one of its 64 rounds mixes 32-bit
additions, rotations and bitwise logic, and a single wrong bit anywhere changes the whole digest. A network that
gets the digest right has computed every step exactly, with no approximation. And anyone can check the answer in a
microsecond.

It is not fast: about a million times slower than `hashlib`. Speed is not the point. The point is that a standard
transformer can be *programmed* to be an exact digital computer. Nor is it an attack on SHA-256: it computes the
hash and offers no shortcut for inverting it.

## What is in the network

| | Original ([`sha256/`](sha256/)) | Limb variant K = 8 ([`sha256/limbs/`](sha256/limbs/)) |
|---|---|---|
| Layers per loop | 4 | 10 |
| Loops | 64 · (blocks + 1) | 64 · (blocks + 1) |
| d_model | 353 | 369 |
| Nonzero weights | 22,079 | 24,286 |
| Exact in | float64 | float64 and float32 (with fused GPU attention only up to 1,665 bytes) |

- **Bit lanes.** Each 32-bit word lives in 32 "bit lanes", workspace tokens in which lane i holds bit i of every
  word.
- **Rotations** are attention heads that move data between lanes.
- **Additions** are an attention head that forms a weighted sum, followed by an MLP that extracts the sum bits.
- **The limb variants** split each 32-bit addition into K-bit pieces with an explicit carry.
- **Documentation.** Every head, unit and residual dimension has a documented role; the limb networks name every
  dimension in `dims.json`.

## Going deeper: how exact, and how robust? (for experts)

"Exact" turns out to have a price, and the network makes it measurable: any internal error shows up in the digest.

Four words used below:

| Word | Meaning |
|---|---|
| lane | one of 32 workspace tokens; lane i holds bit i of every 32-bit word |
| limb | a group of K neighbouring lanes that is added in one step, with a carry to the next limb |
| step unit | a pair of ReLU units that turns a sum into one exact bit (a step function) |
| fused attention | the GPU's single built-in attention operation, which computes in its own order |

### The straightforward network is exact, but fragile

- It is exact in float64 on four runtimes (numpy, torch on the CPU, CUDA and ROCm).
- It fails silently in float32, from the first round on: every bit is still exactly 0 or 1, but wrong.
- One rounding step in a single weight can break it: 54 of 100 weights of its step units do.
- It breaks when its MLP units are merely reordered.

The reason is the addition. Layer 1 adds up to eight 32-bit words in one step, so the network must tell apart sums
near 2³⁵ at a resolution of 1. The units that extract the bits reach pre-activations of about 10¹¹ and only cancel
exactly when float64 sums them in one particular order.

### The limb width K is a dial for robustness

```mermaid
flowchart LR
    subgraph ORIG["Original, K = 32: one big step"]
        direction TB
        O1["up to 8 operands × 32 bits"] --> O2["one weighted sum<br/>values up to ~2³⁵"] --> O3["step units with pre-activations ~10¹¹<br/>exact only in float64, in one summation order"]
    end
    subgraph LIMB["Limbs, K = 8: four small steps"]
        direction TB
        K0["limb 0 · bits 0–7"] -- "carry" --> K1["limb 1 · bits 8–15"] -- "carry" --> K2["limb 2 · bits 16–23"] -- "carry" --> K3["limb 3 · bits 24–31"]
    end
    ORIG -- "same function,<br/>more layers" --> LIMB
```

Splitting every 32-bit addition into limbs of K bits, with an explicit carry between them, keeps every value small.
The price is depth: 2 · (32 / K) + 2 layers per loop.

The table gives, for each network, the largest noise it tolerates and three tests that need no noise. Noise levels
go up in steps of ten from 10⁻¹⁶, the rounding level of float64. Each level was run on 4 texts × 3 seeds and counts
as passed only if all 12 runs give the right digest.

| Network | Activation noise | Weight noise | Exact reordering | Dense orthogonal obfuscation | float32 |
|---|---|---|---|---|---|
| original | 10⁻¹⁴ | < 10⁻¹⁶ | ✗ breaks | ✗ breaks | ✗ breaks |
| K = 32 | 10⁻¹⁵ | < 10⁻¹⁶ | ✓ exact | ✗ breaks | ✗ breaks |
| K = 16 | 10⁻¹⁰ | 10⁻¹⁵ | ✓ exact | ✗ breaks | ✗ breaks (marginal) |
| K = 8 | 10⁻⁸ | 10⁻¹⁰ | ✓ exact | ✓ exact | ✓ exact |
| K = 4 | 10⁻⁷ | 10⁻⁸ | ✓ exact | ✓ exact | ✓ exact |
| K = 2 | 10⁻⁷ | 10⁻⁶ | ✓ exact | ✓ exact | ✓ exact |
| K = 1 | 10⁻⁷ | 10⁻⁶ | ✓ exact | ✓ exact | ✓ exact |

What the table shows:

- **K = 8 is the turning point.** From there on the network survives a dense random rotation of its residual
  stream, which turns every weight matrix fully dense, and it is exact in float32.
- **But not with fused GPU attention on long messages.** With the runner's `torch32` backend (float32, fused
  attention) on the RTX 3060, K = 8 was correct on all 97 random messages of 0 to 1,665 bytes and wrong on all 41
  of 1,666 to 1,975 bytes (`sha256/experiments/random_messages/`). The cause, measured: the head that fetches the
  message bytes looks them up with scores of up to 2.5·10⁸ and a gap of 60, and float32 spaces such numbers 16
  apart. Computing only that head in float64 fixes it, and so does the binary position lookup below (21 of 21
  messages of 0 to 1,975 bytes, 9 of them from 1,694 bytes on). The boundary is sharp: one message for every length
  from 1,601 to 1,693 bytes gives correct digests up to 1,665 bytes and wrong ones from 1,666 bytes on.
  In float64 (the runner's `torch64`, RX 7900 XTX), K = 8 and K = 8 with binary lookup were each correct on a sample
  of 13 random messages of 0 to 1,975 bytes, including the messages of 1,694, 1,800 and 1,975 bytes that fail in
  fused float32.
- **K = 16 is marginal in float32.** The column uses the runner's float32 backend, which is wrong on all 4 texts.
  A forward pass that differs only in where it scales the attention scores by 1/√dk is correct on all 4 (paper,
  section "The limb dial").
- **Both tolerances level off:** activation noise at 10⁻⁷ from K = 4 on, weight noise at 10⁻⁶ from K = 2 on. More
  depth stops paying there.

Why the activation-noise tolerance levels off:

1. **Negative leftovers pile up.** The network clears its sum and carry dimensions with one ReLU unit, which removes
   positive leftovers but not negative ones. Noise on those 27 dimensions alone breaks K = 1; noise on all other 426
   dimensions does not.
2. **A two-sided clear fixes that** (`build_limbs.py --two-sided`) and gains one decade: activation noise 10⁻⁶ for
   K = 2 and 1, weight noise 10⁻⁹ and 10⁻⁷ for K = 8 and 4.
3. **Then a second limit takes over.** The constant indicator dimensions, and to a lesser degree the round counter,
   are never re-quantised, so noise adds up in them (measured at K = 2).
4. **Re-quantising them gains one more decade** (`build_limbs.py --two-sided --requant`, folders `k<K>_ts_rq/`):
   ReLU units snap these dimensions back to exactly 0 or 1 once per loop, the error-correction step of Giannou et
   al. Activation noise 10⁻⁷ / 10⁻⁶ / 10⁻⁵ for K = 8 / 4 / 2; at K = 1 still 10⁻⁶, but 11 of 12 runs correct at
   10⁻⁵ (none before). Weight-noise tolerance does not change. All four are correct on 7 texts in float64 and
   float32 and stay exact under reordering, dense obfuscation and float32.

### Lower precision: why 16 bits fail as built, and the fix

Correct digests out of 4 texts per cell, with every weight, activation and score in one format (torch on the CPU; a
second set of 4 short texts, up to 56 bytes):

| Network | float64 | float32 | float16 | bfloat16 |
|---|---|---|---|---|
| original, K = 32 | ✓ 4/4 | ✗ 0/4 | ✗ 0/4 | ✗ 0/4 |
| K = 16 | ✓ 4/4 | ✗ 3/4 | ✗ 0/4 | ✗ 0/4 |
| K = 8, 4, 2 | ✓ 4/4 | ✓ 4/4 | ✗ 0/4 | ✗ 0/4 |
| K = 1 | ✓ 4/4 | ✓ 4/4 | ✗ 0/4 | ✗ 1/4 |

Two components are responsible, found by running single sublayers in 16 bits and the rest in float64:

- **The position lookup** that fetches the message. Its attention scores grow with the square of the position (8 · 10⁵
  already for `abc`, above float16's maximum of 65,504), while neighbouring positions differ by only 60. It is the
  same for every K.
- **The step units of the limb sums.** They need about K + 6.5 significant bits, so K ≤ 4 for float16 (11 bits) and
  K ≤ 1 for bfloat16 (8 bits).

The large constants of the rotation heads are harmless.

**The fix works.** `build_limbs.py --bin-pos` replaces the position lookup by a binary one: it matches the 11 bits
of the position, so its scores stay below 264 for any message length. Every weight, activation and score in 16 bits,
4 texts per cell; we wrote the prediction down before running it, and every cell came out as predicted:

| Binary position lookup | float64 | float32 | float16 | bfloat16 |
|---|---|---|---|---|
| K = 8 | ✓ 4/4 | ✓ 4/4 | ✗ 0/4 | ✗ 0/4 |
| K = 4, 2 | ✓ 4/4 | ✓ 4/4 | ✓ 4/4 | ✗ 0/4 |
| K = 1 | ✓ 4/4 | ✓ 4/4 | ✓ 4/4 | ✓ 4/4 |

The 4 texts are short (up to 56 bytes). On one 600-byte message, K = 1 in bfloat16 and K = 4 in float16 are also
correct. The same forward on two GPUs (RTX 3060, RX 7900 XTX) reproduces every cell and both 600-byte results. On
long messages, K = 4, 2 and 1 are correct in float16 and K = 1 in bfloat16: on the RX 7900 XTX on 10 messages each
of 1,000 to 1,975 bytes (40 of 40), on the RTX 3060 on one of 1,975 bytes; the two cells predicted to fail (K = 8
float16, K = 4 bfloat16) are wrong at 1,975 bytes on both. In torch, a 16-bit matrix product sums in float32 and
rounds once, on the CPU and both GPUs (`sha256/experiments/accumulation_probe.py`). With fused GPU attention in float32, the binary lookup also removes the length
limit of K = 8 (above).

### Longer messages: a streaming variant

One call hashes at most 1,975 bytes, because the runner's context holds 2,048 tokens. `build_limbs.py --bits 8
--stream` builds a variant, [`sha256/limbs/k8_st/`](sha256/limbs/k8_st/), that hashes a message chunk by chunk, the way
SHA-256 itself is defined (each block updates a 256-bit chaining value):

- **Input:** the chaining value as 64 hex digits, the number of bits already hashed as 16 hex digits, then the chunk.
- **Output:** the new chaining value as 64 hex digits, which is exactly the start of the next call's input. After the
  last chunk it is the digest.
- **Inside the network:** it reads the bits of the chaining value and of the count from their hex digits, adds the
  count into the length field, and decides itself whether a chunk is an update (a positive multiple of 64 bytes, not
  padded) or the last chunk (padded).
- **Outside:** [`stream_hash.py`](sha256/limbs/stream_hash.py) only cuts the data into chunks, passes each output back
  in and counts the bits; it does no SHA-256 arithmetic. Every call is the runner's unchanged forward pass.

| Test, random messages ([`sha256/experiments/stream/`](sha256/experiments/stream/)) | Result |
|---|---|
| fused float32 (`torch32`, RTX 3060): 16 lengths from 0 to 10,000 bytes, 1 and 4 blocks per call | ✓ 32 / 32 |
| fused float32: one message of 100,000 bytes, 8 blocks per call (197 calls, 29 minutes) | ✓ correct |
| control, fused float32, the whole message in one call: 1,000 / 1,694 / 1,975 bytes | ✓ / ✗ / ✗ |
| float64 (numpy, CPU): 17 lengths from 0 to 1,000 bytes, 1, 2 and 4 blocks per call | ✓ 51 / 51 |
| float64 (numpy, CPU): the whole message in one call, 3 to 130 bytes | ✓ 4 / 4 |

- **Precision no longer depends on the message length.** Each call holds only its chunk plus 73 workspace tokens, so
  the scores of the position lookup stay as small as for a short message. In one call, K = 8 fails in fused float32
  at 1,694 and 1,975 bytes (the control row); streamed, it is correct up to 100,000 bytes.
- **The cost is linear in the length.** On the RTX 3060 a call of 1 block takes about 2.2 s, a call of 8 blocks
  about 8.8 s (17 ms per byte).
- **As ONNX:** the variant is also exported ([`onnx/models/sha256_k8_stream_f32.onnx`](onnx/README.md#streaming-long-messages-chunk-by-chunk),
  335 kB, and a float64 file, 437 kB), with a host loop [`onnx/stream_onnx.py`](onnx/stream_onnx.py) that reads a
  file chunk by chunk and needs only numpy and onnxruntime. On ONNX Runtime's CPU path the float32 file is correct
  on 42 of 42 streamed random messages up to 100,000 bytes, the float64 file on 16 of 16 up to 1,975 bytes. Of the
  settings measured on the CPU (1, 2 and 30 blocks per call), 2 blocks are fastest: about 25 ms per byte, 100,000
  bytes in 42 minutes.
- **What is not new:** chaining blocks through a chaining value is the standard construction of SHA-256. The variant
  only makes the network read and write that value as text. It has 25,224 nonzero weights (938 more than K = 8) and
  one extra loop per call, which reads the chaining value.

### Also in this repository

- **The networks as ONNX files** ([`onnx/`](onnx/)): one self-contained file per network (weights, tokenizer, loop
  and readout), usable from any language with an ONNX runtime; message bytes in, digest out. The files are small:
  414 kB for K = 8 in float64 and 315 kB in float32 (413,590 and 315,267 bytes), because the 24,286 nonzero weights
  are stored sparsely. The streaming variant is exported too (see above). K = 8 is correct on all
  119 test messages up to 1,975 bytes, in float64 and float32, on ONNX Runtime's CPU path (its GPU paths are
  untested; with the runner's fused GPU attention, K = 8 in float32 fails from 1,666 bytes on). The original network, exported the same way in
  float64, is wrong on 8 of 119 with ONNX Runtime's default threading and right with one thread: float64 alone does
  not make it portable. In onnxruntime-node with default options it gets all 17 fixed test messages wrong. That file
  lies apart, in `onnx/research_only/`, and is marked as not for use.
- **An audit of LoopedWSP's own networks** ([`audit/`](audit/), one input per network). 13 of 14 stay exact under
  reordering, dense obfuscation and float32; clrs_mst_prim fails in float32.
- **An interpretability benchmark** ([`benchmark/`](benchmark/)). The K = 8 network is released at four levels of
  concealment, from readable to densely rotated with decoys, each with a complete answer key. Tasks and scoring are
  defined, but no interpretability method has been evaluated on it yet.

The working paper is [`paper/main.tex`](paper/main.tex) (build the PDF with `paper\build.ps1`; see
[`paper/README.md`](paper/README.md)). Its Appendix A keeps track of what is measured and what is only proposed, and
[`evidence/README.md`](evidence/README.md) names the file behind every claim.

## Related work

- **Looped Weight-Space Programming** (LoopedWSP; Elsayed, Heakl, Shaker, Khan, Khan and Claude Opus 5.5, MBZUAI,
  2026; <https://github.com/mbzuai-oryx/LoopedWSP>).
  - This work builds directly on it: the network format and the generic runner are theirs.
  - The runner and their networks are included as the git submodule [`external/LoopedWSP`](external/LoopedWSP),
    pinned to commit `2752cd9`, under their MIT license.
- **Draguns et al. (NeurIPS 2024)** wrote SHA-256 into a transformer by hand, as a backdoor trigger.
  - Their network is unrolled, with separate weights for every operation, rather than looped.
  - It takes a single, pre-padded block.
  - A companion blog post by one of the authors shows it matching `hashlib` on one input ("hello world") and reports
    that "the final model uses over 20 billion parameters". The original network here has 1.25 million weight
    entries, about 16,000 times fewer.
  - They name weight noise and weight scanning as possible defences against such a backdoor. Our measurements bear
    on both (the paper's "Broader impact"): the noise tolerance of a written circuit is a design choice, and K = 8
    stays exact after a dense rotation; but every tested network fails in some runs at relative weight noise of
    10⁻⁵ or less. That test perturbs only the nonzero weights. Noise on every entry, as a defence would add it, costs
    two to three more decades: K = 8 and its dense rotation (benchmark level L2) stay exact up to additive noise of
    10⁻¹² (10⁻¹³ times each tensor's RMS), and L2 up to multiplicative noise of 10⁻¹³ on its now dense entries
    (`sha256/experiments/dense_weight_noise.py`, 4 texts × 3 seeds).
- **Domunco et al. (2026)** map hash constructions to transformers in theory.
  - One of their mappings shares the attention matrices across layers.
  - It assumes idealised hard attention, and no model is run.
- **Giannou et al. (ICML 2023)** show that a looped transformer can emulate a general-purpose computer. Our binary
  position lookup uses their ±1 position codes, and their ReLU error-correction step is our re-quantisation.
- **Loom (Turkcan, 2026)** is a looped transformer with analytic weights that actually runs compiled C programs, with
  8-bit words (sorting, Fibonacci, GCD, primes, Game of Life, Sudoku). It does not run SHA-256.
- **Compiled computers in language models** run programs as an autoregressive trace, one token per step, not in a
  loop: Percepta's WebAssembly interpreter in transformer weights (2026), Qwenputer (a RISC-V CPU compiled into
  Qwen3.5) and Qwencoin (SHA-256 compiled into Qwen3.5, about 457 tokens per block). ANE-Hash computes double
  SHA-256 in float16 on Apple's Neural Engine, as an unrolled Core ML graph rather than a transformer.
- **Precision of written programs** is now measured or proved elsewhere too: an anonymous ICLR 2027 submission
  (*Precision Audits for Compiled Transformers*) finds that bfloat16 breaks most of 142 compiled programs through
  the address path of their lookups, which binary codes avoid (the same effect as our position lookup); Spec2Weights
  proves written MLPs, CNNs, RNNs and GNNs exact in float32 for any summation order; a Lean proof covers LoopedWSP's
  maze network in float64; McCabe (2026) runs compiled programs from FP32 down to NVFP4.

To our knowledge, this repository holds the first looped (weight-shared) transformer that has been built and run to
compute SHA-256 bit-exactly. Searches of arXiv (2026-11-27, -28 and -30; on 2026-11-27 with the full texts of all 47
papers on weight-space programming) and of Hugging Face, GitHub and OpenReview (2026-11-30) found no other. As far
as we have found, none of the other works reports a written program's tolerance to activation or weight noise, its
robustness to a dense change of basis, a program that breaks when its MLP units are reordered, or a construction
parameter that trades depth for numerical headroom. The paper's bibliography
([`paper/references.bib`](paper/references.bib)) was checked against the primary sources; the survey protocols are
in [`paper/`](paper/) (`literature_survey_*.txt`).

## Acknowledgements

Thanks to the authors of Looped Weight-Space Programming, whose network format and generic runner this work uses and
who released them under the MIT license, and to Draguns et al. (NeurIPS 2024), whose SHA-256 transformer preceded this
one, for the inspiration to do further work on SHA-256.

## Quick start

```bash
git clone --recurse-submodules https://github.com/fischerf/looped-sha256-transformer
cd looped-sha256-transformer                          # (or, after a plain clone: git submodule update --init)
python sha256/check.py                                # the original network: 26 texts against hashlib
python sha256/limbs/build_limbs.py --bits 8           # rebuild the K = 8 network from its formulas
python evidence/run_tests.py                          # all correctness tests, with dated protocols (about 10 min)
python evidence/make_checksums.py --verify            # check every artifact against evidence/SHA256SUMS
```

You need Python 3 and numpy; torch is optional, for the GPU backends. To watch the network compute, open
[`docs/html/index.html`](docs/html/index.html) in a browser. To use the network from another language, load
[`onnx/models/sha256_k8_f64.onnx`](onnx/) in any ONNX runtime ([`onnx/README.md`](onnx/README.md)).

## Where things are

| Where | What |
|---|---|
| [`sha256/`](sha256/) | The original SHA-256 transformer: design, verification, speed |
| [`sha256/limbs/`](sha256/limbs/) | The limb family, K = 32 to 1 |
| [`sha256/experiments/`](sha256/experiments/) | Robustness experiments: noise, obfuscation, reordering, fault injection, float32, a precision ladder |
| [`sha256/batch/`](sha256/batch/) | Throughput against conventional SHA-256 on CPU and GPU |
| [`onnx/`](onnx/) | The networks as self-contained ONNX files, with exporter, checks and examples (Python, Node.js) |
| [`docs/html/`](docs/html/) | Interactive visualisation: open `index.html` and follow SHA-256 from the digest down to a single ReLU unit |
| [`paper/`](paper/) | The paper (LaTeX), its literature notes and the novelty survey |
| [`audit/`](audit/) | The robustness tests applied to LoopedWSP's networks |
| [`benchmark/`](benchmark/) | Interpretability benchmark, levels L0–L3, with answer keys |
| [`evidence/`](evidence/) | Raw data, environment, dated test protocols and checksums |
| [`external/LoopedWSP`](external/LoopedWSP) | Submodule: LoopedWSP's runner and networks (MIT) |

## License

© 2026 [Florian Fischer](https://fischerf.github.io/). All rights reserved: no license has been granted yet, and the
license is still to be decided (see [`NOTICE`](NOTICE)). To cite this repository, see [`CITATION.cff`](CITATION.cff).
The submodule `external/LoopedWSP` keeps its own MIT license.
