# A looped transformer that computes SHA-256

A transformer whose weights are **written by formula, not trained**, computes SHA-256 bit-exactly. It was built as
a measuring instrument: the working paper, *How Much Precision Does an Exact Transformer Program Need?*, uses it to
measure how much numerical precision such a program needs, what breaks it, and how to make it robust
([results below](#how-exact-and-how-robust-for-experts)).

- **What it is.** One block of 4 standard transformer layers (softmax attention and ReLU MLPs) is applied again and
  again. Each pass is one SHA-256 compression round.
- **What it does.** The network pads the message itself, handles messages of up to 1,975 bytes in one call (31
  blocks; tested on one random message of every length from 0 to 1,975 bytes, all 1,976 correct in float64) and
  writes the 64 hex digits of the digest.
- **Longer messages.** A streaming variant hashes a message chunk by chunk: its output, the chaining value as 64 hex
  digits, is the start of its next input. Tested up to 100,000 bytes.
- **How it runs.** It needs no special operators: it runs on a generic transformer runtime with numpy or PyTorch, on
  a CPU and on NVIDIA and AMD GPUs.
- **How it is checked.** We compare all 256 output bits with Python's `hashlib` or, for NIST test vectors, with NIST's published digest.
- **Watch it compute.** The [interactive simulation](https://fischerf.github.io/looped-sha256-transformer/) runs the network in your browser, checks every
  digest, and lets you zoom from the digest down to a single ReLU unit.

<p align="center">
  <a href="https://fischerf.github.io/looped-sha256-transformer/">
    <img src="docs/simulation.png" width="820"
         alt="The interactive simulation: the K = 8 network hashes a 94-byte text in the browser; its digest matches SHA-256 in plain JavaScript and the browser's WebCrypto bit for bit">
  </a>
  <br>
  <sub>The interactive simulation (K = 8, float64): the network's digest matches two reference implementations bit for bit. Click the image to open it.</sub>
</p>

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

Every one of SHA-256's 64 rounds mixes 32-bit additions, rotations and bitwise logic. A match with `hashlib`
verifies the digest, not every intermediate value. For example, when hashing `abc` with the original network,
only 85 of 400 [single-coordinate faults](sha256/experiments/results.json) changed the digest. The
[round trace for `abc`](evidence/tests/2026-11-30_original_trace_abc.txt) checks the working words separately.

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
| Exact in | float64 | float64 and float32 (fused float32 on the RTX 3060: 97/97 tested messages correct up to 1,665 bytes, 0/41 above) |

- **Bit lanes.** Each 32-bit word lives in 32 "bit lanes", workspace tokens in which lane i holds bit i of every
  word.
- **Rotations** are attention heads that move data between lanes.
- **Additions** are an attention head that forms a weighted sum, followed by an MLP that extracts the sum bits.
- **The limb variants** split each 32-bit addition into K-bit pieces with an explicit carry.
- **Documentation.** Every head, unit and residual dimension has a documented role; the limb networks name every
  dimension in `dims.json`.

## How exact, and how robust? (for experts)

We measure the price of an exact output by checking the digest as we vary precision and perturb the network.
The working paper, [`paper/main.tex`](paper/main.tex), has the details, the
sample sizes and the limits of every result (build the PDF with `paper\build.ps1`, see
[`paper/README.md`](paper/README.md)), and [`evidence/README.md`](evidence/README.md) names the file behind every
claim.

### The straightforward network is exact, but fragile

- It is exact in float64 on four runtimes (numpy, torch on the CPU, CUDA and ROCm).
- It fails silently in float32, from the first round on: every bit is still exactly 0 or 1, but wrong.
- One rounding step in a single weight can break it: 54 of 100 weights of its step units do.
- Each of three joint reorderings of the residual basis, head coordinates and MLP units changed all four test digests.

The reason is the addition. Layer 1 adds up to eight 32-bit words in one step, so the network must tell apart sums
near 2³⁵ at a resolution of 1. The units that extract the bits reach pre-activations of about 10¹¹. Reordering
their contributions can spoil the cancellation even in float64.

That is also why float32 fails. float32 has 24 significant bits: it stores whole numbers exactly only up to 2²⁴
(about 16.7 million), and just below 2³⁵ its neighbouring values are 2,048 apart, so the low bits of such a sum are
lost. float64 has 53 significant bits and can distinguish consecutive integers throughout this range.

### The limb width K is a dial for robustness

```mermaid
flowchart LR
    subgraph ORIG["Original: one 32-bit addition stage"]
        direction TB
        O1["up to 8 operands × 32 bits"] --> O2["one weighted sum<br/>values up to ~2³⁵"] --> O3["step units with pre-activations ~10¹¹<br/>cancellation sensitive to summation order"]
    end
    subgraph LIMB["Limbs, K = 8: four small steps"]
        direction TB
        K0["limb 0 · bits 0–7"] -- "carry" --> K1["limb 1 · bits 8–15"] -- "carry" --> K2["limb 2 · bits 16–23"] -- "carry" --> K3["limb 3 · bits 24–31"]
    end
    ORIG -- "same function,<br/>more layers" --> LIMB
```

Splitting every 32-bit addition into limbs of K bits, with an explicit carry between them, keeps the partial sums small.
The price is depth: 2 · (32 / K) + 2 layers per loop.

The table gives, for each network, the largest noise it tolerates and three tests that need no noise. Noise levels
go up in steps of ten from 10⁻¹⁶, the rounding level of float64. Each level was run on 4 texts × 3 seeds and counts
as passed only if all 12 runs give the right digest. Exact reordering refers to the three tested transformations,
not every possible summation order.

| Network | Activation noise | Weight noise | Exact reordering | Dense orthogonal obfuscation | float32 (`numpy32`, 4 texts) |
|---|---|---|---|---|---|
| original | 10⁻¹⁴ | < 10⁻¹⁶ | ✗ breaks | ✗ breaks | ✗ breaks |
| K = 32 | 10⁻¹⁵ | < 10⁻¹⁶ | ✓ exact | ✗ breaks | ✗ breaks |
| K = 16 | 10⁻¹⁰ | 10⁻¹⁵ | ✓ exact | ✗ breaks | ✗ breaks (marginal) |
| K = 8 | 10⁻⁸ | 10⁻¹⁰ | ✓ exact | ✓ exact | ✓ exact |
| K = 4 | 10⁻⁷ | 10⁻⁸ | ✓ exact | ✓ exact | ✓ exact |
| K = 2 | 10⁻⁷ | 10⁻⁶ | ✓ exact | ✓ exact | ✓ exact |
| K = 1 | 10⁻⁷ | 10⁻⁶ | ✓ exact | ✓ exact | ✓ exact |

- **K = 8 is the turning point.** K = 8 and the narrower limbs kept all four test digests under the tested joint
  reorderings and dense rotations of the residual stream, and in `numpy32`.
- **One limit in fused float32.** On the RTX 3060 (`torch32`), K = 8 with quadratic lookup passed all 97 random
  messages tested up to 1,665 bytes and failed all 41 tested from 1,666 to 1,975 bytes. Switching only the
  message-fetch head to float64 [restored both digests tested](sha256/experiments/log_fused_float32_probe.txt)
  (1,800 and 1,975 bytes); switching only the end-check head did not. On the same fused kernel, binary lookup
  (`build_limbs.py --bin-pos`) passed [21 of 21 messages](sha256/experiments/random_messages/), including nine of the
  same long random messages that failed with quadratic lookup.
- **Both tolerances level off:** activation noise at 10⁻⁷ from K = 4 on, weight noise at 10⁻⁶ from K = 2 on. The
  paper finds the cause for activation noise and two fixes, a two-sided clear and a re-quantisation step. The
  thresholds rest on 12 runs per level on a decade grid. Failure rates with 40 runs per level on a half-decade grid
  (K = 8 and six further pairs, [`sha256/experiments/failure_rates/`](sha256/experiments/failure_rates/)) confirm
  one decade of activation noise for re-quantisation at K = 8 and K = 1; the two-sided clear gains less where they
  were measured (half a decade of weight noise at K = 4, half to one at K = 8, less than half a decade of activation
  noise at K = 2, none at K = 8).

### More results, in brief

- **16-bit formats.** With quadratic lookup, no network passed all four short texts in either 16-bit format.
  [Mixed-precision tests](sha256/experiments/precision_probe.py) identified the position lookup and the limb-sum step
  units; embedding, readout, residual updates and sums of mixed-head outputs stayed in float64 in those tests.
  With binary lookup, K = 4, 2 and 1 passed in float16, and K = 1 in bfloat16, as predicted: four short texts per
  configuration, then ten messages of 1,000 to 1,975 bytes per configuration on the RX 7900 XTX (40/40 runs).
- **Longer messages.** One call hashes at most 1,975 bytes. A streaming variant
  ([`sha256/limbs/k8_st/`](sha256/limbs/k8_st/)) hashes chunk by chunk: its output, the chaining value as 64 hex
  digits, is the start of its next input. The host loop only cuts the data into chunks and counts the bits. In fused
  float32 it is correct on 16 random messages up to 10,000 bytes, each streamed with 1 and with 4 blocks per call
  (32 of 32 runs), and on one of 100,000 bytes. The chaining is
  the standard construction of SHA-256, not a new one.
- **NIST test vectors** ([`sha256/experiments/nist/`](sha256/experiments/nist/)): NIST's SHA-256 vectors for
  byte-oriented messages, checked against the digests NIST lists, on the RTX 3060. ShortMsg (65 messages, 0–64 bytes):
  65 of 65 correct for the original in float64, K = 8 in float64 and fused float32, K = 8 with binary lookup and the
  streaming variant (the original in float32, a control, 0 of 65). LongMsg, the 19 of 64 messages that fit one call
  (up to 1,945 bytes): 19 of 19 for the original in float64 and for the binary lookup; K = 8 in fused float32 16 of 19,
  wrong at 1,747, 1,846 and 1,945 bytes, consistent with the random-message tests. Streamed, all 64 of 64 LongMsg messages, up to
  6,400 bytes. The Monte Carlo test was not run. NIST says such use does not replace a CAVP validation; it is an
  informal check.
- **ONNX files** ([`onnx/`](onnx/)): one self-contained file per network (weights, tokenizer, loop and readout), 414
  kB for K = 8 in float64 and 315 kB in float32. K = 8 is correct on all 119 test messages up to 1,975 bytes in both
  formats on ONNX Runtime's CPU path; its GPU paths are untested. The original network is not portable even in
  float64 (wrong on 8 of 119 with default threading), so its export lies apart in `onnx/research_only/`, marked as
  not for use.
- **An audit of LoopedWSP's own networks** ([`audit/`](audit/), one input per network): [13 of 14](audit/results.json)
  reproduced their own float64 output in the reordering, dense obfuscation and float32 tests. `clrs_mst_prim` did
  not reproduce its output in float32 or under the dense obfuscation.
- **An interpretability benchmark** ([`benchmark/`](benchmark/)): the K = 8 network at four levels of concealment,
  from readable to densely rotated with decoys, each with a complete answer key. No interpretability method has
  been evaluated on it yet.

## Related work

- **Looped Weight-Space Programming** (LoopedWSP; Elsayed, Heakl, Shaker, Khan, Khan and Claude Opus 5.5, MBZUAI,
  2026; <https://github.com/mbzuai-oryx/LoopedWSP>). This work builds directly on it: the network format and the
  generic runner are theirs, included as the git submodule [`external/LoopedWSP`](external/LoopedWSP) (pinned to
  commit `2752cd9`, MIT license).
- **Draguns et al. (NeurIPS 2024)** wrote SHA-256 into a transformer before, as a backdoor trigger. Their network is
  unrolled, with separate weights for every operation, and takes a single, pre-padded block.
- **Giannou et al. (ICML 2023)** show that a looped transformer can emulate a general-purpose computer. Our binary
  position lookup uses their ±1 position codes, and our re-quantisation is their error-correction step.
- **Loom (Turkcan, 2026)** is a looped transformer with analytic weights that runs compiled C programs. It does not
  run SHA-256.

To our knowledge, this repository holds the first looped (weight-shared) transformer that has been built and run to
compute SHA-256 bit-exactly. The paper's related-work section discusses these and further works (Domunco et al.,
Qwencoin, and recent work on the precision of written programs). Four surveys document the search:
[27 November](paper/literature_survey_2026-11-27.txt), [28 November](paper/literature_survey_2026-11-28.txt),
[30 November](paper/literature_survey_2026-11-30.txt) and [8 December](paper/literature_survey_2026-12-08.txt). Prior
work reports format and kernel dependence, and the effect of weight quantisation; what the surveys did not find were
measurements of tolerance to random noise, robustness to dense changes of basis, failures under
reordering, or a limb-width parameter that trades depth for numerical headroom in a written program.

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

You need Python 3 and numpy; torch is optional, for the GPU backends. To watch the network compute, open the
[interactive simulation](https://fischerf.github.io/looped-sha256-transformer/) online, or [`docs/html/index.html`](docs/html/index.html) locally in a
browser. To use the network from another language, load
[`onnx/models/sha256_k8_f64.onnx`](onnx/) in any ONNX runtime ([`onnx/README.md`](onnx/README.md)).

## Where things are

| Where | What |
|---|---|
| [`sha256/`](sha256/) | The original SHA-256 transformer: design, verification, speed |
| [`sha256/limbs/`](sha256/limbs/) | The limb family, K = 32 to 1 |
| [`sha256/experiments/`](sha256/experiments/) | Robustness experiments: noise, obfuscation, reordering, fault injection, float32, a precision ladder |
| [`sha256/batch/`](sha256/batch/) | Throughput against conventional SHA-256 on CPU and GPU |
| [`onnx/`](onnx/) | The networks as self-contained ONNX files, with exporter, checks and examples (Python, Node.js) |
| [`docs/html/`](docs/html/) | Interactive visualisation ([online](https://fischerf.github.io/looped-sha256-transformer/)): open `index.html` and follow SHA-256 from the digest down to a single ReLU unit |
| [`paper/`](paper/) | The paper (LaTeX), its literature notes and the three novelty surveys |
| [`audit/`](audit/) | The robustness tests applied to LoopedWSP's networks |
| [`benchmark/`](benchmark/) | Interpretability benchmark, levels L0–L3, with answer keys |
| [`evidence/`](evidence/) | Raw data, environment, dated test protocols and checksums |
| [`external/LoopedWSP`](external/LoopedWSP) | Submodule: LoopedWSP's runner and networks (MIT) |

## License

© 2026 [Florian Fischer](https://fischerf.github.io/). All rights reserved: no license has been granted yet, and the
license is still to be decided (see [`NOTICE`](NOTICE)). The paper in [`paper/`](paper/) is also distributed on arXiv
(arXiv:XXXX.XXXXX) under the arXiv.org perpetual, non-exclusive license, which lets arXiv distribute it and grants no
rights to anyone else; the licenses of the paper and of the code may be decided separately. To cite this repository,
see [`CITATION.cff`](CITATION.cff).
The submodule `external/LoopedWSP` keeps its own MIT license.
