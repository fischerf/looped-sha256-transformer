# Interactive visualisation: SHA-256 inside the looped transformer

Online: <https://fischerf.github.io/looped-sha256-transformer/>. Or open [`index.html`](index.html) in a browser (double-click works; no server, no internet, no
libraries). The page runs
the limb network in the browser, checks the digest and the state after every loop against a reference SHA-256, and
lets you zoom in step by step:

| Tab | What it shows |
|---|---|
| 1 Overview | the digest of the network, of a JavaScript reference and of the browser's WebCrypto; size and run time; the pipeline; the bits of a … h after every loop, with a green or red strip for "state = reference" |
| 2 Network state | the tokens and their roles; a … h, H0 … H7 and the schedule window read from the 32 bit lanes; the whole residual stream (tokens × named dimensions) after the selected loop, or only what that loop changed |
| 3 Inside one loop | every layer of the loop; for each attention head its role, what it reads and writes, and its attention matrix; for each MLP unit its formula, evaluated with the actual values on a chosen token; what the layer changed |
| 4 Weights | every weight matrix, with named rows and columns, and the few distinct values the formulas produce |

Layout: the page always fills one browser window (tested at 1366 × 768 and 1500 × 860); in tabs 2–4 only the panels
scroll, the overview scrolls as one page. Explanations open from the “ⓘ what is this?” links.

Colours: everything from the transformer (this work) is marked blue, everything from conventional SHA-256 (the reference, for comparison) yellow.

Navigation: the loop slider (or ← / →, PgUp / PgDn for ± one block). Under the slider, tabs 2 and 3 always show the output
the network gives after the selected loop (its output layer rewrites the 64 hex digits from H in every loop, so this is
the hash value so far: the initial value IV until round 63 of block 1, then H after each block), next to the reference.
At the last loop it is the final output. Deep links, for example
`index.html#text=abc&view=loop&loop=20&layer=1&token=48` (`net`, `precision`, `head`, `section` = attn / mlp / delta and `weights` work as well).

## Files

| File | |
|---|---|
| `engine.js` | the forward pass (following the runner `external/LoopedWSP/weights/more_networks/runner/looped.py`), a reference SHA-256 with every intermediate value, and the decoder that reads the SHA-256 state from the lanes |
| `app.js`, `index.html`, `style.css` | the interface |
| `net_k8.js`, `net_k32.js`, `net_k1.js` | the networks, generated; do not edit |
| `export_net.py` | writes `net_<name>.js` from `sha256/limbs/<name>/` |
| `test_engine.js` | checks the engine in Node against Node's crypto and against the reference state after every loop |
| `test_log_2026-11-27.txt` | the output of that check |

```bash
python docs/html/export_net.py --nets k8 k32 k1       # after rebuilding a network
node docs/html/test_engine.js --nets k8 k32 --precision f64 f32
```

## Why the weights are pre-generated

The page loads the weights exactly as `sha256/limbs/<name>/weights.npz` stores them (Python's `repr` round-trips
float64), so the browser computes with the very numbers the paper's measurements used. Rebuilding them in JavaScript
would add a second copy of the builder that could drift from `build_limbs.py`. Each file records the SHA-256 of its
`weights.npz`. They are `.js` rather than `.json` because browsers block `fetch()` for pages opened from disk.

## What this is, and what it is not

- **A re-implementation of the forward pass in JavaScript**, with sparse weights, so it sums in a different order
  than numpy's BLAS. It is not the runner used for the paper's measurements, and its results are not part of them.
- **float32 is emulated**: every weight, product, sum, score and `exp` is rounded with `Math.fround`, following the
  runner's `numpy32` backend. Real float32 hardware may sum in another order or fuse operations.
- **Checked on 2026-11-27** (`test_log_2026-11-27.txt`, Node 26): K = 8 correct on 9 texts (0–130 bytes, UTF-8,
  block boundaries) in float64 and in emulated float32, with the registers, H and the round counter equal to the
  reference after every loop; K = 32 correct in float64 and wrong in float32 on all 9 texts, from the first loop on,
  with the lane bits still exactly 0 or 1 (it fails silently, as the paper reports for the runner); K = 1 correct on
  2 texts in both. The browser checks every run again. Repeated on 2026-12-01 with the same results
  (`test_log_2026-12-01.txt`).
- **A wrong digest for K = 32 in float32 is the expected result.** It is the precision limit the paper measures,
  and the page says so next to the result. The reason: the K = 32 network adds up to eight 32-bit words in one step,
  so its sums reach about 2³⁵ and must be right to the last bit. float32 has 24 significant bits: it stores whole
  numbers exactly only up to 2²⁴ (about 16.7 million), and just below 2³⁵ its neighbouring values are 2,048 apart, so
  the low bits are lost. float64 has 53 significant bits. K = 8 adds 8 bits at a time and keeps its values small. `test_engine.js` counts these runs as "wrong, as expected" and fails only
  when a run deviates from the expectation (networks with K ≥ 16 wrong in float32, everything else correct).
- **Long messages in float32 were not checked here.** With the runner's fused GPU attention, K = 8 in float32 is
  correct up to 1,665 bytes and wrong from 1,666 bytes on (see the main README); whether the emulated float32 of
  this page shows the same limit is untested.
- The CPU cost grows as n³: a few hundred bytes take seconds to minutes. Texts are limited to 1,975 bytes.
