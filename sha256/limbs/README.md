# SHA-256 with the additions split into limbs

The original network ([`../build.py`](../build.py)) adds 32-bit words in a single step. Lane j is weighted 2^j, so the
sums reach 2³⁵ and the bit extraction uses step units whose pre-activations reach about 10¹¹. Those units cancel
exactly only when they are summed next to each other. That makes the network exact in float64 on the runtimes we
tried, but extremely fragile:
- it breaks under activation noise of about 10⁻¹³ per layer;
- it breaks when any weight is perturbed by 10⁻¹⁶ relative;
- it breaks when the MLP units are merely reordered.

[`build_limbs.py`](build_limbs.py) builds the same algorithm with every 32-bit addition split into **M = 32 / K limbs
of K bits**, with an explicit carry between limbs:

- **Carry tokens.** A carry token sits in front of each limb's K lanes.
- **The sum head.** Inside a limb, it weighs the carry token 1 and lane r by 2^r. Lane r of the limb therefore
  receives `(S_r + carry_in) / 2^(r+1)`: the denominator is a power of two, and bit r of the sum is
  `floor(2 · av) mod 2`. The thresholds are the same multiples of ½ in every lane, so there are no per-lane constants.
- **The carry ripple.** The top lane of each limb computes its carry-out, `floor(av)`, which is 0–7. A carry head
  copies it to the next limb's carry token. The carry ripples through M passes of sum head and MLP.
- **Gating.** Every unit that writes a lane quantity is gated, so all other tokens hold exact zeros, and no large
  values ever have to cancel.
- **Smaller steps.** The step slope is 2^(K+1), not about 2³³.

Everything else is as in the original: rotations by attention, the message fetch, the padding, the round counter,
the H update and the output. The tokenizer is the same, and the same generic runner runs it.

```bash
python build_limbs.py --bits 32 16 8 4 2 1             # writes k32/ ... k1/ (dims.json: every dimension's name)
python build_limbs.py --bits 8 4 2 1 --two-sided        # variant: two-sided clear       -> k8_ts/ ...
python build_limbs.py --bits 8 4 2 1 --bin-pos          # variant: binary position lookup -> k8_bp/ ... (both: k8_ts_bp/)
python build_limbs.py --bits 8 4 2 1 --two-sided --requant   # variant: + re-quantised indicators -> k8_ts_rq/ ...
python check_variants.py k8_ts_rq k4_ts_rq k2_ts_rq k1_ts_rq  # 7 texts, float64 and float32, against hashlib
python build_limbs.py --bits 8 --stream                 # variant: streaming, one call per chunk -> k8_st/ (see below)
python -I ../../external/LoopedWSP/weights/more_networks/runner/looped.py k8 ../example_input.txt
python ../experiments/robustness.py --net ../limbs/k8 --out results_k8.json
```

## Results

All results are from [`../experiments/robustness.py`](../experiments/robustness.py) on the text `abc`, unless a row
says otherwise. A, D and E are counted as correct runs out of 3 seeds.

| | Original | K = 32 | K = 16 | K = 8 |
|---|---:|---:|---:|---:|
| Layers per loop | 4 | 4 | 6 | 10 |
| Nonzero weights | 22,079 | 22,342 | 22,982 | 24,286 |
| Correct on 7 test texts, float64 (incl. 0 B, UTF-8, 55/56 B, 119 B) | 7 / 7 | 7 / 7 | 7 / 7 | 7 / 7 |
| **A** Largest activation noise σ per layer with 3 / 3 correct | 10⁻¹⁴ | 10⁻¹⁵ | **10⁻⁹** | **10⁻⁷** |
| **B2** MLP units reordered, exact signed permutations (4 texts × 3 seeds) | wrong | **correct** | **correct** | **correct** |
| **B** Dense obfuscation: random rotation of the residual basis and of every head, permuted and rescaled units, weights 100 % nonzero (4 texts × 3 seeds) | wrong | wrong | wrong | **correct** |
| **C** One ±1 fault in a lane's state during the hash: digest changed | 36 / 46 | 33 / 46 | 32 / 46 | 29 / 42 |
| **D** Largest relative weight noise with 3 / 3 correct | < 10⁻¹⁶ | < 10⁻¹⁶ | 10⁻¹⁵ | **10⁻¹⁰** |
| **E** float32, runner's `numpy32` backend (4 texts) | wrong | wrong | wrong | **correct** |
| float32, longer texts (60, 65, 131, 269, 674 B; numpy32; protocol `evidence/tests/*limbs_k8_float32_longer_texts.txt`) | – | – | – | **5 / 5 correct** |
| float32 on the GPU, runner's `torch32` (fused attention), RTX 3060 Laptop, 3 / 119 / 600 B (`evidence/raw/console/2026-12-08_bench_single_hash_k8_rtx3060.txt`) | wrong | – | – | **3 / 3 correct** |
| the same, random messages (`experiments/random_messages/`): 0–1,665 B / 1,666–1,975 B | – | – | – | 97 / 97 correct / **0 / 41 correct** |
| float64, runner's `torch64`, RX 7900 XTX, random messages at 13 lengths of 0–1,975 B (`k8_torch64_samples.jsonl`) | – | – | – | 13 / 13 correct |
| Time per hash of 600 B, RTX 3060 Laptop: float64 / float32 (K = 8: the same log, 2026-12-08) | 8.7 s / wrong | – | – | 17.2 s / **5.9 s** |

What this shows:
- **The limb width K is a working dial for numerical headroom.** Going from 32 to 8 bits raises the tolerated
  activation noise by about seven orders of magnitude on four texts (eight on `abc` alone, as in the table above), and the tolerated weight noise by at least six. The price is
  depth: 10 layers instead of 4.
- **Order robustness.** With gating and power-of-two denominators, the exactness survives every tested reordering of
  the terms a matrix product sums (B2: 3 reorderings on each of 4 texts), even at K = 32. This is a test, not a proof
  of independence from every summation order.
- **Dense obfuscation.** At K = 8 the network survives a dense random change of basis. Every weight matrix becomes
  fully dense, the computation stays bit-exact, and the ground truth is still known.
- **float32.** K = 8 is exact in float32, including the GPU's fused float32 attention kernel, where it is 2.9×
  faster than float64, but with that kernel only up to 1,665 bytes: from 1,666 bytes on every random message tested
  is wrong. The cause is the message-fetch head of layer 0 (quadratic position lookup, scores up to 2.5·10⁸, gap 60;
  `experiments/fused_float32_probe.py`). `k8_bp` (binary lookup) is correct there (21 of 21 messages of 0–1,975 B, 9 of them from 1,694 B on).
- **Fault detection.** A fault in a lane's state changes the digest in about 70–78 % of cases for every variant.
  - Faults in the registers a–h were caught every time (19 of 19 across the variants).
  - Most of the misses fall on round-counter, length-byte or pointer dimensions that the computation ignores at that
    moment.
  - A few hit message-schedule words that were no longer needed (in the window, 15 of 18 faults were caught).

Limits:
- one short text for A–D;
- 3 seeds per noise level;
- the obfuscation and float32 rows were tested on 4–5 texts;
- one machine.

## Later results (details in the paper, [`../../paper/main.tex`](../../paper/main.tex))

- **The whole family on a larger sample** (4 texts × 3 seeds, `../experiments/results_<net>_n4.json`): K = 4, 2
  and 1 are exact under B, B2 and E as well. The noise tolerance levels off: activation noise at 10⁻⁷ from K = 4,
  weight noise at 10⁻⁶ from K = 2.
- **Why it levels off.** The one-sided clear removes only positive leftovers, so negative noise piles up in the sum
  and carry dimensions. The variant `--two-sided` (folders `k<K>_ts/`) fixes this and moves the thresholds by about one decade (activation noise
  for K ≤ 2, weight noise for K = 8; at K = 4 the weight-noise level moves on a single run, 12/12 against
  11/12). Failure rates with 40 runs per level (`../experiments/failure_rates/`) show smaller gains where measured:
  about half a decade of weight noise at K = 4, half to one at K = 8, less than half a decade of activation noise at
  K = 2. After
  that, constant indicator dimensions and the phase counter, which are never re-quantised, set the limit. The
  variant `--two-sided --requant` (folders `k<K>_ts_rq/`) snaps them back to exactly 0 or 1 once per loop and gains
  one more decade of activation-noise tolerance for K = 8, 4, 2 (10⁻⁷ / 10⁻⁶ / 10⁻⁵; K = 1 stays at 10⁻⁶ with
  11/12 at 10⁻⁵); weight-noise tolerance is unchanged (`../experiments/results_k<K>_ts_rq_n4.json`). Failure
  rates with 40 runs per level confirm the decade at K = 8 and K = 1.
- **Dense weight noise.** D perturbs only the nonzero weights. With noise on every entry (`../experiments/dense_weight_noise.py`),
  K = 8 and its dense rotation (benchmark level L2) tolerate additive noise of 10⁻¹² (10⁻¹³ × RMS per tensor);
  multiplicative noise 10⁻¹⁰ for K = 8 (zeros stay zero) but 10⁻¹³ for L2.
- **16 bits.** The original family fails in float16 and bfloat16 for every K: the quadratic position lookup and the
  step units of the sums are too sharp. The variant `--bin-pos` (folders `k<K>_bp/`, `k<K>_ts_bp/`) replaces the
  lookup by a binary one. Then K = 4 and 2 are exact in float16, and K = 1 in float16 and bfloat16 (4 short texts;
  on a 600-byte message also K = 1 in bfloat16 and K = 4 in float16; on long messages also K = 4, 2, 1 in float16 and
  K = 1 in bfloat16: 10 messages each of 1,000–1,975 bytes on the RX 7900 XTX, one of 1,975 bytes on the RTX 3060). K = 8 still fails 16 bits.

## Streaming variant (`--stream`, folder `k8_st/`)

One call of the network hashes at most 1,975 bytes (the runner's context holds 2,048 tokens). The streaming variant
hashes a message chunk by chunk, with one runner call per chunk:

```bash
python build_limbs.py --bits 8 --stream                                  # writes k8_st/
python stream_hash.py --net k8_st FILE --blocks 4 --backend torch32       # hash a file; prints the digest
python stream_hash.py --net k8_st --test 0,64,1000,5000 --blocks 1 4      # random messages against hashlib
```

- **Text in, text out.** The text is the chaining value H (64 lowercase hex digits; the IV for the first chunk), the
  number of message bits before the chunk (16 hex digits, a multiple of 512) and the chunk
  ([`stream_tokenizer.py`](stream_tokenizer.py)). The network writes the new chaining value as 64 hex digits, which
  are the first 64 characters of the next call's text. After the last chunk they are the digest.
- **Update or last chunk.** A chunk of a positive multiple of 64 bytes (at most 30 blocks) is an update: its blocks
  are hashed without padding. Any other chunk is the last one and is padded with the total length; after the first
  chunk it must be shorter than 64 bytes. A message whose length is a multiple of 64 therefore ends with an empty
  chunk.
- **What the network does.** The tokenizer only places characters: the hex digits of H go into an extra token field
  on the 64 output slots, those of the count into a second field on workspace tokens 1–16. Their embeddings turn an
  ASCII hex digit into its 4 bits. One initial loop (phase `phI`) before round 0 lets lane i gather bit i of every
  input word (8 heads) and writes it into a–h and H, instead of the IV in the embedding. Two heads bring the count's
  bytes to the length-field tokens, where they are added to the bits of 8 L; they never overlap, because the count
  is a multiple of 512 and a last chunk after the first is shorter than 64 bytes. A block that starts exactly at the
  0x80 token, other than the first block, is skipped; that makes a whole-block chunk an update.
- **What the loop outside does.** [`stream_hash.py`](stream_hash.py) cuts the data into chunks, passes each output
  back in and counts 8 × the bytes already hashed. It does no SHA-256 arithmetic; every call is the runner's
  unchanged forward pass (`looped.forward_numpy` / `forward_torch`).
- **Size.** 10 layers per loop, as K = 8; d_model 453; 25,224 nonzero weights (K = 8: 24,286). The default builds
  stay byte-identical.

Results (random messages, `numpy.random.default_rng([20261128, L, 0])`, the same bytes as message (L, 0) of
`../experiments/random_messages.py`; files in [`../experiments/stream/`](../experiments/stream/), run by
`run_stream_tests.cmd`):

| Test | File | Result |
|---|---|---|
| fused float32 (`torch32`, RTX 3060 Laptop), 16 lengths from 0 to 10,000 B, 1 and 4 blocks per call | `stream_torch32.jsonl` | 32 / 32 correct |
| fused float32, 100,000 B, 8 blocks per call (197 calls, 1,721 s) | `stream_torch32_100000.jsonl` | correct |
| control: fused float32, the whole message in one call, 1,000 / 1,694 / 1,975 B | `stream_torch32_single.jsonl` | correct / **wrong** / **wrong** |
| float64 (`numpy`, CPU), 17 lengths from 0 to 1,000 B, 1, 2 and 4 blocks per call | `stream_numpy.jsonl` | 51 / 51 correct |
| float64 (`numpy`, CPU), the whole message in one call, 3 / 55 / 56 / 130 B | `stream_numpy_single.jsonl` | 4 / 4 correct |

- **Precision independent of the message length.** A call holds at most its chunk plus 73 workspace tokens, so the
  quadratic position lookup keeps the scores of a short message. In one call this network fails in fused float32 at
  1,694 and 1,975 bytes, as K = 8 does from 1,666 bytes on; streamed it is correct on every length tested, up to 100,000 bytes.
- **Time per call** on the RTX 3060 in fused float32: about 2.2 s for 1 block (R = 192), 4.7 s for 4 blocks
  (R = 384), 8.8 s for 8 blocks (R = 640). The total grows linearly with the message length.
- **Not new:** chaining blocks through the chaining value is how SHA-256 is defined. The variant makes the network's
  own text output carry that value from one call to the next.
- **Limits:** one random message per length; 1, 2, 4 and 8 blocks per call tested (up to 30 are allowed); one
  machine.
