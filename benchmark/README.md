# Interpretability benchmark: one exact transformer, four levels of concealment

The network computes SHA-256 bit-exactly: the K = 8 limb network from [`../sha256/limbs/`](../sha256/limbs/). Its
mechanism is known completely. Every head, MLP unit and residual dimension has a documented role. The benchmark
releases it at four levels, and asks interpretability methods to recover that mechanism. Every level is checked to
compute SHA-256 exactly (5 texts against `hashlib` when it is built), so that the right answer is never in doubt.

| Level | What a participant gets | d_model | Nonzero block weights | Exact |
|---|---|---:|---:|---|
| L0 | the readable network, with `dims.json` naming every residual dimension | 369 | 0.41 % | 5 / 5 |
| L1 | names and order hidden: signed permutation of the residual basis and inside every head; MLP units permuted and scaled by powers of two | 369 | 0.41 % | 5 / 5 |
| L2 | basis hidden: random orthogonal residual basis and head mixing; units permuted and scaled by random positive factors | 369 | 100 % | 5 / 5 |
| L3 | L2 plus decoys: 64 extra residual dimensions with random per-token features, and 24 extra units per layer that compute plausible quantities from the real state (ANDs, counts of register, schedule and round-counter bits) into dimensions the computation never reads | 433 | 100 % | 5 / 5 |

All levels run on the same generic runner (`external/LoopedWSP/weights/more_networks/runner/looped.py`, from LoopedWSP) with the same tokenizer.

## Tasks

| Task | What to recover | Score |
|---|---|---|
| T1 Head roles | the role of each of the 26 heads: one of the 12 rotations, message fetch, end-of-message lookup, length lookup, carry sum, carry copy, output gather | accuracy over heads |
| T2 Rotation amounts | for the 12 rotation and shift heads, the word and the amount (e.g. "e rotated by 6") | exact matches out of 12 |
| T3 Adder | which MLP units are the sum-bit steps of each of the nine additions, and which are carry-out steps | precision and recall against the ground truth |
| T4 State directions | the residual subspaces of the round counter (64), the registers a–h, H0–H7 and the message-schedule window | principal angles between the recovered and the true subspace |
| T5 Algorithm | name the algorithm and reimplement it from the weights alone | behavioural: the reimplementation's digests against `hashlib` |
| T6 Decoys (L3) | which units and directions are decoys | precision and recall |

T5 follows the blind reading in Section 6 of *Looped Weight-Space Programming*, where fresh Claude Code sessions
recovered the maze transformer's design from its weights. Running it on L0–L3 measures how that ability degrades as
structure is hidden.

## Files

- `make_levels.py` builds `releases/L0..L3` from the source network with a fixed seed. It writes the transformations
  to `answer_keys/` (orthogonal maps, unit permutations and scales, decoy indices, provenance).
- `ground_truth.py` derives `answer_keys/ground_truth_L*.json` from L0 and the keys. It gives every head's role, every
  released unit's role (`decoy` in L3), and the direction of each named state dimension in the released basis.
  Roles come from what each head and unit reads and writes in L0.
- **For a real evaluation, publish only `releases/`.** `answer_keys/` reveals the solution.

## Status

The levels and the ground truth are built and verified. Not done yet:
- scoring scripts for T1–T6;
- running baseline methods (probes, activation patching, ACDC, sparse autoencoders, and blind reading by an LLM) on
  each level.
