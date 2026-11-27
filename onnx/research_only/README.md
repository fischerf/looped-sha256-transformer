# Research only: the fragile original network

> **Do not use this model to compute hashes.** It gives wrong SHA-256 digests in ONNX Runtime with its default
> threading. To compute SHA-256 with the transformer, use [`../models/sha256_k8_f64.onnx`](../models/) (or
> `sha256_k8_f32.onnx`).

`sha256_original_f64_FRAGILE_not_for_use.onnx` is the original network (`sha256/build.py`) in float64. It is here only
so that the finding can be reproduced:

- With ONNX Runtime 1.32.0 (Python, CPU, default settings) it is wrong on 8 of 119 test messages, all of them
  two-block messages of 56 to 85 bytes. A second run fails on the same 8.
- With one intra-op thread it is correct on all 117 messages of 300 bytes or less.
- In onnxruntime-node 1.31.1 with default options it is wrong on all 17 messages of the fixed suite: that runtime
  fuses the query product and the division by √dk into one `FusedMatMul`, and the fused kernel rounds differently.
- The K = 8 network, exported the same way, is correct on all 119 in float64 and in float32.

The original network has no numerical headroom: its paired ReLU step units cancel pre-activations of up to about
10¹¹, so one rounding step in a different place can flip a bit. A runtime that splits a matrix product across threads
changes the order of the additions; float64 does not prevent that. The paper describes this network's fragility
(Section "The straightforward construction is exact, but fragile") and the ONNX result (Section "The limb dial").

The file carries the warning itself: in its metadata (`warning`) and at the start of its description (`doc_string`),
which tools such as Netron show.

Reproduce:

```bash
python onnx/check_onnx.py onnx/research_only/sha256_original_f64_FRAGILE_not_for_use.onnx              # 16/17 on our machine
python onnx/check_onnx.py onnx/research_only/sha256_original_f64_FRAGILE_not_for_use.onnx --threads 1  # 17/17 on our machine
```

The full runs, and how this file relates to the name under which they were made, are described in
[`../README.md`](../README.md) (section "Measured").
