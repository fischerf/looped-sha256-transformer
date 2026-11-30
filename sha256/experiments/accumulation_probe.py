#!/usr/bin/env python3
"""How torch sums a 16-bit matrix product here: in a 16-bit or in a float32 accumulator?

  python accumulation_probe.py          (CPU, and the GPU if CUDA is visible)

The precision ladder (precision_ladder.py) stores every weight, activation and score in the given format; this checks
what happens inside its matrix products. One product of length 1,001 (2048 followed by 1,000 ones) is compared with a
sum that rounds to 16 bits after every addition.
"""
import torch

# 2048 followed by 1,000 ones: with a 16-bit accumulator 2048 + 1 rounds back to 2048 (float16 spacing at 2048 is 2,
# bfloat16 spacing is 16), with a float32 accumulator the sum is 3048 (then rounded to the output format).
devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
for dev in devs:
    name = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"
    for dt in (torch.float16, torch.bfloat16):
        x = torch.ones(1, 1001, dtype=dt, device=dev)
        x[0, 0] = 2048
        w = torch.ones(1001, 1, dtype=dt, device=dev)
        mm = (x @ w).item()
        sm = x.sum().item()
        seq = torch.tensor(0.0, dtype=dt, device=dev)
        for v in x[0]:
            seq = seq + v
        print(f"{name:24s} {str(dt):15s} matmul {mm:7.0f}  sum {sm:7.0f}  sequential-16-bit {seq.item():7.0f}")
print("torch", torch.__version__, "allow_fp16_reduced_precision_reduction",
      torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
      "allow_bf16_reduced_precision_reduction", torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
