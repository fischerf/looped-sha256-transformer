#!/usr/bin/env python3
"""Minimal use of an exported model: message bytes in, SHA-256 hex digest out. Needs only numpy and onnxruntime.

  python onnx/example.py "abc"
  python onnx/example.py "abc" --model onnx/models/sha256_original_f64.onnx
"""
import argparse
import hashlib
import os

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("text")
ap.add_argument("--model", default=os.path.join(HERE, "models", "sha256_k8_f64.onnx"))
a = ap.parse_args()

session = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
warning = session.get_modelmeta().custom_metadata_map.get("warning")
if warning:                                   # fragile networks carry a warning in their metadata
    print("WARNING:", warning)
message = a.text.encode("utf-8")
digest, logits, loops = session.run(None, {"message": np.frombuffer(message, dtype=np.uint8)})
hex_digest = bytes(digest).decode("ascii")

print(f"transformer: {hex_digest}   ({int(loops)} loops)")
print(f"hashlib:     {hashlib.sha256(message).hexdigest()}")
