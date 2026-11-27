// Minimal use of an exported model from JavaScript (Node.js): message bytes in, SHA-256 hex digest out.
//   cd onnx/examples/node && npm install && node index.mjs "abc" [../../models/sha256_k8_f64.onnx]
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import path from "node:path";
import * as ort from "onnxruntime-node";

const here = path.dirname(fileURLToPath(import.meta.url));
const text = process.argv[2] ?? "abc";
const model = process.argv[3] ?? path.join(here, "..", "..", "models", "sha256_k8_f64.onnx");

const session = await ort.InferenceSession.create(model);
const message = new TextEncoder().encode(text);                      // UTF-8 bytes
const out = await session.run({ message: new ort.Tensor("uint8", message, [message.length]) });
const digest = Buffer.from(out.digest.data).toString("ascii");

console.log(`transformer: ${digest}   (${out.loops.data[0]} loops)`);
console.log(`node:crypto: ${createHash("sha256").update(message).digest("hex")}`);
