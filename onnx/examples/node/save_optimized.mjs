// Save the graph as onnxruntime-node optimizes it at the level "extended" (input for ../../fusion_probe.py).
//   node save_optimized.mjs <model.onnx> <optimized.onnx>
import * as ort from "onnxruntime-node";

await ort.InferenceSession.create(process.argv[2],
  { graphOptimizationLevel: "extended", optimizedModelFilePath: process.argv[3] });
console.log(`saved ${process.argv[3]}`);
