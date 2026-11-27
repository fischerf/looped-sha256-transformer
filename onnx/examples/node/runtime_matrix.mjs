// The runtime matrix of ../../runtime_matrix.py for onnxruntime-node: right digest at every graph-optimization
// level, with 1 or all threads, on the same 17 messages (the fixed suite of check_onnx.py). --defaults runs one cell
// per model instead: a session created without any options, as most users would create it.
//   node runtime_matrix.mjs ../../models/*.onnx [--defaults] [--json out.json]
import { createHash } from "node:crypto";
import { writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import * as ort from "onnxruntime-node";

const enc = (t) => new TextEncoder().encode(t);
const gen = (L) => Uint8Array.from({ length: L }, (_, i) => (i * 7 + 3) % 256);
const SUITE = [enc(""), enc("abc"), enc("Grüße, Welt! €"), enc("日本語のテキスト"),
  enc("The quick brown fox jumps over the lazy dog"),
  ...[1, 54, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128].map(gen)];

const args = process.argv.slice(2);
const j = args.indexOf("--json");
const out = j >= 0 ? args.splice(j, 2)[1] : null;
const d = args.indexOf("--defaults");
const defaults = d >= 0 && args.splice(d, 1).length > 0;
const CELLS = defaults ? [{ threads: "default", level: "default", opts: undefined }]
  : [0, 1].flatMap((threads) => ["all", "extended", "basic", "disabled"].map((level) =>
    ({ threads, level, opts: { intraOpNumThreads: threads, graphOptimizationLevel: level } })));
const version = createRequire(import.meta.url)("onnxruntime-node/package.json").version;
console.log(`onnxruntime-node ${version} (Node ${process.version}, ${process.platform}); ${SUITE.length} messages per cell`);

const rows = [];
for (const model of args) for (const { threads, level, opts } of CELLS) {
  const row = { model: path.basename(model), threads, optimization: level };
  let txt;
  try {
    const s = await ort.InferenceSession.create(model, opts);
    let ok = 0;
    for (const m of SUITE) {
      const o = await s.run({ message: new ort.Tensor("uint8", m, [m.length]) });
      ok += Buffer.from(o.digest.data).toString("ascii") === createHash("sha256").update(m).digest("hex");
    }
    Object.assign(row, { correct: ok, total: SUITE.length });
    txt = `${ok}/${SUITE.length}`;
  } catch (e) {
    row.error = String(e.message ?? e).split("\n")[0].slice(0, 300);
    txt = "ERROR " + row.error.slice(0, 100);
  }
  rows.push(row);
  console.log(`${row.model.padEnd(26)} threads ${threads}  ${level.padEnd(9)} ${txt}`);
}
if (out) writeFileSync(out, JSON.stringify({ runtime: "onnxruntime-node " + version, node: process.version,
  messages: SUITE.length, rows }, null, 1));
