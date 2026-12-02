#!/usr/bin/env node
/* Checks the browser engine in Node: the network's digest against Node's crypto (OpenSSL), and after every loop the
 * registers a..h and H0..H7 read from the bit lanes, and the round counter, against the reference SHA-256.
 *
 *   node docs/html/test_engine.js [--nets k8 k32 k1] [--precision f64 f32] [--quick]
 *   node docs/html/test_engine.js --nist short [long --max-bytes 400] [--nets ...] [--precision ...]
 *
 * --nist runs NIST's CAVP SHA-256 vectors (sha256/experiments/nist/SHA256ShortMsg.rsp, SHA256LongMsg.rsp) instead of
 * the texts: the message bytes go in as bytes, and the digest must equal the one NIST lists (and Node's crypto).
 * --max-bytes skips longer vectors (the cost in JavaScript grows about as n^3).
 */
'use strict';
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const V = require('./engine.js');

const args = process.argv.slice(2);
const opt = (name, def) => {
  const i = args.indexOf(name);
  if (i < 0) return def;
  const out = [];
  for (let k = i + 1; k < args.length && !args[k].startsWith('--'); k++) out.push(args[k]);
  return out;
};
const nets = opt('--nets', ['k8']);
const precisions = opt('--precision', ['f64']);
const quick = args.includes('--quick');

let seed = 12345;
const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
const randText = (len) => Array.from({ length: len }, () => String.fromCharCode(32 + Math.floor(rnd() * 95))).join('');
const TEXTS = quick ? ['abc', ''] : [
  '', 'abc', 'Grüße aus München — 日本語 🙂', 'x'.repeat(55), 'x'.repeat(56), 'y'.repeat(64),
  'The quick brown fox jumps over the lazy dog', randText(119), randText(130)];

// NIST CAVP vectors: [{label, input (Uint8Array), md}] from the .rsp files (Len in bits, Msg and MD in hex)
const nistSets = opt('--nist', []);
const maxBytes = Number((opt('--max-bytes', ['Infinity']))[0]);
const NIST_FILES = { short: 'SHA256ShortMsg.rsp', long: 'SHA256LongMsg.rsp' };
const nistVectors = [];
let nistSkipped = 0;
for (const s of nistSets) {
  const file = path.join(__dirname, '..', '..', 'sha256', 'experiments', 'nist', NIST_FILES[s]);
  const recs = fs.readFileSync(file, 'ascii').split(/\r?\n\s*\r?\n/).map((b) => Object.fromEntries(
    b.split(/\r?\n/).filter((l) => /^\w+ = /.test(l)).map((l) => l.split(' = ').map((x) => x.trim()))));
  let i = 0;
  for (const r of recs) {
    if (r.Len === undefined) continue;
    const len = Number(r.Len) / 8, input = Uint8Array.from(Buffer.from(r.Msg, 'hex').subarray(0, len));
    if (input.length !== len || !Number.isInteger(len)) throw new Error(`bad record in ${file}`);
    if (len <= maxBytes) nistVectors.push({ label: `${s} #${i}`, input, md: r.MD.toLowerCase() });
    else nistSkipped++;
    i++;
  }
}
const CASES = nistSets.length ? nistVectors
  : TEXTS.map((t) => ({ label: '', input: t, md: crypto.createHash('sha256').update(t, 'utf8').digest('hex') }));
if (nistSets.length) console.log(`NIST vectors: ${nistVectors.length} run, ${nistSkipped} longer than ${maxBytes} bytes skipped`);

(async () => {
  // Expected outcome: networks with K >= 16 need float64 and must give a wrong digest in emulated float32 (the
  // paper's finding); every other combination must be correct. Only a deviation from that counts as a failure.
  let fails = 0, nOk = 0, nWrongExpected = 0;
  for (const name of nets) {
    require(path.join(__dirname, `net_${name}.js`));
    const raw = globalThis.SHA_NETS[name];
    for (const prec of precisions) {
      const model = new V.Model(raw, prec);
      for (const { label, input, md } of CASES) {
        const res = await V.run(model, input);
        const want = md;
        if (crypto.createHash('sha256').update(res.tok.bytes).digest('hex') !== want) throw new Error(`reference: ${label}`);
        const ref = V.shaTrace(res.tok.bytes);
        // per loop: loop r is round r % 64 of block floor(r / 64); after the last real block "done" is set
        let firstBad = -1, maxDev = 0;
        const nb = ref.blocks.length;
        for (let r = 0; r < res.R; r++) {
          const s = res.decoded[r], b = Math.floor(r / 64), t = r % 64;
          maxDev = Math.max(maxDev, s.maxDev);
          let ok;
          if (b < nb) {
            const rr = ref.blocks[b].rounds[t];
            ok = s.regs.every((x, k) => x === rr.after[k]) && s.ph === (t + 1) % 64
              && s.H.every((x, k) => x === (t === 63 ? ref.blocks[b].Hout[k] : ref.blocks[b].Hin[k]));
          } else {
            ok = s.H.every((x, k) => x === ref.blocks[nb - 1].Hout[k]) && Math.round(s.done) === 1;
          }
          if (!ok && firstBad < 0) firstBad = r;
        }
        const good = res.digest === want && ref.digest === want && firstBad < 0;
        const expectWrong = prec === 'f32' && raw.meta.bits >= 16;
        const asExpected = expectWrong ? (ref.digest === want && res.digest !== want) : good;
        if (!asExpected) fails++; else if (expectWrong) nWrongExpected++; else nOk++;
        const verdict = !asExpected ? (expectWrong ? 'FAIL (correct, but expected wrong)' : 'FAIL')
          : expectWrong ? 'wrong, as expected' : 'OK  ';
        const L = res.tok.L;
        console.log(`${name} ${prec} ${label ? label.padEnd(10) + ' ' : ''}${String(L).padStart(4)} B  R=${String(res.R).padStart(4)}  `
          + `${verdict}  digest ${res.digest === want ? 'ok' : 'WRONG'}  `
          + `per-loop state ${firstBad < 0 ? 'ok' : 'first mismatch after loop ' + firstBad}  `
          + `max |bit - round(bit)| ${maxDev.toExponential(1)}  ${(res.ms / 1000).toFixed(2)} s`);
      }
    }
  }
  console.log(fails ? `${fails} FAILED (not as expected)`
    : `all as expected: ${nOk} correct` + (nWrongExpected ? `, ${nWrongExpected} wrong as expected (K >= 16 needs float64)` : ''));
  process.exit(fails ? 1 : 0);
})();
