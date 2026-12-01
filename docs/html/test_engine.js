#!/usr/bin/env node
/* Checks the browser engine in Node: the network's digest against Node's crypto (OpenSSL), and after every loop the
 * registers a..h and H0..H7 read from the bit lanes, and the round counter, against the reference SHA-256.
 *
 *   node docs/html/test_engine.js [--nets k8 k32 k1] [--precision f64 f32] [--quick]
 */
'use strict';
const crypto = require('crypto');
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

(async () => {
  // Expected outcome: networks with K >= 16 need float64 and must give a wrong digest in emulated float32 (the
  // paper's finding); every other combination must be correct. Only a deviation from that counts as a failure.
  let fails = 0, nOk = 0, nWrongExpected = 0;
  for (const name of nets) {
    require(path.join(__dirname, `net_${name}.js`));
    const raw = globalThis.SHA_NETS[name];
    for (const prec of precisions) {
      const model = new V.Model(raw, prec);
      for (const text of TEXTS) {
        const res = await V.run(model, text);
        const want = crypto.createHash('sha256').update(text, 'utf8').digest('hex');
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
        console.log(`${name} ${prec} ${String(L).padStart(4)} B  R=${String(res.R).padStart(4)}  `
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
