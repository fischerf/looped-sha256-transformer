@echo off
rem NIST CAVP SHA-256 vectors (ShortMsg, LongMsg) through the runner's own forward pass, 2026-12-01.
rem Run from sha256\experiments. Everything on the RTX 3060, one job after another. Resumable: rerun to continue.
set N=nist_vectors.py
set R=nist\results
set CUDA_VISIBLE_DEVICES=0
if not exist %R% mkdir %R%
python -u %N% --net .. --backend torch64 --sets short long --out %R%\original_torch64.jsonl > %R%\log_original_torch64.txt 2>&1
python -u %N% --net .. --backend torch32 --sets short --out %R%\original_torch32.jsonl > %R%\log_original_torch32.txt 2>&1
python -u %N% --net ../limbs/k8 --backend torch32 --sets short long --out %R%\k8_torch32.jsonl > %R%\log_k8_torch32.txt 2>&1
python -u %N% --net ../limbs/k8_bp --backend torch32 --sets short long --out %R%\k8_bp_torch32.jsonl > %R%\log_k8_bp_torch32.txt 2>&1
python -u %N% --net ../limbs/k8_st --stream --blocks 4 --backend torch32 --sets short long --out %R%\k8_st_torch32_4blocks.jsonl > %R%\log_k8_st_torch32_4blocks.txt 2>&1
rem K = 8 in float64: ShortMsg only (2026-12-02); LongMsg not run. The k8_st line above was stopped after 21 LongMsg vectors and resumed on 2026-12-02 (all 64 run).
python -u %N% --net ../limbs/k8 --backend torch64 --sets short --out %R%\k8_torch64.jsonl > %R%\log_k8_torch64.txt 2>&1
echo done > %R%\DONE.txt
