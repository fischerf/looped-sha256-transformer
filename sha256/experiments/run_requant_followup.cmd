@echo off
rem Follow-up of run_requant_tests.cmd, 2026-11-30. Run from this folder; waits for DONE_requant.txt (the K = 1 run).
rem 1) Where the third activation-noise plateau of k2_ts_rq comes from (sigma 1e-4, where every run fails), 2) the
rem binary lookup with K = 4 in float16 on a 600-byte message (CPU). One job after another.
:wait
if exist DONE_requant.txt goto run
ping -n 31 127.0.0.1 >nul
goto wait
:run
set CUDA_VISIBLE_DEVICES=-1
set PYTHONIOENCODING=utf-8
python -u noise_probe.py --net ../limbs/k2_ts_rq --sigma 1e-4 > log_noise_probe_k2_ts_rq.txt 2>&1
python -u noise_probe.py --net ../limbs/k2_ts_rq --sigma 1e-4 --detail > log_noise_probe_k2_ts_rq_detail.txt 2>&1
python -u precision_ladder.py --limbs k4_bp --lengths 600 --dtypes float16 > log_precision_ladder_bp_long_k4.txt 2>&1
echo done > DONE_followup.txt
