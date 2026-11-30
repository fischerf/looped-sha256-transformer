@echo off
rem Robustness tests of the re-quantised networks k*_ts_rq (build_limbs.py --two-sided --requant), 2026-11-30.
rem Run from this folder. CPU only (numpy), one network after another; set R x 3 seeds, as for k*_ts.
set CUDA_VISIBLE_DEVICES=-1
set PYTHONIOENCODING=utf-8
python -u robustness.py --net ../limbs/k8_ts_rq --texts 4 --trials 0 --workers 8 --out results_k8_ts_rq_n4.json > log_k8_ts_rq_n4.txt 2>&1
python -u robustness.py --net ../limbs/k4_ts_rq --texts 4 --trials 0 --workers 8 --out results_k4_ts_rq_n4.json > log_k4_ts_rq_n4.txt 2>&1
python -u robustness.py --net ../limbs/k2_ts_rq --texts 4 --trials 0 --workers 8 --out results_k2_ts_rq_n4.json > log_k2_ts_rq_n4.txt 2>&1
python -u robustness.py --net ../limbs/k1_ts_rq --texts 4 --trials 0 --workers 8 --out results_k1_ts_rq_n4.json > log_k1_ts_rq_n4.txt 2>&1
echo done > DONE_requant.txt
