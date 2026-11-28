@echo off
rem Tests of the streaming network k8_st (build_limbs.py --stream), 2026-11-28. Run from this folder.
rem float32 with the runner's fused GPU attention (torch32) on the RTX 3060, then float64 (numpy) on the CPU.
set S=..\..\limbs\stream_hash.py
set CUDA_VISIBLE_DEVICES=0
python -u %S% --net k8_st --backend torch32 --test 0,1,55,56,63,64,65,119,120,128,1000,1694,1975,2000,5000,10000 --blocks 1 4 --out stream_torch32.jsonl > log_stream_torch32.txt 2>&1
python -u %S% --net k8_st --backend torch32 --test 100000 --blocks 8 --out stream_torch32_100000.jsonl > log_stream_torch32_100000.txt 2>&1
python -u %S% --net k8_st --backend torch32 --test 1000,1694,1975 --single --out stream_torch32_single.jsonl > log_stream_torch32_single.txt 2>&1
set CUDA_VISIBLE_DEVICES=-1
python -u %S% --net k8_st --backend numpy --test 0,1,55,56,63,64,65,119,120,127,128,129,191,192,200,640,1000 --blocks 1 2 4 --out stream_numpy.jsonl > log_stream_numpy.txt 2>&1
python -u %S% --net k8_st --backend numpy --test 3,55,56,130 --single --out stream_numpy_single.jsonl > log_stream_numpy_single.txt 2>&1
echo done > DONE.txt
