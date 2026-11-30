@echo off
rem Binary lookup in 16 bits on long messages, RX 7900 XTX (torch ROCm, precision_ladder.py --device cuda), 2026-11-30.
rem Run from this folder. Segments of under 20 minutes with 1-minute cooling pauses (the card runs hot).
rem 1) validation against the CPU: set L for k8_bp k4_bp k2_bp k1_bp, and the two 600-byte cells;
rem 2) 10 lengths from 1,000 to 1,975 bytes (one message each, seeded by its length) per cell predicted exact;
rem 3) the two controls predicted to fail, at 1,975 bytes.
set HIP_VISIBLE_DEVICES=0
set CUDA_VISIBLE_DEVICES=0
set PYTHONIOENCODING=utf-8
set PY="%USERPROFILE%\.venvs\torch-rocm\Scripts\python.exe" -u precision_ladder.py --device cuda --out precision_ladder_xtx.json
set LONG=1000 1108 1217 1325 1433 1542 1650 1758 1867 1975
%PY% --limbs k8_bp k4_bp k2_bp k1_bp > log_precision_ladder_xtx_validation.txt 2>&1
%PY% --limbs k1_bp --lengths 600 --dtypes bfloat16 >> log_precision_ladder_xtx_validation.txt 2>&1
%PY% --limbs k4_bp --lengths 600 --dtypes float16 >> log_precision_ladder_xtx_validation.txt 2>&1
ping -n 61 127.0.0.1 >nul
%PY% --limbs k4_bp --lengths %LONG% --dtypes float16 > log_precision_ladder_xtx_long.txt 2>&1
ping -n 61 127.0.0.1 >nul
%PY% --limbs k2_bp --lengths %LONG% --dtypes float16 >> log_precision_ladder_xtx_long.txt 2>&1
ping -n 61 127.0.0.1 >nul
%PY% --limbs k1_bp --lengths %LONG% --dtypes float16 >> log_precision_ladder_xtx_long.txt 2>&1
ping -n 61 127.0.0.1 >nul
%PY% --limbs k1_bp --lengths %LONG% --dtypes bfloat16 >> log_precision_ladder_xtx_long.txt 2>&1
ping -n 61 127.0.0.1 >nul
%PY% --limbs k8_bp --lengths 1975 --dtypes float16 >> log_precision_ladder_xtx_long.txt 2>&1
%PY% --limbs k4_bp --lengths 1975 --dtypes bfloat16 >> log_precision_ladder_xtx_long.txt 2>&1
echo done > DONE_xtx16.txt
