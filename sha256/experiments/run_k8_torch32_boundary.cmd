@echo off
rem Where K = 8 starts to fail with the runner's fused float32 GPU attention (torch32) on the RTX 3060, 2026-11-30.
rem Known: correct up to 1,600 bytes, wrong from 1,694 bytes. Here one random message for every length 1,601-1,693.
rem Run from this folder. Same script, seed and backend as k8_torch32_samples.jsonl (plan rtx-float32).
set CUDA_VISIBLE_DEVICES=0
set PYTHONIOENCODING=utf-8
python -u random_messages.py --net ../limbs/k8 --backend torch32 --lengths 1601-1693 --reps 1 --out random_messages/k8_torch32_boundary.jsonl > random_messages/log_k8_torch32_boundary.txt 2>&1
echo done > DONE_boundary.txt
