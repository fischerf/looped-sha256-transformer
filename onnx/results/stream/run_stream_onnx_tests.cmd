@echo off
rem Tests of the streaming ONNX models (export_onnx.py --net sha256/limbs/k8_st), 2026-11-28. Run from this folder.
rem ONNX Runtime on the CPU (the onnx venv), default threads. Random messages as in sha256/experiments/stream/.
set P=%USERPROFILE%\.venvs\onnx\Scripts\python.exe
set S=..\..\stream_onnx.py
set M=..\..\models
"%P%" -u %S% --model %M%\sha256_k8_stream_f32.onnx --test 0,1,55,56,63,64,65,119,120,127,128,129,191,192,1000,1694,1975,2000,5000,10000 --blocks 1 2 --json stream_onnx_f32.jsonl > log_stream_onnx_f32.txt 2>&1
"%P%" -u %S% --model %M%\sha256_k8_stream_f32.onnx --test 2000 --blocks 30 --json stream_onnx_f32_30blocks.jsonl > log_stream_onnx_f32_30blocks.txt 2>&1
"%P%" -u %S% --model %M%\sha256_k8_stream_f64.onnx --test 0,1,55,56,63,64,65,119,120,127,128,129,191,192,1000,1975 --blocks 2 --json stream_onnx_f64.jsonl > log_stream_onnx_f64.txt 2>&1
"%P%" -u %S% --model %M%\sha256_k8_stream_f32.onnx --test 100000 --blocks 2 --json stream_onnx_f32_100000.jsonl > log_stream_onnx_f32_100000.txt 2>&1
echo done > DONE.txt
