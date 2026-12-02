@echo off
rem Failure rates of the noise tests on a half-decade grid, 10 seeds x 4 texts per level, 2026-12-01.
rem Run from this folder. CPU only (numpy, 8 worker processes); resumable: finished levels are skipped.
rem To stop after the current level: create the file failure_rates\STOP (delete it before resuming).
set PYTHONIOENCODING=utf-8
python -u failure_rates.py --workers 8 >> failure_rates\log_failure_rates.txt 2>> failure_rates\log_failure_rates_stderr.txt
echo exit code %errorlevel% >> failure_rates\log_failure_rates.txt
