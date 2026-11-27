#!/usr/bin/env python3
"""Record the software and hardware environment of a measurement run.

  python evidence/capture_environment.py <name>        writes evidence/environment/<name>.txt

Run it with each Python interpreter that was used (e.g. the CUDA torch and the ROCm torch environment). It records:
OS, CPU, GPUs and drivers, Python, all installed packages, torch with its CUDA/ROCm build and visible devices, and the
compilers and libraries used by the batch benchmark (hipcc, gcc, OpenSSL). Missing tools are noted, not fatal.
"""
import datetime
import os
import platform
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd, env=None):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env, shell=isinstance(cmd, str))
        return (p.stdout + p.stderr).strip()
    except Exception as e:                                         # noqa: BLE001 - record, do not fail
        return f"(not available: {e})"


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "environment"
    out = []
    add = lambda title, text: out.append(f"## {title}\n{text}\n")
    add("Recorded", datetime.datetime.now().astimezone().isoformat())
    add("Git commit", run(["git", "-C", os.path.join(HERE, ".."), "log", "-1", "--format=%H %ad %s"]))
    add("Git status (uncommitted changes)", run(["git", "-C", os.path.join(HERE, ".."), "status", "--short"]) or "clean")
    add("OS", f"{platform.platform()} | {platform.version()} | {platform.machine()}")
    if sys.platform == "win32":
        add("CPU", run('powershell -NoProfile -Command "Get-CimInstance Win32_Processor | '
                       'Format-List Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed"'))
        add("GPUs (Windows)", run('powershell -NoProfile -Command "Get-CimInstance Win32_VideoController | '
                                  'Format-List Name,DriverVersion,AdapterRAM"'))
        add("Memory", run('powershell -NoProfile -Command "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"'))
    else:
        add("CPU", run(["lscpu"]))
    add("nvidia-smi", run(["nvidia-smi"]) if shutil.which("nvidia-smi") else "(not found)")
    hipinfo = shutil.which("hipInfo") or os.path.join(os.path.dirname(sys.executable), "hipInfo.exe")
    add("hipInfo", run([hipinfo], env=dict(os.environ, HIP_VISIBLE_DEVICES="0"))[:6000]
        if os.path.exists(hipinfo) else "(not found)")
    add("Python", f"{sys.version}\nexecutable: {sys.executable}")
    add("pip freeze", run([sys.executable, "-m", "pip", "freeze"]))
    torch_probe = ("import torch, json; print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda, "
                   "'hip': getattr(torch.version, 'hip', None), 'available': torch.cuda.is_available(), "
                   "'devices': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}))")
    add("torch (GPU 0 visible)", run([sys.executable, "-c", torch_probe],
                                     env=dict(os.environ, CUDA_VISIBLE_DEVICES="0", HIP_VISIBLE_DEVICES="0")))
    add("numpy", run([sys.executable, "-c", "import numpy; numpy.show_config()"])[:4000])
    hipcc = os.path.join(os.path.dirname(sys.executable), "hipcc.exe")
    add("hipcc", run([hipcc, "--version"]) if os.path.exists(hipcc) else "(not in this environment)")
    gcc_bin = r"C:\msys64\ucrt64\bin"
    add("gcc (MSYS2 ucrt64)", run([os.path.join(gcc_bin, "gcc.exe"), "--version"])
        if os.path.exists(os.path.join(gcc_bin, "gcc.exe")) else "(not found)")
    add("OpenSSL (MSYS2 ucrt64)", run([os.path.join(gcc_bin, "openssl.exe"), "version", "-a"])
        if os.path.exists(os.path.join(gcc_bin, "openssl.exe")) else "(not found)")
    add("Environment variables (GPU selection)",
        "\n".join(f"{k}={os.environ.get(k)}" for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")))
    os.makedirs(os.path.join(HERE, "environment"), exist_ok=True)
    path = os.path.join(HERE, "environment", f"{name}.txt")
    open(path, "w", encoding="utf-8").write(redact("\n".join(out)))
    print("wrote", path)


def redact(text):
    """Keep user names out of the record: the home path, and the account of editable installs from a git host
    (pip freeze lists them as '-e git+https://host/<account>/...' or '-e git+ssh://git@host/<account>/...')."""
    home = os.path.expanduser("~")
    for h in {home, home.replace("\\", "/"), home.replace("\\", "\\\\")}:
        text = text.replace(h, "~")
    return re.sub(r"(-e git\+[a-z]+://[^/\s]+/)[^/\s]+/", r"\1<redacted>/", text)


if __name__ == "__main__":
    main()
