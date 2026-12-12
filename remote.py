"""Single-file SSH transport shared by the desktop and the CLI."""
import argparse
import base64
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zlib

ROOT = Path(__file__).resolve().parent
DEFAULTS = dict(host="", port="22", gpu="0", timeout="300",
                python="~/.local/share/kernel-lab/venv/bin/python",
                cuda="/usr/local/cuda")


def command(settings, source):
    cfg = {**DEFAULTS, **settings}
    if not re.fullmatch(r"(?:[\w.][\w.-]*@)?[a-zA-Z0-9][\w.-]*", cfg["host"], re.ASCII):
        raise ValueError("请输入 用户名@主机 或 SSH 配置别名")
    if not cfg["port"].isdigit() or not 1 <= int(cfg["port"]) <= 65535:
        raise ValueError("端口范围为 1 至 65535")
    if not re.fullmatch("[0-9]{1,3}", cfg["gpu"]):
        raise ValueError("请输入单张 GPU 的编号")
    if not cfg["timeout"].isdigit() or not 1 <= int(cfg["timeout"]) <= 3600:
        raise ValueError("时限范围为 1 至 3600 秒")
    if not all(cfg[k].startswith(("/", "~/")) for k in ("python", "cuda")):
        raise ValueError("远程路径须以 / 或 ~/ 开头")
    ssh = shutil.which("ssh")
    if not ssh:
        raise ValueError("未找到 OpenSSH 客户端")
    code = base64.b64encode(zlib.compress((ROOT / "runtime/worker.py").read_bytes())).decode()
    runner = f"""python3 -c 'import base64,zlib;exec(zlib.decompress(base64.b64decode("{code}")))'"""
    args = [ssh, "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=2", "-p", cfg["port"], cfg["host"], runner]
    data = dict(source=source, gpu=cfg["gpu"], python=cfg["python"],
                cuda=cfg["cuda"], timeout=int(cfg["timeout"]))
    return args, json.dumps(data).encode() + b"\n"


def run(settings, path):
    args, payload = command(settings, path.read_text(encoding="utf-8-sig"))
    with subprocess.Popen(args, stdin=subprocess.PIPE) as job:
        try:
            job.stdin.write(payload)
            job.stdin.flush()
            return job.wait(timeout=int(settings.get("timeout", "300")) + 40)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            job.stdin.close()
            try:
                job.wait(timeout=4)
            except subprocess.TimeoutExpired:
                job.kill()
            return 130
        except BrokenPipeError:
            return job.wait() or 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="在 SSH 主机上运行独立 Python 文件")
    parser.add_argument("files", type=Path, nargs="+")
    for key, value in DEFAULTS.items():
        parser.add_argument("--" + key, default=value, required=(key == "host"))
    config = vars(parser.parse_args())
    failed = 0
    for script in config.pop("files"):
        scripts = sorted(script.rglob("[0-9][0-9]_*.py"), key=lambda p: p.name) if script.is_dir() else [script]
        if not scripts:
            parser.error(f"未找到实验文件 {script}")
        for path in scripts:
            print(">>>", path.name, flush=True)
            status = run(config, path)
            if status in (130, 255):
                sys.exit(status)
            failed |= bool(status)
    sys.exit(failed)
