"""Remote supervisor. Runs under Linux with the standard library only."""
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time


def main():
    request = json.loads(sys.stdin.buffer.readline())
    python = Path(request["python"]).expanduser()
    if not python.is_file():
        print("找不到远端解释器，请在连接设置中检查路径。", flush=True)
        return 2
    env = os.environ.copy()
    cuda = os.path.expanduser(request["cuda"])
    env.update(CUDA_VISIBLE_DEVICES=request["gpu"], CUDA_HOME=cuda,
               PYTHONNOUSERSITE="1", PYTHONUTF8="1",
               PATH=f"{python.parent}:{cuda}/bin:" + env["PATH"])
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory(prefix="kernellab-") as folder:
        file = Path(folder) / "experiment.py"
        file.write_text(request["source"], encoding="utf-8")
        proc = subprocess.Popen(
            [str(python), "-u", file.name], cwd=folder, env=env,
            stdin=subprocess.DEVNULL, start_new_session=True,
        )
        deadline = time.monotonic() + request["timeout"]
        try:
            while proc.poll() is None:
                if time.monotonic() >= deadline:
                    print("超过运行时限，已终止。", flush=True)
                    return 124
                # The client holds stdin open for the life of the job.
                if select.select([sys.stdin], [], [], 0.25)[0]:
                    return 130
            return proc.returncode if proc.returncode >= 0 else 128 - proc.returncode
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


if __name__ == "__main__":
    sys.exit(main())
