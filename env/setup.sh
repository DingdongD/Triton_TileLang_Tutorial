#!/usr/bin/env bash
# Linux x86_64 / NVIDIA. Run from this directory with bash setup.sh.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
base="$HOME/.local/share/kernel-lab"
v="$base/venv"
for bin in uv gcc g++ nvidia-smi; do
    command -v "$bin" >/dev/null || { echo "Missing: $bin"; exit 1; }
done
cuda="${CUDA_HOME:-/usr/local/cuda}"
test -x "$cuda/bin/nvcc" || { echo "Set CUDA_HOME to a CUDA 12 toolkit"; exit 1; }
mkdir -p "$base"
cxx=${CXX:-$(command -v g++)}
if (( $("$cxx" -dumpversion | cut -d. -f1) < 10 )); then
    # Ubuntu 20.04 has GCC 9 by default. Unpack packages without sudo.
    cxx="$base/gcc10/usr/bin/g++-10"
    if [[ ! -x "$cxx" ]]; then
        mkdir -p "$base/gcc10"
        (
            cd "$base/gcc10"
            apt-get download g++-10 gcc-10 cpp-10 libstdc++-10-dev libgcc-10-dev
            for package in ./*.deb; do dpkg-deb -x "$package" .; done
        )
    fi
fi
if [[ ! -e "$v" ]]; then
    uv venv --python 3.11 "$v"
fi
"$v/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 11)'
uv pip install --python "$v/bin/python" -r requirements-gpu.txt -c requirements-linux.lock
uv pip check --python "$v/bin/python"
driver=$(ldconfig -p | awk '/libcuda.so.1 .*x86-64/ && !found {print $NF;found=1}')
if [[ -n "$driver" && ! -e "$v/lib/libcuda.so" ]]; then
    ln -s "$driver" "$v/lib/libcuda.so"
fi
# Keep the linker and toolkit defaults scoped to this venv.
"$v/bin/python" - "$cuda" "$cxx" <<'PY'
from pathlib import Path
import sys
lib = Path(sys.prefix) / "lib"
path = lib / "python3.11/site-packages/kernel_lab.pth"
path.write_text(
    f'import os; os.environ.setdefault("CUDA_HOME", {sys.argv[1]!r}); '
    f'os.environ.setdefault("CXX", {sys.argv[2]!r}); '
    f'os.environ["LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys([{str(lib)!r}] + '
    'list(filter(None, os.environ.get("LIBRARY_PATH", "").split(os.pathsep)))))\n'
)
PY
"$v/bin/python" -c 'import torch, triton, tilelang; print(torch.cuda.get_device_name(), torch.__version__, triton.__version__, tilelang.__version__)'
echo "$v/bin/python"
