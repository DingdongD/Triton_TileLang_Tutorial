"""确认当前解释器、CUDA 和两套 DSL。"""
import sys
import torch
import triton
import tilelang

print("Python", sys.version.split()[0], "| PyTorch", torch.__version__)
print("Triton", triton.__version__, "| TileLang", tilelang.__version__)
assert torch.cuda.is_available(), "没有可用的 CUDA 设备"
print("GPU", torch.cuda.get_device_name(), "| CUDA runtime", torch.version.cuda)
x = torch.arange(6, device="cuda", dtype=torch.float32).reshape(2, 3)
print("shape", tuple(x.shape), "stride", x.stride())
print("x + 1 =", (x + 1).tolist())
assert (x + 1).sum().item() == 21
print("PASS  CUDA 张量计算通过")
