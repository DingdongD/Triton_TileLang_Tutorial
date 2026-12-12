"""同一块 GPU、同一组输入，比较三个预分配输出的实现。"""
import torch
import triton
import triton.language as tl
import tilelang
import tilelang.language as T


@triton.jit
def tri(x, y, z, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(z + i, tl.load(x + i) + tl.load(y + i))


@tilelang.jit
def build(N, B):
    @T.prim_func
    def kernel(x: T.Tensor((N,), "float32"),
               y: T.Tensor((N,), "float32"),
               z: T.Tensor((N,), "float32")):
        with T.Kernel(N // B, threads=128) as bx:
            for j in T.Parallel(B):
                i = bx * B + j
                z[i] = x[i] + y[i]
    return kernel


n, block = 2**23, 1024
assert n % block == 0
x, y = torch.randn(2, n, device="cuda")
ref = x + y
z = torch.empty_like(x)
tile = build(n, block)
cases = {
    "PyTorch": lambda: torch.add(x, y, out=z),
    "Triton": lambda: tri[(n // block,)](x, y, z, block),
    "TileLang": lambda: tile(x, y, z),
}
print(torch.cuda.get_device_name(), "N =", n)
for name, run in cases.items():
    z.fill_(float("nan"))
    run()  # 先完成编译，再检查结果
    torch.testing.assert_close(z, ref)
    ms = triton.testing.do_bench(run, warmup=25, rep=100, return_mode="median")
    gbps = 3 * n * x.element_size() / (ms * 1e6)
    print(f"{name:9}  {ms*1000:7.2f} µs  {gbps:7.1f} GB/s")
print("PASS  三种实现均通过校验")
