"""C[M,N] = A[M,K] @ B[K,N]，输入连续，FP32 累加。"""
import torch
import triton
import triton.language as tl


@triton.jit
def mm(a, b, c, M, N, K, S: tl.constexpr):
    r = tl.program_id(0) * S + tl.arange(0, S)
    j = tl.program_id(1) * S + tl.arange(0, S)
    acc = tl.zeros((S, S), tl.float32)
    for t in range(0, tl.cdiv(K, S)):
        k = t * S + tl.arange(0, S)
        x = tl.load(a + r[:, None] * K + k[None, :],
                    (r[:, None] < M) & (k[None, :] < K), other=0.)
        y = tl.load(b + k[:, None] * N + j[None, :],
                    (k[:, None] < K) & (j[None, :] < N), other=0.)
        acc = tl.dot(x, y, acc)
    tl.store(c + r[:, None] * N + j[None, :], acc,
             (r[:, None] < M) & (j[None, :] < N))


torch.manual_seed(1)
S = 32
for m, n, k in [(128, 128, 64), (67, 99, 45)]:
    a = torch.randn(m, k, device="cuda", dtype=torch.float16)
    b = torch.randn(k, n, device="cuda", dtype=torch.float16)
    c = torch.empty(m, n, device="cuda")
    grid = (triton.cdiv(m, S), triton.cdiv(n, S))
    mm[grid](a, b, c, m, n, k, S)
    ref = a.float() @ b.float()
    torch.testing.assert_close(c, ref, atol=2e-4, rtol=1e-4)
    print(f"M N K = {m} {n} {k}  max error={(ref-c).abs().max().item():.2e}")
print("PASS  分块矩阵乘")
