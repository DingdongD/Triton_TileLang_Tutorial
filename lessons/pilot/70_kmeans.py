"""K-Means 最近中心分配 · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def assign(x, centers, labels, C: tl.constexpr, D: tl.constexpr):
    r = tl.program_id(0)
    i, j = tl.arange(0, C), tl.arange(0, D)
    point = tl.load(x + r*D + j)
    prototypes = tl.load(centers + i[:, None]*D + j[None, :])
    delta = prototypes - point[None, :]
    dist = tl.sum(delta*delta, axis=1)
    tl.store(labels + r, tl.argmin(dist, axis=0))


torch.manual_seed(70)
for n, c, d in [(5, 4, 8), (97, 16, 32)]:
    x = torch.randn((n, d), device="cuda")
    centers = torch.randn((c, d), device="cuda")
    centers[0] = centers[1] = x[0]  # 距离并列，选小下标。
    labels = torch.empty(n, dtype=torch.int32, device="cuda")
    assign[(n,)](x, centers, labels, c, d)
    ref = (x[:, None] - centers).square().sum(-1).argmin(-1)
    print("样本数", n, "前五个标签", labels[:5].tolist())
    torch.testing.assert_close(labels, ref.int())
print("PASS  K-Means 最近中心分配")
