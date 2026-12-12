"""Split-K 矩阵乘"""
import torch
import triton
import triton.language as tl


@triton.jit
def split(a, b, c, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    # 第三维的每一个块只计算一段 K，通过原子加合并到同一输出。
    i = tl.program_id(0)*B + tl.arange(0,B)
    j = tl.program_id(1)*B + tl.arange(0,B)
    k = tl.program_id(2)*B + tl.arange(0,B)
    x = tl.load(a + i[:,None]*K + k[None,:], k[None,:]<K, 0.)
    y = tl.load(b + k[:,None]*N + j[None,:], k[:,None]<K, 0.)
    tl.atomic_add(c + i[:,None]*N + j[None,:], tl.dot(x,y))


torch.manual_seed(49)
m,n,k,b = 64,32,197,32
assert m % b == n % b == 0
x = torch.randn(m,k,device="cuda",dtype=torch.float16)
y = torch.randn(k,n,device="cuda",dtype=torch.float16)
out = torch.zeros((m,n),device="cuda")
split[(m//b,n//b,triton.cdiv(k,b))](x,y,out,m,n,k,b)
ref = x.float() @ y.float()
torch.testing.assert_close(out,ref,atol=2e-4,rtol=1e-4)
print("K 分块数", triton.cdiv(k,b), "最大误差", (out-ref).abs().max().item())
print("PASS  Split-K 矩阵乘")
