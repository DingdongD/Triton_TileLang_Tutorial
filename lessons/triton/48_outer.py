"""外积与二维广播"""
import torch
import triton
import triton.language as tl


@triton.jit
def outer(x, y, z, m, n, B: tl.constexpr):
    i = tl.program_id(0)*B + tl.arange(0,B)
    j = tl.program_id(1)*B + tl.arange(0,B)
    a = tl.load(x+i, i < m, 0.)
    b = tl.load(y+j, j < n, 0.)
    pos = i[:, None]*n + j[None, :]
    tl.store(z+pos, a[:, None]*b[None, :], (i[:, None]<m) & (j[None, :]<n))


for m,n in [(1,1), (37,59), (128,256)]:
    x, y = torch.randn(m,device="cuda"), torch.randn(n,device="cuda")
    out = torch.empty((m,n),device="cuda")
    outer[(triton.cdiv(m,32), triton.cdiv(n,32))](x,y,out,m,n,32)
    torch.testing.assert_close(out, torch.outer(x,y))
    print("输出", tuple(out.shape))
print("PASS  外积与二维广播")
