# KDA 算子阅读与实验对照

[KDA 课程](../lessons/kda/) · [其他算子](../lessons/pilot/) · [入门白板](../lessons/syntax/) · [实测](validation.md)

KDA 有两种常见含义。[NVlabs/kda 的 main](https://github.com/NVlabs/kda/tree/acdd79343c5e9d0c7cb96289f26fd3f1051ce785) 描述 Kernel Design Agents 的 CUDA 优化流程。[KDA 专题分支](https://github.com/NVlabs/kda/tree/f539baab8e46712eb03c88562fc9d9c4b0798aa3) 发布的是 Kimi Delta Attention 在 Blackwell 上的 CuTe DSL、TIRx 和 PTX 前向及 TIRx 反向实现。想读 Triton，建议从 [FLA 的 fla/ops/kda](https://github.com/fla-org/flash-linear-attention/tree/668b8d5942d8770c4bde2e53540f1e31c3fdf803/fla/ops/kda) 进入。两个方向的源码导读可在桌面「教程库」筛选 flakda 和 nvkda。

## 先用一个数字理解状态写入

假设衰减后的记忆沿单位键读出来是 2，目标是 8，需要修正的误差为 6。写入比例取 0.5，新的读数为 2 + 0.5 × 6 = 5。第 65 课可以拖动 β 验证。推广到多维时，把每个通道的旧记忆乘以保留比例，接着用键向量与残差向量做外积。最后查询更新后的记忆。

| 课号 | 对照源码 | 白板任务与范围 |
| --- | --- | --- |
| [62](../lessons/kda/62_qk_norm.py) | fla/layers/kda.py、fused_recurrent.py | 独立的 Q/K 行归一化，含零向量 |
| [63](../lessons/kda/63_gates.py) | gate.py | 稳定 Softplus、K3 下界门与头级 β |
| [64](../lessons/kda/64_prefix.py) | chunk_fwd.py | 分块重置的 log 衰减前缀和 |
| [65](../lessons/kda/65_delta.py) | naive.py | 单个 token 的衰减与 Delta 写入 |
| [66](../lessons/kda/66_recurrent.py) | fused_recurrent.py、NVlabs 前向接口 | 小维度多头递推，融合归一化和门控，核验每步输出与非零初始状态下的末状态 |
| [67](../lessons/kda/67_varlen.py) | fused_recurrent.py | 单头变长序列，含空序列、不同的键值宽度和独立的初始状态 |
| [68](../lessons/kda/68_gate_grad.py) | gate.py | K3 门控的输入与尺度参数梯度。完整 KDA 反向仍属进阶阅读 |
| [69](../lessons/kda/69_chunk.py) | naive.py、chunk_fwd_intra.py、chunk_fwd_wy.py | 16 步单块，零初始状态，弱衰减条件下用严格下三角矩阵的有限幂级数求解 |

## NVlabs 案例选读

从 [NVlabs 展示的任务](https://nvlabs.github.io/kda/) 中抽出四种可独立检查的计算，使用小张量和 PyTorch 对照。以下链接指向相关上游改动，桌面「相关阅读」也能打开它们。

| 任务 | 对应练习 | 教学版边界 |
| --- | --- | --- |
| [Flash-KMeans](https://github.com/svg-project/flash-kmeans/pull/23) | [70 最近中心分配](../lessons/pilot/70_kmeans.py) | 计算标签与并列处理，省略中心更新与迭代 |
| [Cosmos3 cat-pad](https://github.com/sgl-project/sglang/pull/29281) | [71 历史帧拼接](../lessons/pilot/71_cat_pad.py) | 单通道时间窗，省略后续 3D 卷积 |
| [LTX QKNorm + split-RoPE](https://github.com/sgl-project/sglang/pull/29708) | [72 归一化与旋转](../lessons/pilot/72_qknorm_rope.py) | 简化布局的逐行加权 RMSNorm 加半区旋转 |
| [LTX residual gate](https://github.com/sgl-project/sglang/pull/29361) | [73 门控残差](../lessons/pilot/73_residual_gate.py) | 按批次广播门，FP32 中间计算，FP16 输出 |

其余案例可继续阅读 [NVFP4 GEMM](https://github.com/sgl-project/sglang/pull/36865)、[SVDQuant](https://github.com/flashinfer-ai/flashinfer/pull/3858)、[FP8 MoE](https://github.com/sgl-project/sglang/pull/26204)、[Sana packed attention](https://github.com/sgl-project/sglang/pull/28393) 和 [norm-scale-shift](https://github.com/sgl-project/sglang/pull/27392)。这些链接未计入本版可运行课程。

## 本机如何复现

1. 在桌面搜 65，切到参考代码按 F5。观察 β 取 0、0.5、1 时的读回误差。再回白板自己实现更新。按课程号可搜索所有 74 课。
2. 去 66 核对输出和末状态，再去 67 检查空序列。若要看块内并行算法，先做 64，再做 69。
3. 在「教程库」按文件名搜索 naive.py 或 gate.py，结合数值测试逐行比对。新机器先运行 `python scripts/sync_library.py`。缓存的上游文件按固定提交只读展示。
4. 服务端可在项目目录执行 `../venv/bin/python lessons/kda/66_recurrent.py`。项目无需安装 FLA 或 FlashKDA。教学程序使用 K×V 状态布局和小尺寸数据，不保证兼容上游接口，也不复用其性能数字。
