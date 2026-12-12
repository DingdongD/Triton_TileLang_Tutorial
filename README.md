# Kernel Lab · Triton × TileLang

在 Windows 上编辑 Python，按 F5 通过 SSH 在 Linux GPU 上执行。在同一个窗口里，左侧选课，中间读讲义、做随堂题或问 AI，右侧写代码和看运行结果。全程不需要在 Windows 安装 CUDA、PyTorch 或 Triton。

[从零开始的学习指南](GUIDE.md) · [74 个可运行实验](lessons/) · [六个仓库的资料索引](library/INDEX.md) · [RTX 4090 实测记录](docs/validation.md)

![Kernel Lab Triton 启动网格练习，使用示例主机名](docs/kernel-lab.png)

## 零基础从哪里开始

从 00 检测环境，然后按「下一课」进入 [50–61 单行填空](lessons/syntax/)。启动网格、块内索引、指针、掩码、条件选择、编译期常量、精度、二维步长、广播、归约、循环和矩阵乘各一课。每课在白板上把 pass 替换成一行，按 F5 验证。课号沿用已有存档，学完 61 后会自然接回 01 的完整向量加法。

学过注意力后，打开 [KDA 算子对照表](docs/kda.md)。62–69 学 Kimi Delta Attention，70–73 复现 NVlabs Kernel Design Agents 展示任务中的独立计算。教程库的 flakda 与 nvkda 可查对应源码和说明。

## 先完成一次加法

1. 服务器准备 Linux x86_64、NVIDIA GPU、兼容的驱动、CUDA 12 Toolkit、gcc、g++、Python 3.8+ 和 [uv](https://docs.astral.sh/uv/)。在服务器克隆仓库并进入项目目录，运行 `bash env/setup.sh`。已配置的服务器可以跳过。
2. Windows 需安装 Microsoft Edge WebView2 运行时和 OpenSSH 客户端。打开 PowerShell，用 `ssh -p 22 user@server` 验证连接。把端口、账号、主机换成自己的。向管理员核实首次连接的指纹，配置密钥登录。桌面程序使用系统 OpenSSH 的非交互模式。
3. 在本地项目目录执行下方命令。已有 Windows 可执行文件的用户可直接双击 KernelLab.exe。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r env/requirements.txt
.\.venv\Scripts\python app.py
```

4. 点击顶栏 SSH，在设置中填 SSH 目标、端口和 GPU 编号。默认解释器是 `~/.local/share/kernel-lab/venv/bin/python`。点「检测环境」看到 GPU 名称，再选 01。先在图上预测尾块长度，在「我的白板」补全函数并按 F5。第一次使用可以先在「参考代码」中按 F5 熟悉流程。
5. 找到 `n=1003` 的输出。试着解释为什么有 4 个块、末块 235 个有效元素。把 BLOCK 从 256 改成 128，按 F5 验证自己的预测。

## 从一个问题开始

打开 33，试着回答长为 197 的序列按 32 分块后，最后一块有几个有效位置。拖动查询行，打开「因果」，观察右侧权重哪些变成了零。图形用小矩阵演示，白板里的算子独立在 GPU 执行。试跑完整前向后再读 34 的反向推导，最后在 37 对照 TileLang 写法。

- **练习**。每课有一张独立白板，预留数值测试。看提示、读参考、试跑参考都不会替换自己的代码。按 Ctrl+N 添加自定义题目，可设置模板、答案和输出标记。
- **复盘**。从「学习记录」切换热度图指标，点日期查看明细。试跑参考计入测试次数，只有白板通过才记为完成。旧版没有按日记录，保留已完成总数。内置实验通过条件是正常退出且输出包含以 `PASS  ` 起始的行，仅用于自学。
- **提问**。中间切到「AI 助教」，输入「先给我一个提示」。可选的第三方服务为 `https://xiaogoutoken.com/v1/chat/completions`，默认模型为 `gpt-5.6`。在设置中自行填写或移除密钥。密钥用当前 Windows 账户的 DPAPI 加密保存。每次提问发送课题、问题和本课最近六条消息，附白板或日志需要手动勾选。请先移除敏感内容，调用可能计费。若密钥曾以明文分享，请更换。
- **快捷键**。Ctrl+S 保存，Ctrl+O 打开单文件，Ctrl+F 查找，F5 或 Ctrl+Enter 运行当前标签。拖动分隔条调整阅读区、编辑区和控制台。

## 原教程库

在讲义旁选择「教程库」，可按本课关联筛选，调节字号或展开阅读。在本机可按来源、类型和关键字筛选，浏览原文、代码片段和测验。选中有配套练习的条目后，可以直接跳回实验编辑器。新电脑可先在仓库根目录执行 `py -3.12 scripts/sync_library.py`，用 Git 下载固定版本的资料。未缓存时也能打开对应的 GitHub 原文。

| 来源 | 收录范围 | 可查阅条目 |
| --- | --- | ---: |
| [huandu](https://github.com/huandu/tilelang-tutorial) | src/tutorial 全目录，含 39 章、逐章习题和解答、298 道自测、195 个 Python 文件、图解和笔记，另含仓库说明和许可 | 1,055 |
| [easy-tilelang](https://github.com/easy-tilelang/tilelang-tutorials) | 17 本 Notebook、10 个 Python 示例及文档和许可 | 32 |
| [DSL-Learn](https://github.com/dsl-learn/triton-tutorial) | 中英文讲义、Notebook、作业、源码、调优和参考资料 | 16 |
| [Vik Paruchuri](https://github.com/VikParuchuri/triton_tutorial) | 全部 6 本 Notebook 与说明，缓存含配图 | 7 |
| [FLA](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda) | KDA 层、算子与后端、许可 | 28 |
| [NVlabs KDA](https://github.com/NVlabs/kda/tree/260927-kda-for-kda) | 专题说明、前向入口、反向文档与许可 | 6 |

合计 1,144 个可浏览条目。检索范围是标题和文件路径。上游资料只读，Notebook 以源单元展示，图表、公式和交互效果可查阅原站。Git 中保存 [导航](library/INDEX.md)、[版本](library/sources.json) 和 [逐文件索引](library/catalog.json)。正文和图片按各自许可留在本机缓存。仅下面 74 个独立实验经过本项目单卡 GPU 验证。昇腾、CPU 和分布式训练属于扩展阅读。

## 学习路线

| 主题 | 实验源码 | 解题思路 |
| --- | --- | --- |
| 基础与双框架对照 | [00 · 环境与张量](lessons/core/00_check.py) | [讲义](GUIDE.md#00--环境与张量) |
| 基础与双框架对照 | [01 · 向量加法](lessons/core/01_add.py) | [讲义](GUIDE.md#01--向量加法) |
| 基础与双框架对照 | [02 · 矩阵转置](lessons/core/02_transpose.py) | [讲义](GUIDE.md#02--矩阵转置) |
| 基础与双框架对照 | [03 · Softmax 前反向](lessons/core/03_softmax.py) | [讲义](GUIDE.md#03--softmax-前反向) |
| 基础与双框架对照 | [04 · 分块矩阵乘](lessons/core/04_matmul.py) | [讲义](GUIDE.md#04--分块矩阵乘) |
| 基础与双框架对照 | [05 · 用 TileLang 加法](lessons/core/05_tile_add.py) | [讲义](GUIDE.md#05--用-tilelang-加法) |
| 基础与双框架对照 | [06 · 共享内存与 GEMM](lessons/core/06_tile_mm.py) | [讲义](GUIDE.md#06--共享内存与-gemm) |
| 基础与双框架对照 | [07 · 融合与源码](lessons/core/07_tile_fuse.py) | [讲义](GUIDE.md#07--融合与源码) |
| 基础与双框架对照 | [08 · 实战 RMSNorm](lessons/core/08_rmsnorm.py) | [讲义](GUIDE.md#08--实战-rmsnorm) |
| 基础与双框架对照 | [09 · 三种实现测速](lessons/core/09_bench.py) | [讲义](GUIDE.md#09--三种实现测速) |
| 索引作业 | [10 · 带步长的矩阵复制](lessons/indexing/10_copy.py) | [讲义](GUIDE.md#10--带步长的矩阵复制) |
| 索引作业 | [11 · RGBA 通道反色](lessons/indexing/11_rgba.py) | [讲义](GUIDE.md#11--rgba-通道反色) |
| 索引作业 | [12 · 数组反转与逆操作](lessons/indexing/12_reverse.py) | [讲义](GUIDE.md#12--数组反转与逆操作) |
| Triton 进阶 | [13 · 两阶段求和](lessons/triton/13_reduce.py) | [讲义](GUIDE.md#13--两阶段求和) |
| Triton 进阶 | [14 · LayerNorm 与仿射变换](lessons/triton/14_layernorm.py) | [讲义](GUIDE.md#14--layernorm-与仿射变换) |
| Triton 进阶 | [15 · 旋转位置编码 RoPE](lessons/triton/15_rope.py) | [讲义](GUIDE.md#15--旋转位置编码-rope) |
| Triton 进阶 | [16 · Embedding 查表](lessons/triton/16_embedding.py) | [讲义](GUIDE.md#16--embedding-查表) |
| Triton 进阶 | [17 · 行内前缀和](lessons/triton/17_scan.py) | [讲义](GUIDE.md#17--行内前缀和) |
| Triton 进阶 | [18 · 自动调优 SAXPY](lessons/triton/18_autotune.py) | [讲义](GUIDE.md#18--自动调优-saxpy) |
| Triton 进阶 | [19 · 矩阵乘前向与反向](lessons/triton/19_mm_grad.py) | [讲义](GUIDE.md#19--矩阵乘前向与反向) |
| TileLang 进阶 | [20 · TileLang 二维转置](lessons/tilelang/20_tile_transpose.py) | [讲义](GUIDE.md#20--tilelang-二维转置) |
| TileLang 进阶 | [21 · TileLang 行最大值](lessons/tilelang/21_tile_reduce.py) | [讲义](GUIDE.md#21--tilelang-行最大值) |
| TileLang 进阶 | [22 · TileLang 稳定 Softmax](lessons/tilelang/22_tile_softmax.py) | [讲义](GUIDE.md#22--tilelang-稳定-softmax) |
| TileLang 进阶 | [23 · 矩阵向量乘 GEMV](lessons/tilelang/23_tile_gemv.py) | [讲义](GUIDE.md#23--矩阵向量乘-gemv) |
| TileLang 进阶 | [24 · 融合 SwiGLU](lessons/tilelang/24_tile_swiglu.py) | [讲义](GUIDE.md#24--融合-swiglu) |
| TileLang 进阶 | [25 · 批量矩阵乘 BMM](lessons/tilelang/25_tile_bmm.py) | [讲义](GUIDE.md#25--批量矩阵乘-bmm) |
| 模型算子 | [26 · MoE 路由 Top-2](lessons/models/26_topk.py) | [讲义](GUIDE.md#26--moe-路由-top-2) |
| 模型算子 | [27 · 逐行 INT8 量化](lessons/models/27_int8.py) | [讲义](GUIDE.md#27--逐行-int8-量化) |
| 模型算子 | [28 · 单通道 3×3 卷积](lessons/models/28_conv.py) | [讲义](GUIDE.md#28--单通道-33-卷积) |
| 模型算子 | [29 · 融合交叉熵](lessons/models/29_xent.py) | [讲义](GUIDE.md#29--融合交叉熵) |
| 模型算子 | [30 · 滑动窗口因果掩码](lessons/models/30_banded.py) | [讲义](GUIDE.md#30--滑动窗口因果掩码) |
| 模型算子 | [31 · 分块在线因果注意力](lessons/models/31_attention.py) | [讲义](GUIDE.md#31--分块在线因果注意力) |
| 注意力与 KV 缓存 | [32 · 在线 LogSumExp](lessons/attention/32_online_lse.py) | [讲义](GUIDE.md#32--在线-logsumexp) |
| 注意力与 KV 缓存 | [33 · Triton FlashAttention 前向](lessons/attention/33_flash_mha.py) | [讲义](GUIDE.md#33--triton-flashattention-前向) |
| 注意力与 KV 缓存 | [34 · 注意力反向传播](lessons/attention/34_attention_grad.py) | [讲义](GUIDE.md#34--注意力反向传播) |
| 注意力与 KV 缓存 | [35 · GQA 单步解码](lessons/attention/35_gqa_decode.py) | [讲义](GUIDE.md#35--gqa-单步解码) |
| 注意力与 KV 缓存 | [36 · 分页 KV 缓存](lessons/attention/36_paged_kv.py) | [讲义](GUIDE.md#36--分页-kv-缓存) |
| 注意力与 KV 缓存 | [37 · TileLang FlashAttention](lessons/attention/37_tile_flash.py) | [讲义](GUIDE.md#37--tilelang-flashattention) |
| TileLang 进阶 | [38 · TileLang RMSNorm](lessons/tilelang/38_tile_rms.py) | [讲义](GUIDE.md#38--tilelang-rmsnorm) |
| TileLang 进阶 | [39 · TileLang 半区 RoPE](lessons/tilelang/39_tile_rope.py) | [讲义](GUIDE.md#39--tilelang-半区-rope) |
| TileLang 进阶 | [40 · TileLang LayerNorm](lessons/tilelang/40_tile_norm.py) | [讲义](GUIDE.md#40--tilelang-layernorm) |
| TileLang 进阶 | [41 · 偏置与 GELU 融合](lessons/tilelang/41_tile_bias_gelu.py) | [讲义](GUIDE.md#41--偏置与-gelu-融合) |
| TileLang 进阶 | [42 · 因果 Softmax](lessons/tilelang/42_tile_causal.py) | [讲义](GUIDE.md#42--因果-softmax) |
| TileLang 进阶 | [43 · 残差与行缩放](lessons/tilelang/43_tile_residual.py) | [讲义](GUIDE.md#43--残差与行缩放) |
| TileLang 进阶 | [44 · 二维最大池化](lessons/tilelang/44_tile_pool.py) | [讲义](GUIDE.md#44--二维最大池化) |
| TileLang 进阶 | [45 · 向量余弦相似度](lessons/tilelang/45_tile_cosine.py) | [讲义](GUIDE.md#45--向量余弦相似度) |
| Triton 进阶 | [46 · 可复现 Dropout](lessons/triton/46_dropout.py) | [讲义](GUIDE.md#46--可复现-dropout) |
| Triton 进阶 | [47 · 原子直方图](lessons/triton/47_histogram.py) | [讲义](GUIDE.md#47--原子直方图) |
| Triton 进阶 | [48 · 外积与二维广播](lessons/triton/48_outer.py) | [讲义](GUIDE.md#48--外积与二维广播) |
| Triton 进阶 | [49 · Split-K 矩阵乘](lessons/triton/49_splitk.py) | [讲义](GUIDE.md#49--split-k-矩阵乘) |
| Triton 语法 | [50 · 启动网格与 program_id](lessons/syntax/50_launch.py) | [讲义](GUIDE.md#50--启动网格与-program_id) |
| Triton 语法 | [51 · tl.arange 与块内下标](lessons/syntax/51_lanes.py) | [讲义](GUIDE.md#51--tlarange-与块内下标) |
| Triton 语法 | [52 · 指针与 load / store](lessons/syntax/52_load_store.py) | [讲义](GUIDE.md#52--指针与-load--store) |
| Triton 语法 | [53 · 尾块 mask 与 other](lessons/syntax/53_mask.py) | [讲义](GUIDE.md#53--尾块-mask-与-other) |
| Triton 语法 | [54 · tl.where 条件选值](lessons/syntax/54_where.py) | [讲义](GUIDE.md#54--tlwhere-条件选值) |
| Triton 语法 | [55 · tl.constexpr 编译期分支](lessons/syntax/55_constexpr.py) | [讲义](GUIDE.md#55--tlconstexpr-编译期分支) |
| Triton 语法 | [56 · 精度转换与 FP32](lessons/syntax/56_cast.py) | [讲义](GUIDE.md#56--精度转换与-fp32) |
| Triton 语法 | [57 · 二维 grid 与 stride](lessons/syntax/57_stride.py) | [讲义](GUIDE.md#57--二维-grid-与-stride) |
| Triton 语法 | [58 · 广播与 None 维度](lessons/syntax/58_broadcast.py) | [讲义](GUIDE.md#58--广播与-none-维度) |
| Triton 语法 | [59 · tl.sum 和 tl.max](lessons/syntax/59_reduce.py) | [讲义](GUIDE.md#59--tlsum-和-tlmax) |
| Triton 语法 | [60 · range 循环与累加器](lessons/syntax/60_loop.py) | [讲义](GUIDE.md#60--range-循环与累加器) |
| Triton 语法 | [61 · 从标量到 tl.dot](lessons/syntax/61_dot.py) | [讲义](GUIDE.md#61--从标量到-tldot) |
| Kimi Delta Attention | [62 · KDA · Q/K 的 L2 归一化](lessons/kda/62_qk_norm.py) | [讲义](GUIDE.md#62--kda--qk-的-l2-归一化) |
| Kimi Delta Attention | [63 · KDA · 两种衰减门与 β](lessons/kda/63_gates.py) | [讲义](GUIDE.md#63--kda--两种衰减门与-β) |
| Kimi Delta Attention | [64 · KDA · 分块门控前缀和](lessons/kda/64_prefix.py) | [讲义](GUIDE.md#64--kda--分块门控前缀和) |
| Kimi Delta Attention | [65 · KDA · 单步 Delta 写入](lessons/kda/65_delta.py) | [讲义](GUIDE.md#65--kda--单步-delta-写入) |
| Kimi Delta Attention | [66 · KDA · K3 多头递推前向](lessons/kda/66_recurrent.py) | [讲义](GUIDE.md#66--kda--k3-多头递推前向) |
| Kimi Delta Attention | [67 · KDA · 变长序列与状态隔离](lessons/kda/67_varlen.py) | [讲义](GUIDE.md#67--kda--变长序列与状态隔离) |
| Kimi Delta Attention | [68 · KDA · 门控反向与 autograd](lessons/kda/68_gate_grad.py) | [讲义](GUIDE.md#68--kda--门控反向与-autograd) |
| Kimi Delta Attention | [69 · KDA · 块内三角求解](lessons/kda/69_chunk.py) | [讲义](GUIDE.md#69--kda--块内三角求解) |
| NVlabs KDA 案例 | [70 · K-Means 最近中心分配](lessons/pilot/70_kmeans.py) | [讲义](GUIDE.md#70--k-means-最近中心分配) |
| NVlabs KDA 案例 | [71 · 因果 Conv3D 前的拼接与填充](lessons/pilot/71_cat_pad.py) | [讲义](GUIDE.md#71--因果-conv3d-前的拼接与填充) |
| NVlabs KDA 案例 | [72 · QKNorm 与 split-RoPE 融合](lessons/pilot/72_qknorm_rope.py) | [讲义](GUIDE.md#72--qknorm-与-split-rope-融合) |
| NVlabs KDA 案例 | [73 · Residual Gate 残差门控](lessons/pilot/73_residual_gate.py) | [讲义](GUIDE.md#73--residual-gate-残差门控) |

## 工程目录

| 目录 | 用途 |
| --- | --- |
| desktop / runtime | 桌面界面与远程进程管理。根目录 app.py、remote.py 分别为桌面、命令行入口 |
| lessons | 按 core、indexing、triton、tilelang、models、attention、syntax、kda、pilot 分组的独立实验 |
| library | 原教程的版本、目录和关联索引 |
| env / scripts | 依赖、服务器环境、同步和打包工具 |
| tests / docs | 回归检查、实测结果与界面截图 |
| [archive](archive/README.md) | 旧版结果、路径变化与归档规则。仅维护 main 分支 |

## 只用命令行

本地命令行执行器只依赖 Python 标准库和 OpenSSH。桌面和命令行共用同一套远程执行逻辑。

```powershell
py -3.12 remote.py --host user@server --port 22 --gpu 0 lessons/core/01_add.py
py -3.12 remote.py --host user@server --port 22 lessons
```

已经在服务器项目目录中时，也可直接运行。

```bash
source ~/.local/share/kernel-lab/venv/bin/activate
python lessons/core/01_add.py
python lessons/core/05_tile_add.py
```

## 开发和打包

- `app.py` 通过 pywebview 启动 `desktop/studio.py`，界面与离线依赖在 `desktop/ui`，详见[第三方声明](desktop/ui/vendor/NOTICE.txt)。教材来自 GUIDE.md，实验按文件名前缀对应章节。
- `remote.py` 调用系统 SSH，`runtime/worker.py` 负责远端临时目录、子进程组、停止和超时。每次只传当前单文件，标准输入关闭，结束后清理临时目录。仅运行可信脚本，运行权限与 SSH 登录用户相同。
- 个人连接参数、自建习题、学习记录及白板保存在本机的 `%LOCALAPPDATA%\Kernel Lab`。不会保存密码或复制私钥。外部脚本在原位置保存。
- 本地运行 `py -3.12 -m unittest discover -s tests` 做无 GPU 检查。用 `.\scripts\build.ps1` 生成 Windows 单文件程序 `dist\KernelLab.exe`。可执行文件不纳入 Git。
- Linux 环境使用 env/requirements-gpu.txt 和 env/requirements-linux.lock。安装脚本只操作专用用户环境及包缓存，无需 sudo。在 Ubuntu 20.04 的 GCC 9 上还会下载并解包 GCC 10。完整安装说明和常见错误见[指南](GUIDE.md)。

## 参考资料

本项目将 [DSL-Learn](https://github.com/dsl-learn/triton-tutorial) 的向量与转置练习、[Vik Paruchuri](https://github.com/VikParuchuri/triton_tutorial) 的 Softmax 前反向与分块矩阵乘思路、[huandu](https://github.com/huandu/tilelang-tutorial) 的编程模型和性能分析、[easy-tilelang](https://github.com/easy-tilelang/tilelang-tutorials) 的 JIT 实验连接成一条 CUDA 学习路线。讲义末尾列出了对应章节与扩展练习。
