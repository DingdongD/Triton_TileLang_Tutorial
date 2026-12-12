# Kernel Lab · Triton × TileLang

在 Windows 上编辑 Python，按 F5 通过 SSH 在 Linux GPU 上执行。左侧选课，中间写代码和看结果，右侧读讲义。全程不需要在 Windows 安装 CUDA、PyTorch 或 Triton。

[从零开始的学习指南](GUIDE.md) · [十个独立实验](lessons/) · [RTX 4090 实测记录](docs/validation.md)

![Kernel Lab 向量加法实验，使用示例主机名](docs/kernel-lab.png)

## 先完成一次加法

1. 服务器准备 Linux x86_64、NVIDIA GPU、兼容的驱动、CUDA 12 Toolkit、gcc、g++、Python 3.8+ 和 [uv](https://docs.astral.sh/uv/)。在服务器克隆仓库并进入项目目录，运行 `bash setup.sh`。已配置的服务器可以跳过。
2. Windows 打开 PowerShell，用 `ssh -p 22 user@server` 验证连接。把端口、账号、主机换成自己的。向管理员核实首次连接的指纹，配置密钥登录。桌面程序使用系统 OpenSSH 的非交互模式。
3. 在本地项目目录执行下方命令。已有 Windows 可执行文件的用户可直接双击 KernelLab.exe。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python app.py
```

4. 在「连接设置」中填 SSH 目标、端口和 GPU 编号。默认解释器是 `~/.local/share/kernel-lab/venv/bin/python`。点「检测环境」看到 GPU 名称，再选 01，按 F5。
5. 找到 `n=1003` 的输出。试着解释为什么有 4 个块、末块 235 个有效元素。把 BLOCK 从 256 改成 128，按 F5 验证自己的预测。

## 学习路线

| 实验 | 要学会的事 | 验证方法 |
| --- | --- | --- |
| [00](lessons/00_check.py) | 理解 shape、stride、CUDA 设备 | 手算 1 到 6 的和 |
| [01](lessons/01_add.py) / [02](lessons/02_transpose.py) | 从一维掩码推到二维索引 | 余数为 1 的尾块和跨列切片 |
| [03](lessons/03_softmax.py) | 稳定 Softmax 与反向传播 | 对照 PyTorch autograd |
| [04](lessons/04_matmul.py) | 用 tl.dot 沿 K 累加 | 非整块 M、N、K |
| [05](lessons/05_tile_add.py) / [06](lessons/06_tile_mm.py) | TileLang 的 JIT、共享内存与流水线 | 与向量相加及矩阵乘参考结果对照 |
| [07](lessons/07_tile_fuse.py) | 融合 ReLU 并查看 CUDA 源码 | 检查数值及生成的代码 |
| [08](lessons/08_rmsnorm.py) | 独立实现 RMSNorm | 全零行和非整块列数 |
| [09](lessons/09_bench.py) | 比较三个版本的有效带宽 | 同输入、预分配、预热和中位数 |

## 只用命令行

本地命令行执行器只依赖 Python 标准库和 OpenSSH。桌面和命令行共用同一套远程执行逻辑。

```powershell
py -3.12 remote.py --host user@server --port 22 --gpu 0 lessons/01_add.py
py -3.12 remote.py --host user@server --port 22 (Get-ChildItem lessons/*.py).FullName
```

已经在服务器项目目录中时，也可直接运行。

```bash
source ~/.local/share/kernel-lab/venv/bin/activate
python lessons/01_add.py
python lessons/05_tile_add.py
```

## 开发和打包

- `app.py` 和 `editor.py` 实现 PySide6 桌面界面，`style.qss` 控制配色。教材来自 GUIDE.md，实验按文件名前缀对应章节。
- `remote.py` 调用系统 SSH，`worker.py` 负责远端临时目录、子进程组、停止和超时。每次只传当前单文件，标准输入关闭，结束后清理临时目录。仅运行可信脚本，运行权限与 SSH 登录用户相同。
- 个人连接参数和课程副本保存在本机的 `%LOCALAPPDATA%\Kernel Lab`。不会保存密码或复制私钥。外部脚本在原位置保存。
- 本地运行 `py -3.12 -m unittest discover -s tests` 做无 GPU 检查。用 `.\build.ps1` 生成 Windows 单文件程序 `dist\KernelLab.exe`。可执行文件不纳入 Git。
- Linux 环境使用 requirements-gpu.txt 和 requirements-linux.lock。安装脚本只操作专用用户环境及包缓存，无需 sudo。在 Ubuntu 20.04 的 GCC 9 上还会下载并解包 GCC 10。完整安装说明和常见错误见[指南](GUIDE.md)。

## 参考资料

本项目将 [DSL-Learn](https://github.com/dsl-learn/triton-tutorial) 的向量与转置练习、[Vik Paruchuri](https://github.com/VikParuchuri/triton_tutorial) 的 Softmax 前反向与分块矩阵乘思路、[huandu](https://github.com/huandu/tilelang-tutorial) 的编程模型和性能分析、[easy-tilelang](https://github.com/easy-tilelang/tilelang-tutorials) 的 JIT 实验连接成一条 CUDA 学习路线。讲义末尾列出了对应章节与扩展练习。
