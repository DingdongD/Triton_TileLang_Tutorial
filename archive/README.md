# 归档约定

项目只维护 main 分支。现行代码、配置和学习材料位于各自的功能目录，历史版本通过 Git 提交追溯。archive 只保存便于比较的旧版界面与测试记录，不在这里重复存放源码或二进制。

| 版本 | 范围 | 查看 |
| --- | --- | --- |
| v1 | 00–09 的首次测试与界面 | [提交 aec5c0f](https://github.com/DingdongD/Triton_TileLang_Tutorial/tree/aec5c0fdc4efd269938ffbc1b86dcc59b5038ffb) · [记录](v1/validation.md) · [截图](v1/kernel-lab.png) |
| v2 | 00–31 与四源教程库 | [提交 86c7921](https://github.com/DingdongD/Triton_TileLang_Tutorial/tree/86c7921) · [记录](v2/validation.md) · [截图](v2/kernel-lab.png) |
| v3 | 00–49 与一体化工作台 | [提交 86a58c0](https://github.com/DingdongD/Triton_TileLang_Tutorial/tree/86a58c0) · [记录](v3/validation.md) · [截图](v3/kernel-lab.png) |
| 当前 | 00–73 与语法、KDA 专题 | [复测](../docs/validation.md) · [上游索引](../library/INDEX.md) |

## 维护流程

1. 新实验在 99 以内追加两位编号，在 lessons 下按主题归类，在 GUIDE.md 中加入同号章节。已使用的编号保持稳定，因为本地副本和进度跟随编号。
2. 上游版本记录于 library/sources.json。更新时先审查上游许可、路径、习题格式与主题变化，核对 scripts/sync_library.py 的分类和课程映射，再执行 `python scripts/sync_library.py --index` 生成索引。个人缓存保存在应用数据目录。
3. 执行 tests 下的单元测试和远程实验。将上一版需保留的测试基线复制到 archive 下独立版本目录，再更新 docs 中的当前记录。删除日志中的主机、账户和本地路径。
4. 输出目录、依赖、密钥、缓存、私人练习和可执行文件不纳入 Git。发布前检查暂存区。
