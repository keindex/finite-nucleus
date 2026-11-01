# finite-nucleus 计算架构图

下列架构图按 `finite-nucleus`（相对论有限核）当前的 Python 求解器绘制。正文公式使用 `$...$` 和 `$$...$$`，SVG 中的公式与中文已排版为矢量字形，可以直接查看。

所有架构图的每个节点均标注对应代码文件名，SVG 内的文件名可点击打开本地源码。各 Markdown 文档另附逐节点的完整路径对照表；大部分实现位于 `src/finite_nucleus/`，程序入口为 `run.py`、`application.py` 与 `configuration.py`。

| 计算路线 | 示例配置 | 架构与公式 | 独立架构图 |
|---|---|---|---|
| DD-LZ1 / RH | `DD-LZ1_Ca48.json` | [DD-LZ1 / Ca48](./DD-LZ1_Ca48_architecture.md) | [SVG](./DD-LZ1_Ca48_architecture.svg) |
| DD-ME2 / RH | `DD-ME2_Ca48.json` | [DD-ME2 / Ca48](./DD-ME2_Ca48_architecture.md) | [SVG](./DD-ME2_Ca48_architecture.svg) |
| PKA1 / RHF | `PKA1_O16.json` | [PKA1 / O16](./PKA1_O16_architecture.md) | [SVG](./PKA1_O16_architecture.svg) |
| NL3 / RH | `NL3_Ca48.json` | [NL3 / Ca48](./NL3_Ca48_architecture.md) | [SVG](./NL3_Ca48_architecture.svg) |
| RHFB | `PKO1_O18_rhfb.json` | [RHFB 配对自洽流程](./RHFB_architecture.md) | [SVG](./RHFB_architecture.svg) |

新增四图解释示例配置经过程序的计算路径，不代表重新完成了一次数值计算。DD-ME2 的密度依赖重排、PKA1 的非局域交换、NL3 的非线性介子场，以及 RHFB 的粒子数与配对场自洽，分别在对应文档中展开。

## 查看和重新生成

在 VS Code 中打开任一 Markdown 文件后，按 `Ctrl+Shift+V` 查看图文及数学公式。每份文档保留可编辑的 Mermaid 源码；直接显示的 SVG 不依赖 Mermaid 插件。

安装项目的绘图依赖后重新生成：

```powershell
python -m pip install -e ".[plot]"
python scripts/render_architecture.py
python scripts/render_model_architectures.py
```
