# δ 介子论文参数的有限核计算与 PKO/PKA 对照

本分支研究 Li 等人 arXiv:2608.13902v1 的 RHF-NK1、RHF-NK2 及其含 δ 重拟合参数组。论文原文、表格及约定核查见 [论文研究记录](DELTA_MESON_PAPER.md)。这里的 δ 是同位旋矢量、洛伦兹标量介子，不是 Δ(1232) 重子。

本分支的数值产物及逐例验收见 [有限核结果目录](../validation/li2026_finite/README.md)，核物质低阶性质复核见 [核物质报告](../validation/li2026_matter/REPORT.md)。

本次 32/32 个算例已通过数值验收。120Sn 的两套含 δ 参数组给出中子皮 `0.106122`、`0.106573 fm`，PKO/PKA 对照为 `0.155809` 至 `0.197527 fm`；208Pb 对应为 `0.126758`、`0.131935 fm`，PKO/PKA 对照为 `0.193645` 至 `0.233609 fm`。这些是在相同离散设置下的模型差异，不能据此认定实验符合程度提高。

无 δ 的 RHF-NK2 在 120Sn 给出约 `1.035 MeV` 的质子平均配对隙，在 208Pb 给出约 `0.645/1.623 MeV` 的中子/质子平均配对隙，与 PKO/PKA 对照的配对塌缩不同。这提示该无限核物质参数组外推到有限核时的壳结构和配对需要进一步检验。所有平均隙、配对能和化学势都保留在结果表中。

## 计算范围

论文只给出无限核物质及中子星结果，没有拟合或验证有限核。这里对 16O、48Ca、120Sn、208Pb 的计算属于明确假设下的有限核外推，不能标记成论文有限核结果的复现。

比较包括八套完整相互作用：RHF-NK1、RHF-NK1-DELTA、RHF-NK2、RHF-NK2-DELTA、PKO1、PKO2、PKO3、PKA1。含 δ 参数组同时改变 omega、rho-vector、rho-tensor 和 pion 顶点，因此成对差值是整套重拟合效应，不能归为 δ 单独的贡献。输出另外保留 δ Hartree 与 Fock 能量分项。

全部有限核采用球形 RHFB、自洽 Gogny D1S 配对、完整 Dirac-Nambu 无海分支，给定核素的基空间、网格、收敛容限和配对强度对所有相互作用一致。闭壳层的配对可自然塌缩。默认设置如下：

| 核素 | Z | N | HO 壳层数 | kappa_max | 半径 (fm) | 径向步长 (fm) |
|---|---:|---:|---:|---:|---:|---:|
| 16O | 8 | 8 | 12 | 4 | 16 | 0.1 |
| 48Ca | 20 | 28 | 14 | 5 | 18 | 0.1 |
| 120Sn | 50 | 70 | 14 | 7 | 20 | 0.1 |
| 208Pb | 82 | 126 | 16 | 8 | 22 | 0.1 |

ph 和 pp 场容限均为 `1e-5 MeV`，粒子数容限为 `2e-9`。结合能是包含微观质心修正的总能量的相反数。电荷半径采用仓库已有微观位置质心修正和 `0.64 fm^2` 的质子有限尺寸项；中子皮为程序输出的点中子和点质子均方根半径之差。没有额外加入中子电荷、Darwin-Foldy 或自旋轨道电荷修正。

## 参数歧义的处理

原文 Eq. (2) 使用 sigma、omega 的饱和密度幅度，Table I 表头却标为零密度幅度。`li2026_delta.build_model` 显式支持 `amplitude_reference="rho0"` 和 `"zero"`。没有偷偷归一化发表的有理密度函数，也没有重新拟合参数。

核物质检查支持 `rho0` 解释：按表中印刷参数及下述质量计算，RHF-NK1、RHF-NK1-DELTA 的 `E/A` 分别为约 `-15.81163`、`-15.82120 MeV`，`L` 分别约 `73.6597`、`31.8900 MeV`。RHF-NK2 两组的 `L` 分别约 `72.9451` 和 `31.9780 MeV`。零密度解释下 NK1 的能量偏离表 II 约 `9-10 MeV`。这些结果是有条件的数值复核，没有代替作者确认表头含义。原来同名 `get_parameters("RHF-NK1")` 的旧条目也同步到这一解释，避免同一模型名指向两套参数；若要研究另一种解释，必须显式使用 `build_model(..., amplitude_reference="zero")`。

论文未给出 `M`、`m_omega`、`m_rho`、`m_pi`、`m_delta`。本次显式沿用仓库约定，单位 MeV：`938.9`、`783`、`769`、`138`、`980`。所有补充质量都记录为外加假设。`m_sigma` 使用表 I 数值。表中 `f_rho/(2M)` 的 fm 单位以 `f_rho = table_length * 2*M/HBARC` 转换。

有限核延用已有的 rho-T 和 pion 短程 counterterm。核物质的 `tensor_contact="subtract"` 与此保持一致，`"retain"` 仅用于展示不同相互作用口径的诊断。rho-T 核曾有未使用路径的整体符号错误，本分支以独立 Dirac 源迹角积分纠正，并为 TT、VT、δ 加入变分和热力学测试。

## 运行与产物

在项目根目录执行：

```powershell
python scripts/check_li2026_matter.py --output validation/li2026_matter_new
python scripts/run_delta_comparison.py --output output/li2026_delta_new --amplitude-reference rho0 --workers 4 --plot
```

`check_li2026_matter.py` 保存两种幅度解释和两种 rho-T 短程约定的能量扫描；随后在数值饱和点比较表 II 的能量、不可压缩系数、有效质量、对称能和斜率。密度与不对称度导数使用有限差分，另以更细差分步长和更高动量积分阶数复核。高阶导数单独报告，不能将其与低阶性质检查合并为全表逐位复现。

`run_delta_comparison.py --dry-run` 只生成完整模型身份和输入。`--resume` 核对模型、参数及全部数值输入后，跳过通过检查的成功算例；非空的失败或中断目录保留，不被覆盖。`--summarize-only` 复核已保存产物并重建汇总，不进行求解。

有限核输出包括：

- `study.json`、`models.json` 和 `inputs/`：核素、网格、完整物理参数、来源、补充假设和实际输入。
- `runs/`、`logs/` 和 `case_status/`：每例独立的配置、收敛历程、原始结果、密度、重启状态和失败信息。
- `summary.csv/json`：结合能、每核子结合能、半径、中子皮、配对隙及 δ 能量分解。
- `checks.json`：ph/pp 收敛、粒子数、正规基占据、密度积分及能量分解检查。径向 CSV 从第一个非零网格点开始，积分时补入原点处 `r^2*rho=0`。
- `comparisons.json`、`REPORT.md` 和比较图：成对重拟合差值及相对 PKO/PKA 的差值，失败算例保持为失败，不填补零值。
- `experimental_references.json`：来自 `references/finite_nucleus_experiment.json` 的固定实验基准快照，保留来源、单位和原文误差。
- `experiment_comparisons.csv/json`：逐个成功算例的理论值减实验基准，并列实验误差和来源。O16 未选取中子皮基准，使用 null 或空字段，不填零。

## 实验基准与报告更新

结合能使用 AME2020 的 B/A 及其误差，均由 keV 精确换算为 MeV。电荷半径使用 Angeli-Marinova (2013) 的已发表评估列。中子皮分别选 CREX 的 Ca48、Hashimoto 等 (2015) 基于极化率及 EDF 相关性的 Sn120 提取、PREX-I 与 PREX-II 联合的 Pb208 提取，来源及 DOI 见实验基准 JSON 和报告。Ca48 的 ±0.026 fm 实验误差和 ±0.024 fm 模型误差分列，中子皮图仅画前者；Sn120 的提取有模型依赖。固定选取不声称囊括全部测量或均为最新结果。

报告和图保留公开误差，不补设分布、自由度或协方差。理论电荷半径的现有修正口径与实验评估可能不同，理论及离散误差尚未量化，故偏差不作为显著性或 χ² 排名。RHFB 带符号 uv 加权平均配对隙不是直接实验观测量，不赋予虚构的实验值，也不直接替换为质量奇偶差。

已有求解结果只需重新汇总，不必再次运行 RHFB：

```powershell
python scripts/run_delta_comparison.py --output output/li2026_delta_comparison_20261101 --summarize-only --plot
```

该命令重建英文报告、实验快照、偏差表及含实验误差棒的三张图，不改变原始理论值。

## RHFB 双核子分离能

双中子、双质子分离能均从同一相互作用下分别自洽计算的球形 RHFB 总结合能构造：

```text
B(Z,N) = -E_with_microscopic_cm(Z,N)
S2n(Z,N) = B(Z,N) - B(Z,N-2)
S2p(Z,N) = B(Z,N) - B(Z-2,N)
```

这些定义不使用 B/A 的差值、化学势或平均配对隙近似。RHF-NK 等是粒子-空穴相互作用的名称，所有实际计算均为 RHFB，自洽 Gogny D1S 配对也在邻核中启用。验收要求原始结果的 `mode` 为 `rhfb`；自然配对塌缩不改变求解方法标识。不能将本次结果写成 RHB、无配对 RHF 或 HF+BCS。

| 母核 | S2n 邻核 | S2p 邻核 |
|---|---|---|
| O16 | O14 | C14 |
| Ca48 | Ca46 | Ar46 |
| Sn120 | Sn118 | Cd118 |
| Pb208 | Pb206 | Hg206 |

复用原有 32 个通过检查的母核解，八套相互作用另算 64 个邻核。每个邻核继承其母核的壳层数、kappa_max、径向网格、盒半径、收敛容限及配对参数，沿用原程序质量数依赖的振子处方。只新增每十步保存检查点的输出控制。母核输入、原始结果和求解源码均保存哈希；不混用不同参数组或不同质量数的 B/A。

实验基准直接使用 AME2020 的 `rct1.mas20` 表列 S(2n)、S(2p) 及其评估误差，记录于 `references/two_nucleon_experiment.json`。keV 到 MeV 的值及误差均精确除以 1000，不将两端质量误差假定独立后重新传播。每个分离能必须在两端解均通过原有 RHFB 检查后才接受，未完成或失败时使用状态标记，不填零。

若某个算例出现迭代残差振荡，可保留原始尝试并从固定检查点做单独的数值重启核验。重启只调整明确记录的 SCF 加速器设置，不改变相互作用、基空间、配对或收敛阈值；检查点哈希、原输入、实际设置差异和是否采用重启解均写入 `study.json` 的 `numerical_retries` 及报告。尚未独立通过完整 RHFB 验收的重启解不会用于分离能。

```powershell
python scripts/run_two_nucleon_separation.py --output output/li2026_two_nucleon_20261101 --dry-run
python scripts/run_two_nucleon_separation.py --output output/li2026_two_nucleon_20261101 --resume --workers 8
python scripts/report_two_nucleon_separation.py --source output/li2026_two_nucleon_20261101 --output validation/li2026_separation
```

`validation/li2026_separation/` 保存中英文报告、两端总结合能、分离能及实验偏差、完整输入与验收、实验来源和比较图。报告生成器同步更新主报告中带标记的 RHFB 分离能附录。仍未做形变搜索、基空间外推或全局基态认证，所得量应表述为球形 RHFB 自洽解之间的能量差。这里没有额外计算构造双核子壳隙所需的 N+2 或 Z+2 邻核。

模型导出借用现有 JSON 配置的完整 `parameter_overrides` 功能，`PKA1` 仅作为传输标签。论文模型的所有数值参数都被明确覆盖，真实模型名、来源和身份在 `models.json` 中。对照组 PKA1 则使用原始发表参数，不包含这些覆盖；PKO/PKA 全局参数表不被修改。

## 汇报 PPT

[汇报材料](../presentations/rhfb_delta/README.md)按相互作用、RHFB 方程、Gogny D1S 配对、数值验收、总结合能差、实验评估基准和结论组织。附录提供全部 S2n、S2p，讲稿保留数值重启和正化学势的解释边界。

生成脚本直接读取验收数据与实验来源 JSON，默认要求 64 项分离能全部通过验收。实验与模型误差分列；描述性 RMS 不合并不同单位，不解释为 χ² 或统计显著性。PPT 经本机 PowerPoint 渲染、内容一致性核对和逐页图像检查，记录保存在汇报目录。

## 验证与解释边界

```powershell
python -m pytest -q --basetemp=.scratch/pytest_delta
```

新增测试包括表 I 数值和单位转换、两种参考密度、完整身份传输、δ 的零极限与同位旋计数、有限核能量变分、重排项、dense/lowrank/并行一致性、TT/VT 独立 Dirac 迹、核物质化学势偏导与压力的一致性。数值收敛不等于形变稳定性、基空间外推或全局基态认证。
