# finite-nucleus（相对论有限核）

球形偶偶核的 RHF/RHFB 与 RH/RHB 生产计算程序。按参数名称读取文献数值，配置文件控制核素、配对、基空间、自洽迭代和输出。

项目名与主命令使用 `finite-nucleus`，Python 包与导入使用 `finite_nucleus`。RH、RHF、RHB 和 RHFB 仍表示对应的物理计算模式。

## 安装和运行

```bash
python -m pip install -e ".[plot]"
python run.py
```

默认读取当前目录的 `input.json`，随包默认是 FSUGold / 氧-16。可另指定输入文件：

```bash
finite-nucleus examples/DD-ME1_Ca48.json
python -m finite_nucleus examples/FSUGOLD_O18_rhb.json
python run.py --list-parameters
python run.py input.json --dry-run
```

环境要求为 Python 3.10+、NumPy 和 SciPy，支持 Windows、Linux 和 macOS。项目计算代码全部使用 Python，无需 C/Fortran 编译器、make 或自行安装 OpenBLAS 开发库。NumPy/SciPy 使用其发行包自带的数值库。仅计算时可用 `python -m pip install -e .`；绘图依赖位于 `plot` 可选组，也可用 `python -m pip install -r requirements.txt` 安装。

源码目录可直接执行 `python run.py 输入.json`。安装后可从任意目录使用 `finite-nucleus 输入.json` 或 `python -m finite_nucleus 输入.json`；输入和输出的相对路径均以当前工作目录为准。`python -m finite_nucleus matter --help` 等原有子命令仍可使用。`rhf` 命令保留为兼容别名。

`backend` 使用 `python` 或 `auto`，两者均运行 Python。为兼容旧输入，`fortran` 和 `native` 作为别名接受，保存的配置和运行结果会记录实际 Python 后端。dense、lowrank 和外层通道并行仍然可用，无需编译。

`fock_acceleration=auto` 默认使用 NumPy dense 路径；需要研究精确低秩递推时显式选择 `lowrank`。Python 版本中，小矩阵 BLAS 通常比逐径向步递推更快，尤其适用于配对后的高秩密度。

## 代码结构

`src/finite_nucleus/` 按配置、命令、相互作用、基组、数值核、泛函、配对、求解器、观测量、轴向辅助和批处理工作流分包。常用 Python 接口为 `from finite_nucleus import get_parameters, solve_matter, solve_spherical, solve_rhfb`，详细目录、依赖关系和内部导入迁移见[项目结构说明](docs/PROJECT_STRUCTURE.md)。

配置校验与计算输出分别集中在 `config/resolution.py` 和 `config/runtime.py`；根目录脚本保留直接运行入口。绘图模块按需加载 Matplotlib。

核物质的动量相关单粒子谱使用 `from finite_nucleus import solve_matter_spectrum`。含 δ 参数的饱和密度、自能及 rho 张量通道分解可运行 `python scripts/calculate_saturation_spectrum.py --output output/saturation_spectrum_new --plot`，定义、数值检验和 Python 接口见[核物质单粒子谱](docs/MATTER_SPECTRUM.md)。

## 内置文献参数

| 类型 | 名称 |
|---|---|
| 密度依赖 RHF | PKO1、PKO2、PKO3、PKA1 |
| 密度依赖 RH | DD-ME1、DD-ME2、DD-LZ1 |
| 非线性 RH | FSUGold、FSUGold2、NL3 |

名称不区分大小写。未写 calculation 时按参数自动选 rh 或 rhf；需要配对时指定 rhb 或 rhfb。RH 参数自动关闭 Fock。FSUGold/FSUGold2/NL3 显式求解非线性介子场及其能量项，详情见 docs/NONLINEAR_HARTREE.md。

计算流程与数学公式见[架构图索引](docs/ARCHITECTURES.md)，包含 DD-LZ1、DD-ME2、PKA1、NL3 和 RHFB 的可直接查看的 SVG，以及对应的 Markdown 与 Mermaid 源码。

```json
{
  "calculation": "rhb",
  "solver": {
    "parameter_set": "FSUGold",
    "z": 8,
    "n": 10,
    "pairing_force": "gogny_d1s",
    "shells": 12,
    "kappa_max": 4,
    "spacing": 0.1,
    "radius": 16.0,
    "backend": "python"
  },
  "output": {"directory": "output/my_O18"}
}
```

配对可选 gogny_d1s 或 tmr，为自洽 Bogoliubov 配对，不是固定能隙。pairing_strength=0 给出无配对极限。闭壳层的配对可以自然塌缩。TMR 与完整 D1S 是不同相互作用。缺省 no_sea=full 是完整 Dirac-Nambu 空间中与空海连续连接的物理解，不是占满负能海。

完整配置模板为 examples/full_rhf.json、full_rhfb.json、full_rhb.json；所有开关和单位见 docs/CONFIGURATION.md。未知配置项报错，不静默忽略。原始文献及约定转换见 docs/PARAMETERS.md，数值快照在 parameters/。自定义参数使用 parameter_overrides，输出会记录；它不再代表原文献相互作用。

## δ 介子与 PKO/PKA 比较

本分支支持 Li 等人 arXiv:2608.13902v1 表 I 的 RHF-NK1、RHF-NK2 及含 δ 重拟合参数，先核查表 II 的核物质性质，再与 PKO1/2/3、PKA1 进行匹配数值设置的有限核 RHFB 对照：

```bash
python scripts/check_li2026_matter.py --output validation/li2026_matter_new
python scripts/run_delta_comparison.py --output output/li2026_delta_new --amplitude-reference rho0 --workers 4 --plot
```

论文未拟合有限核，部分质量也未列出，计算属于明确记录补充假设的有限核外推。参数参考密度歧义、质量假设、物理测试、输出定义及续跑方式见 [δ 介子比较说明](docs/DELTA_COMPARISON.md) 和 [论文研究记录](docs/DELTA_MESON_PAPER.md)。原始 PKO/PKA 参数保持不变。

RHFB 理论、开壳层配对、双核子分离能及实验比较的汇报材料与复现入口见 [PPT 说明](presentations/rhfb_delta/README.md)。实验数值保留原文评估误差，模型结论只覆盖本批次球形 RHFB 算例。

## 输出与验证

Ca48、Pb208 的宇称破坏电子散射可用已有 RHFB 状态后处理：
`python scripts/calculate_apv.py --output validation/apv_new`。
计算包含库仑畸变、相对论单体自旋轨道电流及官方 CREX/PREX-II 角接受度折叠，
需要可选依赖 `pip install -e ".[pv]"`。
公式、运动学、运行参数及未去除核密度质心运动等近似见
[宇称破坏散射说明](docs/PARITY_VIOLATING.md)。

每次使用新的输出目录，非空目录拒绝覆盖。保存完整配置、参数、能量分解、半径、粒子数、配对能/能隙/化学势、逐步残差、密度 CSV/NPZ 及最终态 NPZ。失败写入 status.json、traceback 并返回非零退出码。新增 state.npz 读盘重启及定期保存；旧版仅供后处理的 NPZ 不可直接重启。

配置增强版支持 Woods–Saxon 初态、中子/质子分别控制配对、配对力参数、Anderson 高级设置、独立配对场/粒子数/能量收敛阈值，以及能量和电荷半径的后处理口径。默认值保持此前行为。所选观测量读取 result.json 的 selected_observables；旧顶层字段保留原定义。具体字段和重启例子见 docs/CONFIGURATION.md，回归结果见 validation/CONFIGURATION_UPGRADE_REPORT.md。

历史 RH 文献比较见 validation/RH_PRESETS_REPORT.md；PKO/RHF 与 DD-ME2 验证见 validation/REPORT.md。原始数据在 validation/results/，保留其当时的后端记录。报告明确区分能量和电荷半径的质心/有限尺寸约定。当前 Python 模块与测试安排见[项目结构说明](docs/PROJECT_STRUCTURE.md)。

```bash
python -m pip install -e ".[test]"
python -m pytest
python validation/check_python.py
python validation/run_benchmarks.py --output validation-rerun
```

benchmark 在新的 validation-rerun 目录运行，默认最多两个单核进程；已有结果时不会覆盖。采用已验证的 exact-zero-band / lowrank 核、Yukawa 导数向量化、角系数缓存、确定性并行归约和 safeguarded Anderson；实现位于 `numerics/` 与 `solvers/scf_mixing.py`，文献对照见 validation/REPORT.md。

适用范围是球形、偶偶核、Dirac HO 基，不是 HFBTHO 的变形求解器。收敛表示场残差达标，不代表已经做集体稳定极小或全局基态认证。本次是用户要求的常规粗精度文献检验，未进行完整基空间外推。MANIFEST.sha256 给出文件校验值。
