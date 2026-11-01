# finite-nucleus 项目代码结构

`finite-nucleus`（相对论有限核）的 Python 包名为 `finite_nucleus`。项目名与主命令使用连字符，包目录与导入使用下划线。

计算代码按职责放在 `src/finite_nucleus/`，命令入口负责解析输入和保存结果，数值模块负责计算。根目录脚本继续支持从源码仓库直接运行。

## 目录与职责

```text
src/finite_nucleus/
    __init__.py          公共 Python 接口，按需导入
    __main__.py          python -m finite_nucleus 入口
    application.py       配置文件与子命令分派
    cli.py               子命令结果呈现与退出码
    configuration.py     原配置接口的兼容导出
    constants.py         HBARC、ALPHA
    config/              配置解析、校验、运行与结果持久化
    commands/            子命令参数定义与求解调用
    interactions/        文献参数、密度依赖顶角、非线性介子
    basis/               角波函数、HO 径向函数、Dirac 基组
    numerics/            Yukawa 核、导数核、低秩与 NumPy 收缩
    functionals/         ph 能量泛函、场与 Fock 并行调度
    pairing/             Gogny、TMR 和 Bogoliubov 求解
    solvers/             均匀核物质、球形 RH/RHF/RHB/RHFB、SCF 控制
    observables/         质心修正与输出观测量口径
    axial/               独立测试使用的轴向基组与辅助收缩
    workflows/           批量运行、绘图和核物质 benchmark
tests/                   数值对照、配置安全与入口回归
scripts/                 架构图生成和文件校验清单工具
validation/              文献对照入口、报告与历史结果
examples/                可直接运行的 JSON 配置
parameters/              文献参数快照
```

`axial/` 保留辅助计算与独立数值验证。当前生产计算范围为球形偶偶核，详见 [README](../README.md)。

## 计算路径

1. [`application.py`](../src/finite_nucleus/application.py) 选择配置文件入口或 `matter/benchmark/spherical/rhfb` 子命令。
2. [`config/resolution.py`](../src/finite_nucleus/config/resolution.py) 解析参数和默认值，校验核素、模式与输出设置；[`commands/parser.py`](../src/finite_nucleus/commands/parser.py) 定义子命令参数。
3. [`config/runtime.py`](../src/finite_nucleus/config/runtime.py) 管理一次完整计算的输出目录、进度、成功或失败状态。已解析参数只在本次求解期间生效，成功和异常后均恢复参数表。
4. [`solvers/`](../src/finite_nucleus/solvers/) 组织自洽迭代，调用基组、ph 泛函、pp 配对和观测量模块。数值核与基组不依赖自洽求解器。
5. [`observables/output_conventions.py`](../src/finite_nucleus/observables/output_conventions.py) 选择报告口径，运行模块保存 JSON、CSV 和 NPZ。

安装后的主命令为 `finite-nucleus`，模块入口为 `python -m finite_nucleus`；`rhf` 保留为兼容命令，源码入口 `python run.py` 继续使用。配置字段、输出文件名及重启格式保持原约定。`run.py` 也保留 `resolve`、`reject_unknown`、`write_json` 导出，供既有验证脚本调用。

## Python 调用

常用功能从包顶层导入，内部实现的目录调整不影响这些接口：

```python
from finite_nucleus import get_parameters, solve_matter, solve_spherical, solve_rhfb

parameters = get_parameters("PKO1")
matter = solve_matter(parameter_set="PKO1", points=8)
```

仅导入 `finite_nucleus` 不加载 NumPy。配置入口在加载数值库前设置原有的单线程预算。Matplotlib 只在实际绘图时加载，仍通过 `plot` 可选依赖安装。

## 内部导入迁移

需要直接调用内部实现时，使用新的包名与职责路径。旧版扁平模块按下表迁移：

| 旧版包内模块 | 当前导入路径 |
|---|---|
| `parameters` | `finite_nucleus.interactions.parameters` |
| `matter` | `finite_nucleus.solvers.matter` |
| `spherical` | `finite_nucleus.solvers.spherical` |
| `rhfb` | `finite_nucleus.solvers.rhfb` |
| `spherical_basis` | `finite_nucleus.basis.spherical_basis` |
| `spherical_angular` | `finite_nucleus.basis.spherical_angular` |
| `native` | `finite_nucleus.numerics.native` |
| `functional` | `finite_nucleus.functionals.functional` |
| `parallel_functional` | `finite_nucleus.functionals.parallel_functional` |
| `pairing` | `finite_nucleus.pairing.pairing` |
| `bogoliubov` | `finite_nucleus.pairing.bogoliubov` |
| `spherical_cm` | `finite_nucleus.observables.spherical_cm` |
| `axial_*` | `finite_nucleus.axial.axial_*` |

原 `spherical_reference.py` 中的共享实现已独立：

- [`basis/radial.py`](../src/finite_nucleus/basis/radial.py) 定义 `ho_radial`。
- [`numerics/radial.py`](../src/finite_nucleus/numerics/radial.py) 定义 `radial_propagator`。
- [`solvers/results.py`](../src/finite_nucleus/solvers/results.py) 定义生产与参考求解器共用的 `SphericalResult`。
- [`constants.py`](../src/finite_nucleus/constants.py) 定义共享物理常量。

已有配置文件、结果字段及 profile 的持久化 schema 标识保持原值。

## 辅助工作流与开发

`run_all_nuclei.py` 和 `plot_all_nuclei.py` 为源码入口，实际代码位于 [`workflows/batch.py`](../src/finite_nucleus/workflows/batch.py) 与 [`workflows/plots.py`](../src/finite_nucleus/workflows/plots.py)。导入这些模块不会执行计算或创建输出。批量工作流需要源码仓库内的 `examples/` 与 `run.py`；安装后的绘图函数可处理显式传入的数据根目录。

```bash
python -m pip install -e ".[test,plot]"
python -m pytest
python run.py examples/PKO1_O18_rhfb.json --dry-run
python validation/check_python.py
python scripts/render_architecture.py
python scripts/render_model_architectures.py
python scripts/update_manifest.py
```

构建安装包使用 `python scripts/build_package.py`，默认写入 `dist/`。它从全新的临时源码目录构建，避免本地 `build/` 缓存把已删除或已迁移的模块重新打入 wheel；构建产物不会混入源码。当前环境已有构建工具时，可加 `--no-build-isolation`。

测试包括独立数值对照、dense/lowrank/并行一致性、配对极限、重启、输出保护、临时参数恢复，以及跨子包的缓存读写。[物理架构图](ARCHITECTURES.md) 的逐节点源码链接指向当前实现。

`output/`、`.scratch/`、`img/`、日志、虚拟环境和构建产物由 `.gitignore` 排除。下载的文献 PDF 仅保留本地，引用索引、下载地址与校验值继续版本化。

`validation/results/` 保留各核素的 `result.json`、`resolved_config.json`、`profiles.csv`，两个配置升级目录保留 `checks.json`；检查点、重复 NPZ、逐步日志和重跑目录仅保留本地，可通过验证脚本重建。`scripts/update_manifest.py` 按 Git 跟踪和可加入版本控制的文件生成校验清单，不收录被忽略的运行产物。`.vscode/` 仅共享扩展推荐与项目设置。
