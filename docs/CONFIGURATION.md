# 配置说明

安装 `python -m pip install -e .`，然后执行 `python run.py 输入.json`（也可使用 `rhf 输入.json`）；无参数时读取 input.json。输入为严格 JSON；名称不区分大小写，其他枚举使用小写。路径相对于运行命令的当前工作目录。完整默认配置可看 `examples/full_*.json`；`--dry-run` 会打印缺省值和实际参数。

顶层接受 `schema_version`（1）、`calculation`、`solver`、`parameter_overrides`、`output`。保存的配置还包含 `resolved_parameters` 参数快照；可直接重用保存配置，程序会校验快照与所选参数一致。修改相互作用时应移除旧快照再指定新的参数。

## solver

| 字段 | 意义/单位 |
|---|---|
| z, n | 偶数质子数和中子数，均 $\geq 2$ |
| parameter_set | PKO1、PKO2、PKO3、PKA1、DD-ME1、DD-ME2、DD-LZ1、FSUGold、FSUGold2、NL3 |
| shells | HO 上分量最大主壳量子数；下分量由动能平衡构造 |
| kappa_max | 最大 Dirac $\vert\kappa\vert$；需覆盖占据轨道和配对空间 |
| spacing, radius | 径向积分步长及截断半径，fm |
| oscillator_length | HO 长度 $b$，fm；null 按 $A$ 的缺省公式确定 |
| mixing | 粒子与空穴场混合系数，$(0,1]$ |
| tolerance | 最大场矩阵残差阈值，MeV；RHFB 同时要求 pp 残差达标 |
| max_iterations | 最大迭代次数 |
| scf | anderson 或 linear |
| backend | python 或 auto；旧 fortran/native 输入兼容为 python |
| threads | Fock 线程预算，缺省 1；保留旧输入兼容，单个径向计划内部串行 |
| fock_outer_workers | 实际建立的 Fock 通道工作线程数，缺省 1；多线程时 threads 须可被它整除 |
| fock_acceleration | auto、lowrank、dense；auto 默认选 NumPy dense，显式 lowrank 启用精确递推 |
| fock_scale | 全部交换能/场缩放；物理 RHF 用1，Hartree 自动设0 |
| isovector_fock_scale | 同位旋矢量交换缩放，物理默认1 |
| pion_vertex_scale, rho_tensor_vertex_scale | 顶角诊断缩放，默认1 |
| derivative_cusp_correction | 导数 Yukawa 核径向尖点积分修正，默认 true |
| delta_extension | 可选 δ 通道对象，默认 null；见下文 |
| check_variation | 仅 RH/RHF：一次占据轨道旋转的能量导数一致性检查，非 Hessian 稳定性检查 |
| physical_profile, resolved_parameter_profile | 仅 RH/RHF：底层兼容的研究型已解析参数接口；默认 null，普通文献计算无需填写，其内部一致性由底层校验 |

数值基截断仍需要按具体核素检查收敛；示例是本次验证的起点。开壳层在无配对 `rh/rhf` 下可能因部分填充被拒绝；需要无配对等填充时使用 `rhb/rhfb` 且 `pairing_strength=0`。

## RHFB/RHB 配对设置

| 字段 | 意义 |
|---|---|
| pairing_force | gogny_d1s 或 tmr |
| pairing_strength | 力整体缩放，默认1；0给出无配对极限 |
| pairing_seed | 初始配对场幅度，MeV；配对开启时必须 $>0$ |
| pairing_mixing | 配对场混合系数，$(0,1]$ |
| pairing_components | null 用力的默认值；D1S 默认 long2010_radial；TMR 必须 upper |
| pairing_spin | null 用默认；D1S 默认 full，TMR 必须 singlet |
| no_sea | full 为默认完整空间的空海连接支；projected 为另一个诊断选项 |

没有额外的经验固定 gap、隐式的准粒子能窗或默认为形变的选项。配对空间由所选 HO 基及 $\kappa$ 截断决定。闭壳层可能自洽地塌缩至零配对，这是正常输出。

## 自定义参数与 δ 扩展

`parameter_overrides` 可覆盖所选参数表的数值字段。例如 `{ "g_rho": 3.0 }`。这类输出应视作自定义相互作用，不能再称文献原参数结果。质量用 MeV，密度 $\mathrm{fm}^{-3}$，耦合无量纲；$\rho$、$\pi$ 的耦合在零密度定义，$\sigma$、$\omega$ 以参考密度定义。单独更改有理函数系数不会自动重新归一化。

`solver.delta_extension` 为带 `type` 的对象：`constant` 接受 mass_mev、coupling、label；`exponential` 接受 mass_mev、coupling0、a、rho0_fm3、label；`quadratic-exponential` 额外接受 b。密度依赖为 $g_0\exp(-a x-b x^2)$。这不是任何内置 PKO/PKA/DD-ME2 参数的默认组成，本次文献验证未打开此扩展。

## output

`directory` 指定输出目录；`checkpoint` 和 `profiles` 为布尔值，默认 true。所有能量用 MeV，半径用 fm。

无配对结果同时提供 `energy_no_cm`、谐振子质心能修正、完整微观质心修正，以及 Long-2006 分量形式质心修正。默认 `charge_rms_radius` 含微观位置质心修正和质子有限尺寸 $0.64\ \mathrm{fm}^2$；`charge_rms_radius_simple` 则是 $\sqrt{r_p^2+0.64\ \mathrm{fm}^2}$。RHFB 的 `charge_rms_radius` 同样含质心修正，如需不含位置质心修正的比较，用 `proton_rms_radius` 计算 $\sqrt{r_p^2+0.64\ \mathrm{fm}^2}$。这是输出约定，不能互相混用。

`state.npz` 现在同时支持读盘重启。正常结束时还包含后处理数据；定期保存或达到迭代上限时的检查点只保证包含重启所需的场和元数据。旧版只供后处理的 NPZ 不可直接重启。`result.json` 的 stability_status 会明确收敛与稳定极小的区别。

未指定 calculation 时按参数模型自动选择 rh 或 rhf。非线性 Hartree 参数与字段见 NONLINEAR_HARTREE.md。

## 新增：初态、重启及迭代控制

以下字段属于 `solver`，均可省略，原输入的默认计算行为不变。

| 字段 | 默认值 | 意义 |
|---|---|---|
| initial_fields | null | Woods–Saxon 初始场对象，见下表；仅影响初态 |
| restart_file | null | 从指定 state.npz 恢复平均场及配对场；路径相对当前工作目录 |
| checkpoint_interval | 0 | 每隔多少次 SCF 迭代保存，0 表示不定期保存；要求 output.checkpoint=true |
| energy_tolerance | null | 相邻迭代总能量变化阈值，MeV；null 不额外要求；启用后同时要求场残差收敛 |
| anderson | null | 加速器高级设置；只允许 scf=anderson 时填写 |
| pairing_tolerance | null | RHB/RHFB 的配对场残差阈值，MeV；null 沿用 tolerance |
| number_tolerance | 2e-9 | RHB/RHFB 化学势求解的绝对粒子数误差阈值 |

`initial_fields` 接受：

| 字段 | 默认值 | 意义 |
|---|---|---|
| upper_depth_mev | -60 | Dirac 上分量初始势 $S+V$ 的深度，MeV |
| lower_depth_mev | 700 | Dirac 下分量初始势 $V-S$ 的深度，MeV，不含静质量 |
| radius_coefficient_fm | 1.2 | $R=r_0 A^{1/3}$ 中的 $r_0$，fm |
| diffuseness_fm | 0.65 | 弥散度，fm |

上下分量均乘以 $1/[1+\exp((r-R)/a)]$，中子和质子使用同一初始形状。初始配对场也使用此径向形状，其幅度由 pairing_seed 或对应的物种字段指定。改变初态可用于比较不同收敛支，但不能据此单独判定稳定极小。

`anderson` 接受以下字段（值为默认值）：

```json
{
  "history": 6, "start": 3, "regularization": 1e-10,
  "max_condition": 1e10, "max_coefficient_norm": 100.0,
  "max_step_factor": 8.0, "growth_limit": 1.5,
  "nondecrease_limit": null, "backoff_factor": 0.5,
  "coefficient_policy": "fallback",
  "ph_scale_mev": 100.0, "pp_scale_mev": 1.0
}
```

history 为保存的割线差分数，start 为首次允许加速的更新序号。regularization 为相对正则强度，max_condition 控制历史病态性；max_coefficient_norm、max_step_factor 和 growth_limit 限制外推系数、步长和残差增长。nondecrease_limit 为连续不下降后触发恢复的次数，null 关闭；backoff_factor 为恢复时的混合缩放。coefficient_policy 可选 fallback 或 clip_then_restart。ph/pp_scale_mev 只用于加速器内的残差权重，不改变实际收敛阈值。RH/RHF 不使用 pp_scale_mev。

### 重启步骤

```bash
python run.py examples/restart_first.json
python run.py examples/restart_continue.json
```

前一个文件演示每 5 步保存；后一个从其 state.npz 继续，并写入另一输出目录。达到迭代上限时仍返回失败，但只要启用了 checkpoint，就保存最后一次已求解的场，可增加 max_iterations 后继续。可改变混合算法、收敛阈值、线程和输出设置。

重启会严格校验核素、HO 基、网格、相互作用数值、Fock/顶角设置以及配对力和 no-sea 约定。当前不提供跨核素、跨基空间或不同物理参数间的自动迁移。restart_file 与非空 initial_fields 互斥；重启时 pairing_seed 不参与初始化。恢复的是物理场，Anderson 历史重新建立，迭代计数从 1 开始；不是逐位复现中断前的后续迭代轨迹。数值参数更改后仍须重新满足全部收敛判据。

检查点先写临时文件，再替换目标文件。每次运行仍要求新的输出目录。旧版 NPZ 缺少重启元数据时会明确拒绝；不会猜测基空间后继续计算。

## 新增：中子、质子配对分别控制

| solver 字段 | 默认值 | 意义 |
|---|---|---|
| pairing_strength_n / pairing_strength_p | null | null 继承 pairing_strength，否则用指定值覆盖；0 关闭该物种配对 |
| pairing_seed_n / pairing_seed_p | null | null 继承 pairing_seed，否则覆盖初始幅度，MeV |
| pairing_parameters | null | 配对力参数对象；null 使用文献默认值 |

物种强度是最终乘数，不再与 pairing_strength 相乘。例如 `pairing_strength=0, pairing_strength_n=1` 为仅中子配对。关闭的物种使用零配对场；开壳层采用已有的球形等填充处理。冷启动中开启配对的物种要求非零 seed。

Gogny D1S 的 pairing_parameters 接受 mu、W、B、H、M 五个等长数组；mu 为正的作用程（fm），其余为 MeV。TMR 接受 G（默认 $728\ \mathrm{MeV}\,\mathrm{fm}^3$）、a_squared（默认 $0.415\ \mathrm{fm}^2$）、quadrature_order（默认null，即按基空间自动选择）；显式积分阶数必须足以积分当前基空间。更改力参数后属于自定义配对力，不能把结果称为原始 D1S/TMR 文献参数结果。所有实际取值进入结果和重启校验。

## 新增：选定的能量与电荷半径口径

在 `output.observables` 中配置：

```json
{
  "energy_cm": "microscopic",
  "radius_cm": "microscopic",
  "proton_charge_r2_fm2": 0.64,
  "neutron_charge_r2_fm2": 0.0
}
```

energy_cm 可选 none、oscillator、microscopic；RH/RHF 另支持 long2006 分量形式。radius_cm 可选 none 或 microscopic。选定的电荷均方半径为点质子均方半径，加可选位置质心修正，再加 `proton_charge_r2_fm2` 和 $N/Z$ 倍的 `neutron_charge_r2_fm2`。这只是指定的有限尺寸折叠，不自动补入自旋轨道电荷项等其他修正。

**所选结果写入 result.json 的 selected_observables.energy_mev 和 selected_observables.charge_rms_radius_fm，并同时记录 conventions。** 原有顶层能量分解和 charge_rms_radius 等字段保留原先定义，方便旧脚本回归；使用新口径时读取 selected_observables。这里只改变后处理输出，不把质心或半径修正加进自洽变分方程。
