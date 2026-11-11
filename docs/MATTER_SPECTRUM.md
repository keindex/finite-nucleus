# 饱和密度下的核物质单粒子谱

`solve_matter_spectrum` 在固定密度的自洽费米海上，直接计算任意外部动量的自能和单粒子能量。当前含 δ 参数的复现入口是：

```powershell
python scripts/calculate_saturation_spectrum.py --output output/saturation_spectrum_new --plot
```

脚本分别求 RHF-NK1-DELTA 和 RHF-NK2-DELTA 对称核物质的饱和点。默认动量范围为 0 至 4 fm^-1，网格包含每个占据组分的费米动量。输出包括对称核物质，以及在相同参考密度下 alpha=0.5 和纯中子物质的补充计算。

## 密度与能量定义

饱和密度由对称物质的压强零点确定，并用独立的每粒子能量最小化和正不可压缩系数检验。`alpha=(rho_n-rho_p)/rho_B`。

非零 alpha 的曲线使用该模型的对称物质饱和密度，不表示不对称物质也在此处饱和。

单粒子哈密顿量采用

$$
h(\boldsymbol{k})=\boldsymbol{\alpha}_D\cdot\hat{\boldsymbol{k}}
  [\hbar c k+\Sigma_V(k)]+\beta[M+\Sigma_S(k)]+\Sigma_0(k),
$$

因此

$$
E(k)=\Sigma_0(k)+\sqrt{[\hbar c k+\Sigma_V(k)]^2+[M+\Sigma_S(k)]^2}.
$$

`E(k)` 包含静质量；`E(k)-M` 为减去静质量的单粒子能量，`E(k)-mu` 为相对化学势的能量。每粒子总能量 `E/A-M` 是另一观测量。在对称物质饱和点，热力学一致性要求 `E(kF)-M=E/A-M`。

`Sigma_0` 包含所有密度重排项；`Sigma_V` 是沿动量方向的空间矢量自能，单位 MeV。它不等于无量纲系数 `Sigma_V/k`。

## 张量相互作用与自能

均匀、各向同性、无自旋极化且保持宇称和时间反演的核物质只需要 `S/0/V` 三个自能系数。独立的洛伦兹张量系数 `Sigma_T(k)=0`。这与有限核的径向张量场有不同的对称性条件。

rho 的张量顶角并未因此消失。`rho_tensor` 对应两个张量顶角的 rho-T 通道，`rho_vt` 对应矢量与张量顶角的混合 rho-VT 通道。程序保存它们对每个 `S/0/V` 系数的贡献，及其密度依赖产生的重排贡献。总自能还保留 sigma、omega、rho-vector、pi 和 delta 通道。

为了给出可相加的单粒子能量分解，定义

$$
E^*(k)=E(k)-\Sigma_0(k),\qquad
\widehat M(k)=\frac{M+\Sigma_S(k)}{E^*(k)},\qquad
\widehat P(k)=\frac{\hbar c k+\Sigma_V(k)}{E^*(k)}.
$$

各相互作用的单粒子能量期望值为

$$
e_c(k)=\widehat M(k)\Sigma_{S,c}(k)+\Sigma_{0,c}(k)
       +\widehat P(k)\Sigma_{V,c}(k).
$$

每条通道的 `Sigma_0,c` 包括该通道的重排项。`rho_tensor` 和 `rho_vt` 的期望值之和报告为张量相互作用对单粒子能量的贡献。这是在完整自洽旋量上取的期望值，不能解释为删除通道再重解后的能量变化。与动力学期望值相加，满足

$$
E(k)-M=\hbar c k\widehat P(k)+M\widehat M(k)-M+\sum_c e_c(k).
$$

## Python 接口

```python
import numpy as np
from finite_nucleus import solve_matter_spectrum

spectrum = solve_matter_spectrum(
    np.linspace(0., 4., 161), density=.152,
    asymmetry=0., parameter_set="PKO1", points=48,
)
energy = spectrum.single_particle_energies["n"]
scalar = spectrum.self_energies["n"]["S"]
vector_time = spectrum.self_energies["n"]["0"]
vector_space = spectrum.self_energies["n"]["V"]
```

返回对象的 `matter` 保留原 `MatterResult`，`momenta` 与 `fermi_momenta` 单位为 fm^-1，其余能量和自能单位为 MeV。`channel_self_energies[species]` 按 `direct`、`exchange`、`rearrangement` 分组，再按相互作用和 `S/0/V` 索引。只返回占据的组分。含 δ 参数的完整解析及临时注册方式见计算脚本。

## 数值与输入约定

所有外部动量直接对收敛费米海积分。零动量采用解析极限，低动量的 Yukawa 角积分采用级数消除相消误差；不会将有限的 `Sigma_S(0)` 和 `Sigma_0(0)` 置零。各向同性要求 `Sigma_V(0)=0`。

脚本在整个动量网格比较 48/64 点求积，同时检验 `E(kF)=mu`、饱和点 Hugenholtz-Van Hove 关系、零动量连续性及能量分解。

Li-2026 输入沿用[参数原文核对记录](DELTA_MESON_PAPER.md)：sigma/omega 幅度参考 rho0、rho-T 接触项采用 subtract，额外质量假设为 M=938.9、m_omega=783、m_rho=769、m_pi=138、m_delta=980 MeV。原文表头存在的参考密度歧义和这些补充质量都保存在结果元数据中。

自能形式与角积分的理论依据为 Sun 等，Phys. Rev. C 78, 065805 (2008)，[arXiv:0910.4236](https://arxiv.org/abs/0910.4236)，Eqs. (6)-(7)、(14)-(26)。

## 与本地 RBHF 项目直接数值比较

下面的入口读取本地 RBHF 项目原始 Bonn A 自洽输出，不通过 JPG 读图提取主曲线：

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMBA_NUM_THREADS='4'
python scripts/compare_rbhf_project.py --rbhf-project C:\Users\yangj\dev\RBHF --output output/rbhf_comparison_new --plot
```

默认输入为 RBHF 项目的 `outputs/density_recheck/bonn/scan.json`。脚本拒绝不收敛、调整过 Bonn 常数耦合、删除 eta 或密度依赖混合模型的记录。主图包含论文图 2 密度、论文 Bonn A 饱和密度、RBHF 项目 EOS 内插极小密度，以及各模型自身饱和点。后两个相同密度的 RBHF 场会通过本地求解器暖启动后重新自洽计算，不对密度作场插值。补算的场残差阈值为 0.005 MeV。

`comparison.html` 可切换条件、动量范围及张量通道，并查询曲线数值。PDF、PNG、SVG、完整 CSV、自洽记录、来源 SHA256 和数值检查均保存至输出目录。中断后可使用相同命令添加 `--resume`，仅复用代码哈希与配置一致且已收敛的补算。

RBHF 项目采用 M=938.926 MeV，当前 DDRHF 参数采用 M=938.9 MeV；比较显示各自减去静质量的能谱。RBHF 按 Wang Eq. (23) 在 p>kF 时冻结三个自能，DDRHF 则继续直接计算外动量积分。RBHF 的张量顶角通道未独立分解，输出中留空。RBHF 有限网格固定点收敛不等于积分和高动量截断已经收敛，报告保留这两类状态及原项目的精度边界。
