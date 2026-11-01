# PKA1 O16 的 RHF 计算架构与公式

[打开独立 SVG 架构图](./PKA1_O16_architecture.svg)

本文按 [PKA1 O16 示例输入](../examples/PKA1_O16.json) 和当前 Python 源码说明球形 RHF 流程。对象为 $Z=N=8$ 的 $^{16}\mathrm{O}$，`calculation=rhf`，HO 上分量最大主壳量子数为 12，$|\kappa|\leq3$、$\Delta r=0.1\ \mathrm{fm}$、$R=16\ \mathrm{fm}$。示例使用 Anderson 混合，混合率 $0.25$，场残差容限 $10^{-5}\ \mathrm{MeV}$。这是一张计算流程图，不表示本次重新运行得到的数值结果。

## 架构图

![PKA1 O16 RHF 架构：完整正规密度、Hartree 与非局域 Fock、导数顶角、重排项、自洽迭代及后处理](./PKA1_O16_architecture.svg)

SVG 中的公式已排版为矢量字形；正文公式使用 `$...$` 或 `$$...$$`。图中的普通交换通道包含 $\sigma$、$\omega$、$\rho$ 和质子 Coulomb；导数顶角单独包含 $\pi$ 赝矢量、$\rho$ 张量与矢量张量混合。球形体系中 $\rho$ 张量的直接项也被保留，不能把全部张量贡献都归为 Fock。

图中每个步骤均标出对应代码文件名，文末的节点源码表提供可点击的完整路径。

<details>
<summary>可编辑 Mermaid 源码</summary>

```mermaid
flowchart TB
    accTitle: PKA1 O16 RHF architecture
    accDescr: 解析配置与构造基组后，轨道生成完整正规密度。Hartree、普通Fock和导数顶角共同构造场与重排项，未收敛时混合后重复，收敛后计算后处理量并输出。
    A["$$\begin{gathered}\text{示例输入}\\Z=N=8,\quad A=16\\\texttt{application.py}\\\texttt{cli.py}\end{gathered}$$"]
    B["配置解析与 PKA1 校验<br/>resolution.py<br/>parameters.py"]
    C["$$\begin{gathered}\text{径向网格与 Dirac HO 基组}\\G_{n\kappa},F_{n\kappa},T_\kappa\\\texttt{spherical\_basis.py}\\\texttt{radial.py}\end{gathered}$$"]
    D["$$\begin{gathered}\text{密度依赖顶角}\\g_\sigma,g_\omega,g_\rho,f_\pi,f_\rho\\\texttt{parameters.py}\end{gathered}$$"]
    E["Woods–Saxon 初始势或已校验重启<br/>solver_controls.py"]
    F["$$\begin{gathered}\text{Dirac 对角化}\\h_{t\kappa}v_a=\epsilon_a v_a\\\texttt{spherical\_basis.py}\end{gathered}$$"]
    G["$$\begin{gathered}\text{正能级填充与完整正规密度}\\\rho_{t\kappa}=\sum_{a\in\mathrm{occ}}v_av_a^{\mathsf T}\\\texttt{spherical\_basis.py}\\\texttt{functional.py}\end{gathered}$$"]
    H["$$\begin{gathered}\text{局域 Hartree}\\\sigma,\omega,\rho,\mathrm{Coulomb}\\\texttt{functional.py}\\\texttt{radial.py}\end{gathered}$$"]
    I["$$\begin{gathered}\text{非局域普通 Fock}\\\Sigma^F[\rho(r,r')]\\\texttt{functional.py}\\\texttt{native.py}\end{gathered}$$"]
    J["$$\begin{gathered}\text{导数顶角与接触反项}\\\pi_{\mathrm{PV}},\rho_{\mathrm{T}},\rho_{\mathrm{VT}}\\\texttt{derivative\_channels.py}\\\texttt{derivative\_radial.py}\end{gathered}$$"]
    K["$$\begin{gathered}\text{汇总重排项并组装单粒子场}\\V=V^{\mathrm{loc}}+\Sigma^F_{\mathrm{ord}}+V_{\mathrm{der}}\\\texttt{functional.py}\end{gathered}$$"]
    L["$$\begin{gathered}\text{能量与场残差}\\E=K+\sum_c(E_c^D+E_c^F)-AM\\\texttt{functional.py}\\\texttt{spherical.py}\end{gathered}$$"]
    M{"场残差达标且满足已启用的能量判据？<br/>spherical.py<br/>solver_controls.py"}
    N["Anderson 更新或线性回退<br/>scf_mixing.py<br/>spherical.py"]
    O["半径、质心修正；可选轨道旋转变分检查<br/>spherical.py<br/>spherical_cm.py"]
    P["输出 result、history、profiles、state、status<br/>runtime.py<br/>results.py"]
    A --> B
    B --> C
    B --> D
    B --> E
    C --> F
    D --> F
    E --> F
    F --> G
    G --> H
    G --> I
    G --> J
    H --> K
    I --> K
    J --> K
    K --> L
    L --> M
    M -->|否| N
    N -->|继续迭代| F
    M -->|是| O
    O --> P
```

</details>

## 顶角与径向正规密度

令 $x=\rho_B/\rho_0$。PKA1 的 $\sigma$、$\omega$ 顶角采用有理函数，$\rho$、$\pi$、$\rho$ 张量顶角具有各自独立的指数密度依赖：

$$
g_c(\rho_B)=g_c(\rho_0)a_c\frac{1+b_c(x+d_c)^2}{1+c_c(x+d_c)^2},\qquad c=\sigma,\omega,
$$

$$
g_\rho=g_\rho(0)e^{-a_\rho x},\qquad
f_\pi=f_\pi(0)e^{-a_\pi x},\qquad
f_\rho=f_\rho(0)e^{-a_Tx},\qquad
f_\rho(0)=\kappa_\rho g_\rho(0).
$$

因此有限密度下 $f_\rho/g_\rho$ 不是常数。顶角及其密度导数在每次泛函求值时按新的 $\rho_B$ 更新。`parameters.py` 返回的是无量纲顶角；导数通道在 `derivative_channels.py` 中再乘

$$
c_\pi=\frac{\hbar c}{m_\pi}f_\pi,\qquad
c_T=\frac{\hbar c}{2M}f_\rho.
$$

闭壳层占据轨道形成基空间正规密度矩阵

$$
\rho_{t\kappa}=\sum_{a\in\mathrm{occ}}v_{t\kappa a}v_{t\kappa a}^{\mathsf T},\qquad d_\kappa=2|\kappa|.
$$

简并度在径向密度和能量收缩中另行乘入。若 $B_\kappa^s(r)$ 表示基函数的上、下分量，$s\in\{G,F\}$，完整的两点径向密度为

$$
\mathcal D_{t\kappa}^{ss'}(r,r')
=B_\kappa^s(r)\rho_{t\kappa}B_\kappa^{s'}(r')^{\mathsf T}.
$$

Hartree 源由 $r=r'$ 的对角部分构造，Fock 保留 $r\ne r'$ 以及上下分量交叉块。仅使用局域粒子密度不能重建此非局域交换场。

## Hartree、Fock 和导数顶角的合并

普通直接通道的场与能量为

$$
\phi_c=s_c\hbar c\,K_{c0}[wr^2g_cS_c],\qquad
U_c=g_c\phi_c,\qquad
E_c^D=\frac12\,4\pi\sum_iw_ir_i^2U_c(r_i)S_c(r_i),
$$

其中 $s_\sigma=-1$，$s_{\omega,\rho,C}=+1$，$S_\sigma=\rho_s$、$S_\omega=\rho_B$、$S_\rho=\rho_n-\rho_p$、$S_C=\rho_p$。普通交换核将两端顶角、角动量系数和 Yukawa 多极核与完整 $\mathcal D(r,r')$ 收缩，再投影回 HO 基；Coulomb 交换只对质子计算。

对代码返回的通道交换矩阵 $\Sigma^F_{c,t\kappa}$，能量采用同一正规密度的半迹收缩：

$$
E_c^F=\frac12\sum_{t,\kappa}d_\kappa\operatorname{Tr}
\bigl(\rho_{t\kappa}\Sigma^F_{c,t\kappa}\bigr).
$$

导数通道包含 `pi`、`rho_tensor`、`rho_vt` 三类输出，后者同时包含矢量张量顶角的左右两种排列。微分 Green 核的分布项与显式短程反项按代码约定计入一次；球形 $\rho$ 张量直接场、张量直接能、矢量张量混合直接能及其重排贡献也一并保留。

密度依赖重排项由普通直接、普通交换和导数通道三部分累加：

$$
R=R_D+R_F+R_{\mathrm{der}},\qquad
R_D=\sum_{c\ne C}\frac{dg_c}{d\rho_B}\phi_cS_c.
$$

$R_F$ 来自普通交换核对顶角密度依赖的收缩，$R_{\mathrm{der}}$ 包含 $f_\pi$、$f_\rho$、$g_\rho$ 的相应导数。它们参与单粒子场，不作为额外独立能量再次相加。最终基空间 Hamiltonian 为

$$
h_{t\kappa}=T_\kappa+\mathcal P_\kappa
\begin{bmatrix}V_t+S\\V_t-S\end{bmatrix}
+\Sigma^F_{\mathrm{ord},t\kappa}+V_{\mathrm{der},t\kappa},
$$

其中 $V_n=U_\omega+U_\rho+R$、$V_p=U_\omega-U_\rho+U_C+R$、$S=U_\sigma$，$\mathcal P_\kappa$ 是局域场的 HO 基投影，$\Sigma^F_{\mathrm{ord}}$ 是普通通道的交换矩阵。$V_{\mathrm{der}}$ 另行汇总导数通道的张量直接场、交换及接触反项矩阵，不将它们统称为 Fock。

## 自洽判据与输出

去除静质量后的能量及场残差为

$$
E_{\mathrm{no\,CM}}=K+\sum_cE_c^D+\sum_cE_c^F-AM,\qquad
K=\sum_{t,\kappa}d_\kappa\operatorname{Tr}(T_\kappa\rho_{t\kappa}),
$$

$$
\mathcal R_k=\max_{t,\kappa,i,j}
\left|V^{\mathrm{new}}_{t\kappa,ij}-V^{\mathrm{old}}_{t\kappa,ij}\right|
<10^{-5}\ \mathrm{MeV}.
$$

`energy_tolerance` 缺省为 `null`，只有显式启用时才额外检查相邻迭代能量变化。未收敛时经 Anderson 或线性混合继续迭代；达到最大迭代次数仍不收敛会报告失败，不进入成功输出分支。

收敛后计算粒子数、均方根半径及质心修正；`check_variation=true` 时执行占据轨道旋转的能量导数检查。该检查不是全空间 Hessian 稳定性判定。配置层写出 `result.json`、`history.json`、`status.json`，并按 `output.profiles` 和 `output.checkpoint` 的设置生成 profiles 和 state 文件。

## 节点源码对应

| 节点 | 步骤 | 对应代码文件 |
|---|---|---|
| A | 示例输入入口 | [`src/finite_nucleus/application.py`](../src/finite_nucleus/application.py)<br/>[`src/finite_nucleus/config/cli.py`](../src/finite_nucleus/config/cli.py) |
| B | 配置解析与 PKA1 校验 | [`src/finite_nucleus/config/resolution.py`](../src/finite_nucleus/config/resolution.py)<br/>[`src/finite_nucleus/interactions/parameters.py`](../src/finite_nucleus/interactions/parameters.py) |
| C | 径向网格与 Dirac HO 基组 | [`src/finite_nucleus/basis/spherical_basis.py`](../src/finite_nucleus/basis/spherical_basis.py)<br/>[`src/finite_nucleus/basis/radial.py`](../src/finite_nucleus/basis/radial.py) |
| D | 顶角及密度导数 | [`src/finite_nucleus/interactions/parameters.py`](../src/finite_nucleus/interactions/parameters.py) |
| E | 初始场与重启 | [`src/finite_nucleus/solvers/solver_controls.py`](../src/finite_nucleus/solvers/solver_controls.py) |
| F | Dirac 对角化 | [`src/finite_nucleus/basis/spherical_basis.py`](../src/finite_nucleus/basis/spherical_basis.py) |
| G | 正能级填充与完整正规密度 | [`src/finite_nucleus/basis/spherical_basis.py`](../src/finite_nucleus/basis/spherical_basis.py)<br/>[`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py) |
| H | 局域 Hartree 场 | [`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py)<br/>[`src/finite_nucleus/numerics/radial.py`](../src/finite_nucleus/numerics/radial.py) |
| I | 普通非局域 Fock 核、投影与收缩 | [`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py)<br/>[`src/finite_nucleus/numerics/native.py`](../src/finite_nucleus/numerics/native.py) |
| J | 导数顶角、径向微分核与接触反项 | [`src/finite_nucleus/functionals/derivative_channels.py`](../src/finite_nucleus/functionals/derivative_channels.py)<br/>[`src/finite_nucleus/numerics/derivative_radial.py`](../src/finite_nucleus/numerics/derivative_radial.py) |
| K | 重排项与单粒子场组装 | [`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py) |
| L | 能量与场残差 | [`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py)<br/>[`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py) |
| M | 场残差和可选能量收敛判据 | [`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py)<br/>[`src/finite_nucleus/solvers/solver_controls.py`](../src/finite_nucleus/solvers/solver_controls.py) |
| N | Anderson 更新或线性回退 | [`src/finite_nucleus/solvers/scf_mixing.py`](../src/finite_nucleus/solvers/scf_mixing.py)<br/>[`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py) |
| O | 半径、质心修正与可选变分检查 | [`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py)<br/>[`src/finite_nucleus/observables/spherical_cm.py`](../src/finite_nucleus/observables/spherical_cm.py) |
| P | 结果文件输出 | [`src/finite_nucleus/config/runtime.py`](../src/finite_nucleus/config/runtime.py)<br/>[`src/finite_nucleus/solvers/results.py`](../src/finite_nucleus/solvers/results.py) |
