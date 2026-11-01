# DD-ME2 Ca48 Hartree 计算架构与公式

[打开独立 SVG 架构图](./DD-ME2_Ca48_architecture.svg)

[所有架构图](./ARCHITECTURES.md)

![DD-ME2 Ca48 计算架构，包含密度依赖顶角、Hartree 场、重排项和自洽收敛循环](./DD-ME2_Ca48_architecture.svg)

本图对应现有输入 [`examples/DD-ME2_Ca48.json`](../examples/DD-ME2_Ca48.json) 和当前 Python 实现，说明计算流程，不代表本次重新执行了核素计算。示例为 $Z=20$、$N=28$、$A=48$ 的球形无配对 Hartree 计算，`calculation=rh`，`fock_scale=0`。它与 DD-LZ1 共用求解流程，但 DD-ME2 的参数及密度函数归一化约束不同。

公式在 SVG 中已经排版为矢量字形。正文使用 `$...$` 与 `$$...$$`，在 VS Code 按 `Ctrl+Shift+V` 预览。

运行 `python scripts/render_model_architectures.py` 可重新生成架构图。

## 输入与离散空间

示例采用 14 个 HO 主壳、$|\kappa|\leq4$、$\Delta r=0.1\ \mathrm{fm}$ 和 $r_{\max}=18\ \mathrm{fm}$。基组构造约化径向上、下分量及 Dirac 动能矩阵 $T_\kappa$。初始势由 Woods–Saxon 形状生成；若用户改为有效的 `restart_file`，则恢复已保存的物理场并重新建立混合器历史。

每轮以现有势求解

$$
H_{t\kappa}v_{t\kappa a}=\epsilon_{t\kappa a}v_{t\kappa a},\qquad
H_{t\kappa}=T_\kappa+V_{t\kappa},\qquad t=n,p.
$$

仅填充正能轨道，球壳简并度为 $d_\kappa=2|\kappa|$。闭壳层正规密度矩阵为

$$
\rho_{t\kappa}=\sum_{a\in\mathrm{occ}}n_a v_{t\kappa a}v_{t\kappa a}^{\mathsf T},\qquad n_a=1.
$$

通过基组重构粒子密度、标量密度及同位旋密度：$\rho_B=\rho_n+\rho_p$、$\rho_s=\rho_n^s+\rho_p^s$、$\rho_3=\rho_n-\rho_p$。简并度在径向密度和能量求和中显式乘入。

## DD-ME2 的密度依赖与重排项

令 $x=\rho_B/\rho_0$，$\rho_0=0.152\ \mathrm{fm}^{-3}$。对 $c=\sigma,\omega$，

$$
g_c(\rho_B)=g_c(\rho_0)a_c\frac{1+b_c(x+d_c)^2}{1+c_c(x+d_c)^2}.
$$

`parameters.py` 用独立参数重建从属系数，满足 $f_c(1)=1$、$f_c''(0)=0$、$f_\sigma''(1)=f_\omega''(1)$。不把分别舍入后的从属系数作为额外独立输入。

$$
g_\rho(\rho_B)=g_\rho(0)e^{-a_\rho x},\qquad
g_\rho(0)=3.6836e^{0.5647},\qquad a_\rho=0.5647,\qquad g_\pi=0.
$$

因此 $g_\rho(\rho_0)=3.6836$，接口存储零密度顶角。每轮由当前 $\rho_B$ 同时求 $g_c$ 与 $dg_c/d\rho_B$。令 $q_i=w_i r_i^2$，$\mathsf K_c$ 为离散的球形零阶传播子，源为 $S_\sigma=\rho_s$、$S_\omega=\rho_B$、$S_\rho=\rho_3$，则

$$
\phi_c=s_c\hbar c\,\mathsf K_c[qg_cS_c],\qquad
U_c=g_c\phi_c,\qquad s_\sigma=-1,\quad s_\omega=s_\rho=1.
$$

库仑场只取质子密度，顶角为常数。密度依赖产生局域重排项

$$
R(r)=\sum_{c=\sigma,\omega,\rho}\frac{dg_c}{d\rho_B}\phi_c(r)S_c(r).
$$

组装 $S=U_\sigma$、$V_n=U_\omega+U_\rho+R$、$V_p=U_\omega-U_\rho+U_C+R$，再投影至每个 Dirac 基块。本例没有 Fock 交换场、配对场或非线性介子内层求根。

## 收敛与结果输出

$$
E_{\mathrm{no\,CM}}=K+\sum_cE_c^{\mathrm{dir}}-AM,\qquad
\mathcal R=\max_{t,\kappa}\left|V^{\mathrm{new}}_{t\kappa}-V^{\mathrm{old}}_{t\kappa}\right|.
$$

外层要求 $\mathcal R<10^{-5}\ \mathrm{MeV}$。仅在设置 `energy_tolerance` 时额外要求相邻轮的 $|\Delta E_{\mathrm{no\,CM}}|$ 达标。示例使用 Anderson 混合，基本混合率为 $0.25$；加速器保护触发时按已有逻辑回退。达到迭代上限会报告失败，不进入正常结果输出支路。

收敛后计算中子、质子半径、质心与电荷半径修正。`check_variation` 默认为 false，启用时才做轨道旋转能量导数检查。随后按输出设置写 `result.json`、`history.json`、`status.json`、`profiles.csv/.npz` 和 `state.npz`。

<details>
<summary>可编辑的 Mermaid 架构源码</summary>

```mermaid
flowchart TB
    accTitle: DD-ME2 Ca48 Hartree workflow
    accDescr: DD-ME2 的密度依赖顶角、Hartree 场和重排项进入外层自洽循环；收敛后计算可观测量并输出。Fock 和配对均关闭。
    A["$$\begin{gathered}\text{输入与 DD-ME2 参数}\\Z=20,\ N=28,\ \mathrm{mode}=\mathrm{rh}\\\texttt{cli.py}\\\texttt{resolution.py}\\\texttt{parameters.py}\end{gathered}$$"]
    B["$$\begin{gathered}\text{径向网格与 Dirac 基组}\\G,F,T_\kappa\\\texttt{spherical\_basis.py}\\\texttt{radial.py}\end{gathered}$$"]
    C["初始局域势或恢复检查点<br/>solver_controls.py"]
    D["$$\begin{gathered}\text{Dirac 对角化}\\H_{t\kappa}v_a=\epsilon_av_a\\\texttt{spherical\_basis.py}\end{gathered}$$"]
    E["$$\begin{gathered}\text{填充正能轨道}\\d_\kappa=2|\kappa|,\quad\epsilon_a>0\\\texttt{spherical\_basis.py}\end{gathered}$$"]
    F["$$\begin{gathered}\text{正规密度矩阵}\\\rho_{t\kappa}=\sum_{a\in\mathrm{occ}}n_av_av_a^{\mathsf T}\\\texttt{spherical\_basis.py}\end{gathered}$$"]
    G["$$\begin{gathered}\text{径向密度与场源}\\\rho_B,\rho_s,\rho_3,\rho_p\\\texttt{functional.py}\end{gathered}$$"]
    H["$$\begin{gathered}\text{更新密度依赖顶角}\\g_c(\rho_B),\quad dg_c/d\rho_B\\\texttt{parameters.py}\end{gathered}$$"]
    I["$$\begin{gathered}\text{Hartree 与库仑场}\\U_c=g_c\phi_c\\\texttt{functional.py}\\\texttt{radial.py}\end{gathered}$$"]
    J["$$\begin{gathered}\text{重排项与新势投影}\\R=\sum_cg_c'\phi_cS_c\\\texttt{functional.py}\end{gathered}$$"]
    K["$$\begin{gathered}\text{能量与场残差}\\E_{\mathrm{no\,CM}},\quad\mathcal R\\\texttt{functional.py}\\\texttt{spherical.py}\end{gathered}$$"]
    L{"场残差及已启用的能量判据达标？<br/>spherical.py<br/>solver_controls.py"}
    M["Anderson 更新或线性回退<br/>scf_mixing.py<br/>spherical.py"]
    N["半径、质心修正及可选变分检查<br/>spherical.py<br/>spherical_cm.py"]
    O["按设置输出 result、history、profiles、state、status<br/>runtime.py<br/>solver_controls.py<br/>results.py"]
    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
    J --> K
    K --> L
    L -->|否| M
    M --> D
    L -->|是| N
    N --> O
```

</details>

## 源码对应关系

图中每个节点的源码文件列在这里。文件路径相对于仓库根目录，点击可打开具体实现。

| 节点 | 步骤 | 对应代码文件 |
|---|---|---|
| A | 输入与 DD-ME2 参数 | [`src/finite_nucleus/config/cli.py`](../src/finite_nucleus/config/cli.py)<br/>[`src/finite_nucleus/config/resolution.py`](../src/finite_nucleus/config/resolution.py)<br/>[`src/finite_nucleus/interactions/parameters.py`](../src/finite_nucleus/interactions/parameters.py) |
| B | 径向网格与 Dirac 基组 | [`src/finite_nucleus/basis/spherical_basis.py`](../src/finite_nucleus/basis/spherical_basis.py)<br/>[`src/finite_nucleus/basis/radial.py`](../src/finite_nucleus/basis/radial.py) |
| C | 初始局域势或恢复检查点 | [`src/finite_nucleus/solvers/solver_controls.py`](../src/finite_nucleus/solvers/solver_controls.py) |
| D | Dirac 对角化 | [`src/finite_nucleus/basis/spherical_basis.py`](../src/finite_nucleus/basis/spherical_basis.py) |
| E | 填充正能轨道 | [`src/finite_nucleus/basis/spherical_basis.py`](../src/finite_nucleus/basis/spherical_basis.py) |
| F | 正规密度矩阵 | [`src/finite_nucleus/basis/spherical_basis.py`](../src/finite_nucleus/basis/spherical_basis.py) |
| G | 径向密度与场源 | [`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py) |
| H | 更新密度依赖顶角 | [`src/finite_nucleus/interactions/parameters.py`](../src/finite_nucleus/interactions/parameters.py) |
| I | Hartree 与库仑场 | [`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py)<br/>[`src/finite_nucleus/numerics/radial.py`](../src/finite_nucleus/numerics/radial.py) |
| J | 重排项与新势投影 | [`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py) |
| K | 能量与场残差 | [`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py)<br/>[`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py) |
| L | 场残差及已启用的能量判据达标？ | [`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py)<br/>[`src/finite_nucleus/solvers/solver_controls.py`](../src/finite_nucleus/solvers/solver_controls.py) |
| M | Anderson 更新或线性回退 | [`src/finite_nucleus/solvers/scf_mixing.py`](../src/finite_nucleus/solvers/scf_mixing.py)<br/>[`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py) |
| N | 半径、质心修正及可选变分检查 | [`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py)<br/>[`src/finite_nucleus/observables/spherical_cm.py`](../src/finite_nucleus/observables/spherical_cm.py) |
| O | 按设置输出 result、history、profiles、state、status | [`src/finite_nucleus/config/runtime.py`](../src/finite_nucleus/config/runtime.py)<br/>[`src/finite_nucleus/solvers/solver_controls.py`](../src/finite_nucleus/solvers/solver_controls.py)<br/>[`src/finite_nucleus/solvers/results.py`](../src/finite_nucleus/solvers/results.py) |
