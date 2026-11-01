# NL3 Ca48 非线性 Hartree 计算架构与公式

[打开独立 SVG 架构图](./NL3_Ca48_architecture.svg)

[所有架构图](./ARCHITECTURES.md)

![NL3 Ca48 计算架构，区分外层自洽迭代与内层非线性介子场求根](./NL3_Ca48_architecture.svg)

本图依据现有输入 [`examples/NL3_Ca48.json`](../examples/NL3_Ca48.json) 和当前 Python 源码，说明 $Z=20$、$N=28$ 的球形无配对 Hartree 流程，不代表本次重新执行了计算。NL3 使用常数顶角与显式非线性介子场，不使用 DD-ME2 的密度依赖有理函数。

公式在 SVG 中已经排版为矢量字形。正文使用 `$...$` 与 `$$...$$`，在 VS Code 按 `Ctrl+Shift+V` 预览。

运行 `python scripts/render_model_architectures.py` 可重新生成架构图。

## 配置与外层轨道更新

示例为 `calculation=rh`，使用 14 个 HO 主壳、$|\kappa|\leq4$、$\Delta r=0.1\ \mathrm{fm}$、$r_{\max}=18\ \mathrm{fm}$。Fock 与配对关闭。`check_variation=true`，因此收敛后的轨道旋转导数检查在此示例中启用。

每轮以当前势对角化 $H_{t\kappa}=T_\kappa+V_{t\kappa}$，填充正能轨道，构造正规密度矩阵

$$
\rho_{t\kappa}=\sum_{a\in\mathrm{occ}}n_av_av_a^{\mathsf T},\qquad d_\kappa=2|\kappa|.
$$

再重构 $\rho_s$、$\rho_B$、$\rho_3=\rho_n-\rho_p$ 和质子密度。初始势与有效检查点的恢复路径共用 `solver_controls.py`。

## 常顶角与非线性内层求解

当前实现采用 `NonlinearParameters` 的约定：

$$
\Phi=g_\sigma\sigma,\qquad W=g_\omega\omega_0,\qquad
B=g_\rho^{\mathrm{lit}}b_0,\qquad
g_\rho^{\mathrm{API}}=\frac{g_\rho^{\mathrm{lit}}}{2}.
$$

$B$ 的源采用中子减质子约定。NL3 的 $\kappa_\sigma=3.8599\ \mathrm{MeV}$、$\lambda_\sigma=-0.015905$、$\zeta_\omega=0$、$\Lambda_{\omega\rho}=0$，因此只保留标量场的三次与四次自相互作用：

$$
\mathcal L_{\mathrm{NL}}=-\frac{\kappa_\sigma\Phi^3}{6}-\frac{\lambda_\sigma\Phi^4}{24}.
$$

这里 $\kappa_\sigma$ 是非线性参数，不是 Dirac 角量子数 $\kappa$。令 $\mathsf K_c$ 包含传播子及径向权重 $w_i r_i^2$。每轮外层迭代都调用内层求根，求解离散积分方程

$$
\Phi=\hbar c\,g_\sigma^2\mathsf K_\sigma[\rho_s]
-\frac{g_\sigma^2}{(\hbar c)^2}\mathsf K_\sigma\left[\frac{\kappa_\sigma\Phi^2}{2}+\frac{\lambda_\sigma\Phi^3}{6}\right],
$$

$$
W=\hbar c\,g_\omega^2\mathsf K_\omega[\rho_B],\qquad
B=\frac{\hbar c\,(g_\rho^{\mathrm{lit}})^2}{2}\mathsf K_\rho[\rho_3].
$$

`NonlinearMesonFields.solve` 使用解析 Jacobian 的 `scipy.optimize.root`，将 $\Phi,W,B$ 一起传入求解。对 NL3，向量两条方程在关闭相应非线性系数后退化为线性方程。内层要求最大方程残差不超过 $2\times10^{-8}\ \mathrm{MeV}$；失败会终止，而不是继续把未解好的介子场送回外层。

本模型的 $dg_c/d\rho_B=0$，因此密度依赖重排项 $R=0$。非线性效应来自显式场方程与能量项，不能以重排项替代。

## 势矩阵、能量与收敛

$$
S=-\Phi,\qquad V_n=W+\frac B2,\qquad
V_p=W-\frac B2+U_C.
$$

这些局域势投影到 Dirac 基组，得到下一轮场矩阵。能量由含静质量的动能、半源场能量、非线性修正及静质量扣除组成：

$$
E_{\mathrm{no\,CM}}=K+\sum_cE_c^{\mathrm{dir}}+\Delta E_\sigma-AM,
$$

$$
\Delta E_\sigma=\frac{1}{(\hbar c)^3}\int d^3r
\left[-\frac{\kappa_\sigma\Phi^3}{12}-\frac{\lambda_\sigma\Phi^4}{24}\right].
$$

此处求和表示通常的半源场项，非线性修正另列；程序输出的 `direct_energies` 已包含 `sigma_nonlinear`，重新求和时不要重复加入。

外层残差为

$$
\mathcal R=\max_{t,\kappa}|V_{t\kappa}^{\mathrm{new}}-V_{t\kappa}^{\mathrm{old}}|.
$$

示例要求 $\mathcal R<10^{-5}\ \mathrm{MeV}$，使用混合率 $0.25$ 的 Anderson 更新及已有的保护回退逻辑。`energy_tolerance` 仅在用户启用时额外检查相邻轮 $|\Delta E_{\mathrm{no\,CM}}|$。外层达到迭代上限会报告失败。

收敛后计算半径与质心修正，并按示例启用的 `check_variation` 做轨道旋转导数检查。检查只比较能量导数，不证明全空间稳定极小。随后按输出设置写结果、迭代历史、剖面、状态与检查点。

<details>
<summary>可编辑的 Mermaid 架构源码</summary>

```mermaid
flowchart TB
    accTitle: NL3 Ca48 nonlinear Hartree workflow
    accDescr: 外层更新轨道与密度，内层以解析 Jacobian 求非线性介子场；内层残差通过后组装新势，外层收敛后计算可观测量。
    A["$$\begin{gathered}\text{输入与 NL3 常顶角参数}\\Z=20,\ N=28,\ \mathrm{mode}=\mathrm{rh}\\\texttt{cli.py}\\\texttt{resolution.py}\\\texttt{parameters.py}\end{gathered}$$"]
    B["$$\begin{gathered}\text{径向网格与 Dirac 基组}\\G,F,T_\kappa\\\texttt{spherical\_basis.py}\\\texttt{radial.py}\end{gathered}$$"]
    C["初始局域势或恢复检查点<br/>solver_controls.py"]
    D["$$\begin{gathered}\text{Dirac 对角化}\\H_{t\kappa}v_a=\epsilon_av_a\\\texttt{spherical\_basis.py}\end{gathered}$$"]
    E["$$\begin{gathered}\text{填充正能轨道}\\d_\kappa=2|\kappa|,\quad\epsilon_a>0\\\texttt{spherical\_basis.py}\end{gathered}$$"]
    F["$$\begin{gathered}\text{正规密度矩阵}\\\rho_{t\kappa}=\sum_{a\in\mathrm{occ}}n_av_av_a^{\mathsf T}\\\texttt{spherical\_basis.py}\end{gathered}$$"]
    G["$$\begin{gathered}\text{径向密度与场源}\\\rho_s,\rho_B,\rho_3,\rho_p\\\texttt{functional.py}\end{gathered}$$"]
    H["$$\begin{gathered}\text{非线性积分方程与解析 Jacobian}\\F(\Phi,W,B)=0\\\texttt{nonlinear\_meson.py}\\\texttt{radial.py}\end{gathered}$$"]
    I["$$\begin{gathered}\text{内层介子求根及库仑场}\\\max|F|\leq2\times10^{-8}\ \mathrm{MeV}\\\texttt{nonlinear\_meson.py}\\\texttt{functional.py}\end{gathered}$$"]
    J["$$\begin{gathered}\text{组装新势并投影}\\S=-\Phi,\quad R=0\\\texttt{functional.py}\end{gathered}$$"]
    K["$$\begin{gathered}\text{含非线性修正的能量与场残差}\\E_{\mathrm{no\,CM}},\quad\mathcal R\\\texttt{nonlinear\_meson.py}\\\texttt{functional.py}\\\texttt{spherical.py}\end{gathered}$$"]
    L{"场残差及已启用的能量判据达标？<br/>spherical.py<br/>solver_controls.py"}
    M["Anderson 更新或线性回退<br/>scf_mixing.py<br/>spherical.py"]
    N["半径、质心修正及已启用的变分检查<br/>spherical.py<br/>spherical_cm.py"]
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
| A | 输入与 NL3 常顶角参数 | [`src/finite_nucleus/config/cli.py`](../src/finite_nucleus/config/cli.py)<br/>[`src/finite_nucleus/config/resolution.py`](../src/finite_nucleus/config/resolution.py)<br/>[`src/finite_nucleus/interactions/parameters.py`](../src/finite_nucleus/interactions/parameters.py) |
| B | 径向网格与 Dirac 基组 | [`src/finite_nucleus/basis/spherical_basis.py`](../src/finite_nucleus/basis/spherical_basis.py)<br/>[`src/finite_nucleus/basis/radial.py`](../src/finite_nucleus/basis/radial.py) |
| C | 初始局域势或恢复检查点 | [`src/finite_nucleus/solvers/solver_controls.py`](../src/finite_nucleus/solvers/solver_controls.py) |
| D | Dirac 对角化 | [`src/finite_nucleus/basis/spherical_basis.py`](../src/finite_nucleus/basis/spherical_basis.py) |
| E | 填充正能轨道 | [`src/finite_nucleus/basis/spherical_basis.py`](../src/finite_nucleus/basis/spherical_basis.py) |
| F | 正规密度矩阵 | [`src/finite_nucleus/basis/spherical_basis.py`](../src/finite_nucleus/basis/spherical_basis.py) |
| G | 径向密度与场源 | [`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py) |
| H | 非线性积分方程与解析 Jacobian | [`src/finite_nucleus/interactions/nonlinear_meson.py`](../src/finite_nucleus/interactions/nonlinear_meson.py)<br/>[`src/finite_nucleus/numerics/radial.py`](../src/finite_nucleus/numerics/radial.py) |
| I | 内层介子求根及库仑场 | [`src/finite_nucleus/interactions/nonlinear_meson.py`](../src/finite_nucleus/interactions/nonlinear_meson.py)<br/>[`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py) |
| J | 组装新势并投影 | [`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py) |
| K | 含非线性修正的能量与场残差 | [`src/finite_nucleus/interactions/nonlinear_meson.py`](../src/finite_nucleus/interactions/nonlinear_meson.py)<br/>[`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py)<br/>[`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py) |
| L | 场残差及已启用的能量判据达标？ | [`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py)<br/>[`src/finite_nucleus/solvers/solver_controls.py`](../src/finite_nucleus/solvers/solver_controls.py) |
| M | Anderson 更新或线性回退 | [`src/finite_nucleus/solvers/scf_mixing.py`](../src/finite_nucleus/solvers/scf_mixing.py)<br/>[`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py) |
| N | 半径、质心修正及已启用的变分检查 | [`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py)<br/>[`src/finite_nucleus/observables/spherical_cm.py`](../src/finite_nucleus/observables/spherical_cm.py) |
| O | 按设置输出 result、history、profiles、state、status | [`src/finite_nucleus/config/runtime.py`](../src/finite_nucleus/config/runtime.py)<br/>[`src/finite_nucleus/solvers/solver_controls.py`](../src/finite_nucleus/solvers/solver_controls.py)<br/>[`src/finite_nucleus/solvers/results.py`](../src/finite_nucleus/solvers/results.py) |

更完整的非线性约定见 [`NONLINEAR_HARTREE.md`](./NONLINEAR_HARTREE.md)。
