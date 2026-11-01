# DD-LZ1 Ca48 结果生成架构与公式

[打开独立 SVG 架构图](./DD-LZ1_Ca48_architecture.svg)

本文解释 `validation/results/DD-LZ1_Ca48/result.json` 是怎样由程序计算出来的。对象是球形、偶偶核 `48Ca`，计算模式为 `rh`，即密度依赖 Hartree。输入配置来自 `examples/DD-LZ1_Ca48.json`，参数快照来自 `validation/results/DD-LZ1_Ca48/resolved_config.json`。

这次运行的关键事实如下：

- $Z=20,\;N=28,\;A=48$，DD-LZ1，$R=18\ {\rm fm}$，$\Delta r=0.1\ {\rm fm}$。
- scf=anderson，混合率 $0.25$，场残差容限 $10^{-5}\ {\rm MeV}$。
- DD-LZ1 的 `fitted_ph_mode` 是 `rh`，入口会强制 `fock_scale=0`。因此本结果没有 Fock 交换贡献，`exchange_energies` 的四个值均为零。
- 结果在第 32 次迭代停止，最终场残差为 $9.6829110134\times10^{-6}\ {\rm MeV}$。

## 架构图

下面的图是从配置到 `result.json` 的完整数据流。方框中的公式使用实际代码中的离散量，虚线框表示这次 `DD-LZ1/rh` 运行被关闭的通用 Fock 支路。

![DD-LZ1 Ca48 计算架构，包含已排版的 LaTeX 公式、SCF 收敛分支和关闭的 Fock 支路](./DD-LZ1_Ca48_architecture.svg)

SVG 已将公式排版为矢量字形，不依赖 Markdown 查看器的 Mermaid 或 LaTeX 插件。正文的行内公式使用 `$...$`，独立公式使用 `$$...$$`；VS Code 中按 `Ctrl+Shift+V` 打开 Markdown 预览。修改图后可运行 `python scripts/render_architecture.py` 重新生成 SVG。

<details>
<summary>可编辑的 Mermaid 源码，数学标签使用双美元分隔符</summary>

以下源码需要支持数学标签的 Mermaid 渲染器；上面的 SVG 可直接显示。

```mermaid
flowchart TB
    accTitle: DD-LZ1 Ca48 Hartree calculation
    accDescr: 配置和基组进入 SCF 自洽迭代；未收敛时混合后继续，收敛后计算半径和质心修正。Fock 支路关闭。

    A["$$\begin{gathered}\text{输入 JSON}\\Z=20,\ N=28,\ A=48\\\texttt{run.py}\\\texttt{cli.py}\end{gathered}$$"]
    B["配置解析与参数校验<br/>resolution.py<br/>parameters.py"]
    C["$$\begin{gathered}\text{网格与 Dirac 基组}\\r_i=i\Delta r,\quad G,F,T_\kappa\\\texttt{spherical\_basis.py}\\\texttt{radial.py}\end{gathered}$$"]
    D["$$\begin{gathered}\text{密度依赖顶角}\\g_\sigma(\rho_B),\ g_\omega(\rho_B),\ g_\rho(\rho_B)\\\texttt{parameters.py}\end{gathered}$$"]
    E["$$\begin{gathered}\text{初始局域势}\\W(r)=\frac{1}{1+\exp[(r-1.2A^{1/3})/0.65]}\\\texttt{solver\_controls.py}\end{gathered}$$"]
    F["SCF 迭代入口<br/>spherical.py"]
    G["$$\begin{gathered}\text{Dirac 对角化}\\H_{t\kappa}v_a=\epsilon_a v_a\\\texttt{spherical\_basis.py}\end{gathered}$$"]
    H["$$\begin{gathered}\text{填充正能级}\\\epsilon_a>0,\quad d_\kappa=2|\kappa|\\\texttt{spherical\_basis.py}\end{gathered}$$"]
    I["$$\begin{gathered}\text{正规密度矩阵}\\\rho_{t\kappa}=\sum_{a\in\mathrm{occ}}n_a v_a v_a^{\mathsf T}\\\texttt{spherical\_basis.py}\end{gathered}$$"]
    J["$$\begin{gathered}\text{重构径向密度}\\\rho_t,\ \rho_t^s,\ \rho_B,\ \rho_3\\\texttt{functional.py}\end{gathered}$$"]
    K["$$\begin{gathered}\text{Hartree 场与重排项}\\U_c=g_c\phi_c,\quad R=\sum_c g'_c\phi_c S_c\\\texttt{functional.py}\\\texttt{radial.py}\end{gathered}$$"]
    L["$$\begin{gathered}\text{组装单粒子势}\\V_n,V_p,S\ \longrightarrow\ V_{t\kappa}\\\texttt{functional.py}\\\texttt{spherical\_basis.py}\end{gathered}$$"]
    M["$$\begin{gathered}\text{能量}\\E_{\mathrm{no\,CM}}=K+\sum_c E_c^{\mathrm{dir}}-AM\\\texttt{functional.py}\end{gathered}$$"]
    N["$$\begin{gathered}\text{场残差}\\\mathcal R_k=\max|V^{\mathrm{new}}-V^{\mathrm{old}}|\\\texttt{spherical.py}\end{gathered}$$"]
    O{"场残差达标且满足已启用的能量判据？<br/>spherical.py<br/>solver_controls.py"}
    P["$$\begin{gathered}\text{Anderson 更新或线性回退}\\x_{\mathrm{new}}=x+Bf-(\Delta X+B\Delta F)\gamma\\\texttt{scf\_mixing.py}\\\texttt{spherical.py}\end{gathered}$$"]
    Q["$$\begin{gathered}\text{半径与微观质心修正}\\E_{\mathrm{CM}}=-\frac{(\hbar c)^2P^2}{2MA}\\\texttt{spherical.py}\\\texttt{spherical\_cm.py}\end{gathered}$$"]
    R["$$\begin{gathered}\text{变分检查}\\\frac{dE}{d\theta}\ \leftrightarrow\ \frac{E(\theta+h)-E(\theta-h)}{2h}\\\texttt{spherical.py}\end{gathered}$$"]
    S["输出 result、history、profiles、state、status<br/>runtime.py<br/>solver_controls.py<br/>results.py"]
    X["$$\begin{gathered}\text{Fock 交换支路关闭}\\\texttt{fock\_scale}=0,\quad V^F=0\\\texttt{functional.py}\\\texttt{native.py}\end{gathered}$$"]

    A --> B
    B --> C
    B --> D
    C --> E
    C --> F
    D --> F
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
    D --> J
    J --> K
    J -.-> X
    K --> L
    L --> M
    L --> N
    M --> O
    N --> O
    O -->|否| P
    P --> F
    O -->|是| Q
    Q -->|启用变分检查| R
    Q -->|跳过变分检查| S
    R --> S

    classDef disabled fill:#fff1f2,stroke:#be123c,stroke-dasharray:6 4,color:#881337
    class X disabled
```

</details>

## 节点与代码文件

图内每个节点底部标注对应代码文件名，SVG 中的文件名可点击。完整相对路径如下；Fock 支路在本例禁用，表中仍列出通用实现所在文件。

| 节点 | 步骤 | 对应代码文件 |
|---|---|---|
| A | 1  输入配置 | [`run.py`](../run.py)<br/>[`src/finite_nucleus/config/cli.py`](../src/finite_nucleus/config/cli.py) |
| B | 2  解析与校验 | [`src/finite_nucleus/config/resolution.py`](../src/finite_nucleus/config/resolution.py)<br/>[`src/finite_nucleus/interactions/parameters.py`](../src/finite_nucleus/interactions/parameters.py) |
| C | 3  网格与 Dirac HO 基 | [`src/finite_nucleus/basis/spherical_basis.py`](../src/finite_nucleus/basis/spherical_basis.py)<br/>[`src/finite_nucleus/basis/radial.py`](../src/finite_nucleus/basis/radial.py) |
| D | 密度依赖顶角 | [`src/finite_nucleus/interactions/parameters.py`](../src/finite_nucleus/interactions/parameters.py) |
| E | 4  初始局域势 | [`src/finite_nucleus/solvers/solver_controls.py`](../src/finite_nucleus/solvers/solver_controls.py) |
| F | SCF 迭代入口 | [`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py) |
| G | Dirac 对角化 | [`src/finite_nucleus/basis/spherical_basis.py`](../src/finite_nucleus/basis/spherical_basis.py) |
| H | 填充正能级 | [`src/finite_nucleus/basis/spherical_basis.py`](../src/finite_nucleus/basis/spherical_basis.py) |
| I | 正规密度矩阵 | [`src/finite_nucleus/basis/spherical_basis.py`](../src/finite_nucleus/basis/spherical_basis.py) |
| J | 径向粒子与标量密度 | [`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py) |
| K | Hartree 场与重排项 | [`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py)<br/>[`src/finite_nucleus/numerics/radial.py`](../src/finite_nucleus/numerics/radial.py) |
| L | 组装并投影新势 | [`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py)<br/>[`src/finite_nucleus/basis/spherical_basis.py`](../src/finite_nucleus/basis/spherical_basis.py) |
| M | 能量 | [`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py) |
| N | 场残差 | [`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py) |
| O | 收敛判据 | [`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py)<br/>[`src/finite_nucleus/solvers/solver_controls.py`](../src/finite_nucleus/solvers/solver_controls.py) |
| P | Anderson 混合或线性回退 | [`src/finite_nucleus/solvers/scf_mixing.py`](../src/finite_nucleus/solvers/scf_mixing.py)<br/>[`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py) |
| Q | 6  半径与质心修正 | [`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py)<br/>[`src/finite_nucleus/observables/spherical_cm.py`](../src/finite_nucleus/observables/spherical_cm.py) |
| R | 7  变分检查 | [`src/finite_nucleus/solvers/spherical.py`](../src/finite_nucleus/solvers/spherical.py) |
| S | 8  输出文件 | [`src/finite_nucleus/config/runtime.py`](../src/finite_nucleus/config/runtime.py)<br/>[`src/finite_nucleus/solvers/solver_controls.py`](../src/finite_nucleus/solvers/solver_controls.py)<br/>[`src/finite_nucleus/solvers/results.py`](../src/finite_nucleus/solvers/results.py) |
| X | Fock 支路 | [`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py)<br/>[`src/finite_nucleus/numerics/native.py`](../src/finite_nucleus/numerics/native.py) |

## 1. 输入、网格和基组

先由配置解析器确定

$$
A=N+Z=48,\qquad
\Delta r=0.1\ {\rm fm},\qquad
r_i=i\Delta r,\quad i=1,\ldots,n_r,
$$

并使用原点被省略的梯形权重

$$
w_i=\Delta r\quad(i<n_r),\qquad w_{n_r}=\frac{\Delta r}{2}.
$$

振子长度由代码的默认公式给出

$$
b=\sqrt{\frac{(\hbar c)^2}{M\,41A^{-1/3}}}
  =1.9173073853\ {\rm fm},
\qquad \hbar c=197.3269804\ {\rm MeV\,fm},
$$

其中 $M=938.9\ {\rm MeV}$。每个 $\kappa$ 块的约化径向振子函数是

$$
u_{nl}(r)=N_{nl}x^{l+1}e^{-x^2/2}
L_n^{l+1/2}(x^2),
\qquad x=r/b.
$$

上分量使用 $\ell_u=\ell(\kappa)$，下分量使用 $\ell_l=\ell(-\kappa)$。代码还直接使用解析的二阶动量作用

$$
p^2u_{nl}(r)=
\left[\frac{4n+2l+3}{b^2}-\frac{r^2}{b^4}\right]u_{nl}(r).
$$

在每个 $\kappa$ 块，Dirac 动能矩阵写成

$$
T_\kappa=
\begin{pmatrix}
 M & T_{UL}\\
 T_{LU} & -M
\end{pmatrix},
\qquad
T_{LU}=\hbar c\int dr\,F(r)\left(\frac{d}{dr}+\frac{\kappa}{r}\right)G(r).
$$

## 2. 每次 SCF 迭代中的轨道和密度

对中子 $t=n$ 和质子 $t=p$，以及每个 $\kappa$，解有限基组本征问题

$$
H_{t\kappa}v_{t\kappa a}
 =\epsilon_{t\kappa a}v_{t\kappa a},
\qquad
H_{t\kappa}=T_\kappa+V_{t\kappa}.
$$

只保留 $\epsilon>0$ 的轨道，并按能量从低到高填充。一个完整球壳的简并度为

$$
d_\kappa=2|\kappa|.
$$

本例填满 $N=28$ 个中子和 $Z=20$ 个质子。每个块的正规密度矩阵为

$$
\rho_{t\kappa}=\sum_{a\in occ} n_a\,v_{t\kappa a}v_{t\kappa a}^{\mathsf T},
$$

其中闭壳层 $n_a=1$，简并度在后续径向密度和能量求和中显式乘入。

如果 $G_{t\kappa}(r)$ 和 $F_{t\kappa}(r)$ 是由基组重构的上、下分量，则代码计算

$$
\rho_t(r)=\sum_\kappa\frac{d_\kappa}{4\pi r^2}
       \left[G_{t\kappa}(r)^2+F_{t\kappa}(r)^2\right],
$$

$$
\rho^s_t(r)=\sum_\kappa\frac{d_\kappa}{4\pi r^2}
       \left[G_{t\kappa}(r)^2-F_{t\kappa}(r)^2\right].
$$

组合源为

$$
\rho_B=\rho_n+\rho_p,\qquad
\rho_s=\rho^s_n+\rho^s_p,\qquad
\rho_3=\rho_n-\rho_p.
$$

动能项的离散形式是

$$
K=\sum_{t,\kappa}d_\kappa\,{\rm Tr}(T_\kappa\rho_{t\kappa}).
$$

## 3. DD-LZ1 的密度依赖耦合

令 $x=\rho_B/\rho_0$，其中

$$
\rho_0=0.1581\ {\rm fm}^{-3}.
$$

对 $c=\sigma,\omega$，代码使用

$$
g_c(\rho_B)=g_c^0a_c
\frac{1+b_c(x+d_c)^2}{1+c_c(x+d_c)^2}.
$$

$\rho$ 介子耦合为

$$
g_\rho(\rho_B)=g_\rho^0e^{-a_\rho x},
\qquad g_\pi(\rho_B)=0.
$$

由于场方程需要密度导数，代码同时计算

$$
\frac{dg_c}{d\rho_B}=
\frac{g_c^0a_c\,2(x+d_c)(b_c-c_c)}
 {\rho_0[1+c_c(x+d_c)^2]^2},
$$

$$
\frac{dg_\rho}{d\rho_B}=
-\frac{a_\rho g_\rho^0e^{-a_\rho x}}{\rho_0}.
$$

本次快照中的主要参数为

$$
\begin{aligned}
&g_\sigma^0=10.3004049568,\quad g_\omega^0=12.9991131507,\quad g_\rho^0=7.575467,\\
&m_\sigma=538.619216\ {\rm MeV},\quad m_\omega=783\ {\rm MeV},\quad m_\rho=769\ {\rm MeV},\\
&a_\sigma=1.23825176975,\ b_\sigma=1.763627,\ c_\sigma=2.308928,\ d_\sigma=0.379957,\\
&a_\omega=1.16456951690,\ b_\omega=0.418273,\ c_\omega=0.538663,\ d_\omega=0.786649,\quad a_\rho=0.776095.
\end{aligned}
$$

## 4. Yukawa 场、重排项和单粒子势

每个介子质量换成自然单位

$$
\mu_c=m_c/(\hbar c).
$$

球对称径向传播子 $K_\ell^c(r,r')$ 在 Hartree 部分使用 $\ell=0$。对 $\mu_c>0$，其代码实现等价于

$$
K_\ell^c(r,r')
=\frac{I_{\ell+1/2}(\mu_cr_<)K_{\ell+1/2}(\mu_cr_>)}{\sqrt{rr'}},
$$

其中 $r_< =\min(r,r')$，$r_> =\max(r,r')$。库仑道取 $\mu=0$，使用

$$
K_\ell^{C}(r,r')=
\frac{(r_</r_>)^\ell}{(2\ell+1)r_>}.
$$

定义源

$$
S_\sigma=\rho_s,\quad S_\omega=\rho_B,\quad
S_\rho=\rho_3,\quad S_C=\rho_p.
$$

代码在径向网格上计算

$$
\phi_c(r_i)=s_c\hbar c\sum_jK_0^c(r_i,r_j)
 w_jr_j^2g_c(r_j)S_c(r_j),
$$

$$
U_c(r_i)=g_c(r_i)\phi_c(r_i),
\qquad s_\sigma=-1,\quad s_\omega=s_\rho=s_C=+1.
$$

直接能量为

$$
E_c^{dir}=\frac12\,4\pi\sum_iw_ir_i^2U_c(r_i)S_c(r_i).
$$

密度依赖带来重排势

$$
R(r_i)=\sum_{c=\sigma,\omega,\rho}
\frac{dg_c}{d\rho_B}(r_i)\phi_c(r_i)S_c(r_i)
=\sum_c\frac{dg_c/d\rho_B}{g_c}U_cS_c.
$$

本例没有 $\delta$ 扩展，因而中子和质子的局域势为

$$
V_n=U_\omega+U_\rho+R,
\qquad
V_p=U_\omega-U_\rho+U_C+R,
\qquad S=U_\sigma.
$$

最终投影到 Dirac 基组的块矩阵是

$$
V_{t\kappa}=P_\kappa^{\mathsf T}
\begin{pmatrix}V_t+S&0\\0&V_t-S\end{pmatrix}
P_\kappa+V_{t\kappa}^{F}.
$$

本次 $V^F=0$，因为 `fock_scale=0`。因此 Fock 的角动量耦合、非局域矩阵和交换能都没有进入本次数值。

## 5. 能量、残差和 Anderson 更新

每轮由泛函返回

$$
E_{no\,CM}=K+\sum_cE_c^{dir}+\sum_cE_c^{ex}-AM.
$$

DD-LZ1/Ca48 的直接能量分解为

$$
\begin{aligned}
E_\sigma^{dir}&=-6947.007929715503\ {\rm MeV},\\
E_\omega^{dir}&=+5820.736570752120\ {\rm MeV},\\
E_\rho^{dir}&=+14.157374195149\ {\rm MeV},\\
E_C^{dir}&=+80.439747245672\ {\rm MeV},\\
\sum_cE_c^{dir}&=-1031.674237522560\ {\rm MeV}.
\end{aligned}
$$

由 $K=45691.7441988894\ {\rm MeV}$、$AM=48\times938.9=45067.2\ {\rm MeV}$，得到

$$
E_{no\,CM}=45691.7441988894-1031.6742375226-45067.2
=-407.130038633142\ {\rm MeV}.
$$

场残差定义为

$$
\mathcal R_k=\max_{t,\kappa,i,j}
\left|V_{t\kappa,ij}^{new}-V_{t\kappa,ij}^{old}\right|.
$$

本次使用 safeguarded Anderson mixing。把所有势按尺度 $s$ 归一化，记

$$
x=V/s,\qquad f=(V^{target}-V)/s.
$$

线性更新是

$$
x_{new}=x+Bf,
$$

而 Anderson 外推写成

$$
x_{new}=x+Bf-(\Delta X+B\Delta F)\gamma,
\qquad
\gamma=\arg\min_\gamma\|f-\Delta F\gamma\|_2.
$$

代码对步长、条件数和残差增长做边界保护，异常时退回线性步。停止条件是场残差小于容限，并且在设置了 `energy_tolerance` 时还要求相邻两轮能量差满足该容限。本结果在第 32 轮达到

$$
\mathcal R_{32}=9.6829110134\times10^{-6}\ {\rm MeV}.
$$

## 6. 微观质心修正和半径

由占据轨道计算一体项

$$
P_{dir,s}=\sum_{a\in s}d_a\langle a|p^2|a\rangle,
\qquad
R_{dir,s}=\sum_{a\in s}d_a\langle a|r^2|a\rangle.
$$

对同种粒子轨道对 $a,b$，定义角向偶极矩阵 $A_{ab}$，以及

$$
R_{ab}=\sum_q\left[\int dr\,u_{aq}^*(r)u_{bq}(r)r\,w(r)\right]A_{ab,q},
$$

$$
P_{ab}=-i\sum_q\left[\int dr\,u_{aq}^*(r)
\left(u'_{bq}(r)+\frac{\Delta l_q}{r}u_{bq}(r)\right)w(r)\right]A_{ab,q}.
$$

交换收缩和总方差为

$$
P_{ex,s}=\sum_{a,b\in s}|P_{ab}|^2,
\quad R_{ex,s}=\sum_{a,b\in s}|R_{ab}|^2,
$$

$$
P^2=\sum_s(P_{dir,s}-P_{ex,s}),\qquad
R^2=\sum_s(R_{dir,s}-R_{ex,s}).
$$

质心能量为

$$
E_{CM}^{micro}=-\frac{(\hbar c)^2P^2}{2MA}.
$$

本例

$$
P^2=42.482193332641-23.333664498725
=19.148528833916\ {\rm fm}^{-2},
$$

$$
E_{CM}^{micro}=-8.272138196830\ {\rm MeV},
\qquad
E_{no\,CM}+E_{CM}^{micro}=-415.402176829972\ {\rm MeV}.
$$

代码同时报告振子估计

$$
E_{CM}^{osc}=-\frac34\,41A^{-1/3}
=-8.461188575292\ {\rm MeV},
$$

Long 2006 分量诊断在本例给出

$$
E_{CM}^{Long2006}=-8.763921652897\ {\rm MeV},
\qquad
E_{no\,CM}+E_{CM}^{Long2006}=-415.893960286039\ {\rm MeV}.
$$

以及不含上下 Dirac 分量干涉的 Long 2006 分量诊断值。后者是诊断，不替代 `energy_cm_mev`。

实验室半径先由密度得到

$$
N_t=4\pi\sum_iw_ir_i^2\rho_t(r_i),
\qquad
\langle r^2\rangle_t=
\frac{4\pi\sum_iw_ir_i^4\rho_t(r_i)}{N_t},
\qquad r_t^{rms}=\sqrt{\langle r^2\rangle_t}.
$$

数值为

$$
r_n^{rms}=3.549458208611\ {\rm fm},\qquad
r_p^{rms}=3.378206335113\ {\rm fm}.
$$

质子有限尺寸项使用 $0.64\ {\rm fm}^2$，所以简单电荷半径是

$$
r_{ch,\,simple}=\sqrt{(r_p^{rms})^2+0.64}
=3.471639100281\ {\rm fm}.
$$

微观质心对每个物种的修正为

$$
\delta r_s^2=-\frac{2R_s^2}{AN_s}+\frac{R^2}{A^2}.
$$

本例

$$
\delta r_n^2=-0.122128758951\ {\rm fm}^2,
\qquad
\delta r_p^2=-0.119898690087\ {\rm fm}^2.
$$

因此

$$
r_{n,int}=\sqrt{(r_n^{rms})^2+\delta r_n^2}=3.532212453368\ {\rm fm},
$$

$$
r_{p,int}=\sqrt{(r_p^{rms})^2+\delta r_p^2}=3.360413568671\ {\rm fm},
$$

$$
r_{ch}=\sqrt{(r_p^{rms})^2+0.64+\delta r_p^2}
=3.454327626690\ {\rm fm}.
$$

## 7. 变分检查和输出文件

当 `check_variation=true` 时，代码选取一个占据轨道 $v$ 和同块正交方向 $d$，构造

$$
v(\theta)=\cos\theta\,v+\sin\theta\,d,
$$

并更新该块的密度矩阵。解析导数为

$$
\left.\frac{dE}{d\theta}\right|_{analytic}
=2d_\kappa\,t(\theta)^{\mathsf T}
\left[T_\kappa+V_{t\kappa}\right]v(\theta),
$$

数值导数使用中心差分

$$
\left.\frac{dE}{d\theta}\right|_{numeric}
=\frac{E(\theta+h)-E(\theta-h)}{2h},
\qquad h=10^{-5}.
$$

结果为

$$
\begin{aligned}
dE/d\theta|_{analytic}&=-132.726513738158\ {\rm MeV},\\
dE/d\theta|_{numeric}&=-132.726513402304\ {\rm MeV},\\
\Delta&=-3.3585\times10^{-7}\ {\rm MeV},
\end{aligned}
$$

小于 $2\times10^{-5}\ {\rm MeV}$，所以 `passed=true`。

最终输出由入口程序写入：

- `result.json`：最终能量、半径、质心、占据能级、参数和变分检查。
- `history.json` 与 `iterations.jsonl`：每一轮 $E_{no\,CM}$ 和场残差。
- `profiles.csv`、`profiles.npz`：径向网格和中子、质子密度。
- `state.npz`：重启所需的势和占据轨道信息。
- `status.json`：本次运行成功以及耗时。

需要注意，这个历史 `result.json` 顶层没有现行 `src/finite_nucleus/config/runtime.py` 会追加的 `selected_observables` 字段。它不影响上面列出的核心计算字段，现行入口只是在这些结果之上再提供可选的能量和电荷半径约定。

