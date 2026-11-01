# RHFB 球形计算架构与公式

[打开独立 SVG 架构图](./RHFB_architecture.svg)

[所有架构图](./ARCHITECTURES.md)

![RHFB 架构：粒子数内循环、Dirac-Nambu 求解、ph 与 pp 双场自洽及收敛后处理](./RHFB_architecture.svg)

本图以 [PKO1 的氧18输入](../examples/PKO1_O18_rhfb.json) 为例，描述当前球形 Python 求解器的计算流程。示例的核素为 $Z=8$、$N=10$、$A=18$，ph 通道采用 PKO1，pp 通道采用 Gogny D1S，设置为 `calculation=rhfb`、`no_sea=full`。这是根据配置和源码绘制的架构，本文没有重新运行核素计算，也不报告新的能量或收敛结果。

公式使用 `$...$` 和 `$$...$$`。SVG 中的数学公式已排版为矢量字形，可直接打开；在 VS Code 中按 `Ctrl+Shift+V` 预览本文。修改图后运行 `python scripts/render_model_architectures.py` 重新生成。

## 1. 输入与两个相互作用通道

[config/resolution.py](../src/finite_nucleus/config/resolution.py) 校验核素、参数、基截断、配对力与模式，然后调用 [rhfb.py](../src/finite_nucleus/solvers/rhfb.py) 的 `solve_rhfb`。示例设置为：

| 设置 | 示例值 | 对计算的作用 |
| --- | --- | --- |
| parameter_set | PKO1 | ph 通道的密度依赖 Hartree-Fock 泛函 |
| shells / kappa_max | 12 / 4 | Dirac 谐振子基截断 |
| spacing / radius | 0.1 fm / 16.0 fm | 径向积分网格 |
| pairing_force | gogny_d1s | 有限程非局域配对泛函 |
| pairing_strength | 1 | 中子、质子配对力的默认整体乘数 |
| pairing_seed | 2 MeV | 冷启动配对场种子，不是固定配对隙 |
| no_sea | full | 完整 Dirac-Nambu 空间的指定平稳分支 |
| tolerance | $10^{-5}\ \mathrm{MeV}$ | ph 残差容限，未单设 pp 容限时也用于 pp |
| number_tolerance | 默认 $2\times10^{-9}$ | 每次 Bogoliubov 求解的绝对粒子数容限 |

ph 与 pp 是两个独立泛函。ph 接受正规密度矩阵，返回 Hartree 场、Fock 交换矩阵及密度依赖重排项；pp 接受异常密度矩阵，返回完整非局域配对场。二者都不把矩阵非对角元删除。

[Dirac 基组](../src/finite_nucleus/basis/spherical_basis.py) 构造径向网格、权重、上下分量与动能矩阵 $T_\kappa$。用 $\kappa$ 表示 Dirac 角量子数，用 $\kappa^{pp}$ 表示代码中名为 `kappa` 的配对张量。完整球壳的简并度为

$$
d_\kappa=2|\kappa|.
$$

初始 ph 与 pp 势由 Woods-Saxon 形状构造；pp 种子只投影到初始场的上分量。若配置了 `restart_file`，则校验检查点中的核素、基组和物理设置后读入 ph/pp 场，Anderson 历史重新建立。

## 2. 内层：固定场下求化学势与准粒子

对物种 $t=n,p$ 和每个 Dirac 块，

$$
h^D_{t\kappa}=T_\kappa+V_{t\kappa},\qquad
\widetilde h_{t\kappa}=h^D_{t\kappa}-M I.
$$

传入 Bogoliubov 模块的单粒子矩阵已经减去静质量，因此输出化学势 $\mu_t$ 也相对于该零点。实对称 Nambu 约定为

$$
\mathcal H_{t\kappa}(\mu_t)=
\begin{pmatrix}
\widetilde h_{t\kappa}-\mu_t I & \Delta_{t\kappa}\\
\Delta_{t\kappa} & -\widetilde h_{t\kappa}+\mu_t I
\end{pmatrix},
\qquad
\mathcal H_{t\kappa}
\begin{pmatrix} U_{\alpha}\\V_{\alpha}\end{pmatrix}
=E_{\alpha}
\begin{pmatrix} U_{\alpha}\\V_{\alpha}\end{pmatrix}.
$$

[dirac_bogoliubov.py](../src/finite_nucleus/pairing/dirac_bogoliubov.py) 在完整 Dirac 空间解矩阵并维持与空 Dirac 海连续相连的平稳分支。若径向块维数为 $D$、正常 Dirac 海态数为 $D_{\mathrm{sea}}$，则选取 $D-D_{\mathrm{sea}}$ 个最低正能准粒子和 $D_{\mathrm{sea}}$ 个最深负能准粒子，共 $D$ 列。`full` 不能理解成只取全部正能准粒子，也不是无约束填满 Dirac 海的最低 HFB 真空。

固定 $V,\Delta$ 时，内层根求解反复对角化并调节中子、质子的化学势，使

$$
N_t(\mu_t)=\sum_{\kappa}d_\kappa\operatorname{Tr}\rho_{t\kappa},
\qquad
|N_n-10|\leq\epsilon_N,\qquad |N_p-8|\leq\epsilon_N,
$$

其中 $\epsilon_N$ 对应 `number_tolerance`。粒子数在每次内层求解中满足。零配对时使用精确壳层填充，避免对不连续的粒子数函数直接求根。

`no_sea=projected` 是显式的另一种诊断选择：先按 $h^D$ 正能子空间投影，再调用 [bogoliubov.py](../src/finite_nucleus/pairing/bogoliubov.py)，最后把密度变换回原基。它与 `full` 分支不同。完整分支在有限配对下允许报告小的虚 Dirac 海占据，不会为得到零海占据而手动删除密度。

## 3. 正规密度与异常密度

对选定准粒子列，采用当前代码的实数约定，

$$
\rho_{t\kappa}=V_{t\kappa}V_{t\kappa}^{\mathsf T},
\qquad
\kappa^{pp}_{t\kappa}
=\frac{V_{t\kappa}U_{t\kappa}^{\mathsf T}
+U_{t\kappa}V_{t\kappa}^{\mathsf T}}{2}.
$$

实时间反演块的 $\kappa^{pp}$ 为对称矩阵，它不是完整磁量子数空间中的反对称配对张量。代码保留两种密度的非对角元。广义密度为

$$
\mathcal R_{t\kappa}=
\begin{pmatrix}
\rho_{t\kappa}&-\kappa^{pp}_{t\kappa}\\
-\kappa^{pp}_{t\kappa}&I-\rho_{t\kappa}
\end{pmatrix}.
$$

纯准粒子真空满足 $\mathcal R^2=\mathcal R$。零配对且开壳层等填充时可以是混合系综，此时不要求幂等，也不声称存在同样的纯真空 $U,V$ 表示。

## 4. 外层：ph 与 pp 场更新

[ph 泛函](../src/finite_nucleus/functionals/functional.py) 及其 [并行入口](../src/finite_nucleus/functionals/parallel_functional.py) 由 $\rho$ 更新 ph 场，示意为

$$
V^{\mathrm{new}}=V^H[\rho]+V^F[\rho]+V^R[\rho].
$$

$V^H$ 是直接项，$V^F$ 是非局域交换矩阵，$V^R$ 包含密度依赖顶角导数的重排项。实际通道随参数组而变，PKO1 不应被画成具有 PKA1 的非零 $\rho$ 张量顶角。

[配对模块](../src/finite_nucleus/pairing/pairing.py) 对异常密度作用完整有限程核，示意为

$$
\Delta^{\mathrm{new}}_{t\kappa}
=s_t\,\mathcal P_\kappa[\{\kappa^{pp}_{t\kappa'}\}].
$$

$s_t$ 是该物种的最终配对强度。$\mathcal P$ 已包含径向权重、角动量及自旋因子，不在此示意式外另补 $1/2$。Gogny D1S 默认采用 `long2010_radial` 上下分量约定和 `full` 自旋通道；TMR 调用 [separable_pairing.py](../src/finite_nucleus/pairing/separable_pairing.py)，仅支持 `upper`、`singlet`。

当前符号约定下，

$$
E_{\mathrm{pair},t}
=-\frac{1}{2}\sum_\kappa d_\kappa
\operatorname{Tr}(\Delta^{\mathrm{new}}_{t\kappa}\kappa^{pp}_{t\kappa}),
\qquad
E_{\mathrm{no\,CM}}=
E_{ph}[\rho]+E_{\mathrm{pair},n}+E_{\mathrm{pair},p}.
$$

配对能使用本轮新生成的配对场；能量和残差在混合前计算。`energy_particle_hole` 是 $E_{ph}$，`energy_no_cm` 已包含两种物种的配对能。

## 5. 双残差、粒子数与混合循环

ph 与 pp 残差是所有物种、所有块、所有矩阵元的绝对差最大值：

$$
\mathcal R_{ph}=\max_{t,\kappa,i,j}|V^{\mathrm{new}}_{t\kappa,ij}-V_{t\kappa,ij}|,
\qquad
\mathcal R_{pp}=\max_{t,\kappa,i,j}|\Delta^{\mathrm{new}}_{t\kappa,ij}-\Delta_{t\kappa,ij}|.
$$

外层结束必须同时满足

$$
\mathcal R_{ph}<\epsilon_{ph},\qquad
\mathcal R_{pp}<\epsilon_{pp},
$$

以及已经启用的能量差判据

$$
|E_{\mathrm{no\,CM}}^{(k)}-E_{\mathrm{no\,CM}}^{(k-1)}|<\epsilon_E.
$$

$\epsilon_{ph}$ 为 `tolerance`，$\epsilon_{pp}$ 为 `pairing_tolerance`，后者为空时沿用前者。`energy_tolerance=null` 时不附加能量条件；粒子数误差始终由内层检查。

未收敛时，Anderson 将 ph 和 pp 场一起打包更新，使用各自缩放与混合参数；选择线性混合时，

$$
V^{(k+1)}=V^{(k)}+\alpha_{ph}(V^{\mathrm{new}}-V^{(k)}),
\qquad
\Delta^{(k+1)}=\Delta^{(k)}+\alpha_{pp}(\Delta^{\mathrm{new}}-\Delta^{(k)}).
$$

随后返回 Bogoliubov 求解，重新满足粒子数约束。达到迭代上限仍未收敛则报错，输出入口写失败状态，不能把最后一轮当作成功解。

## 6. 收敛后处理与输出

收敛后，在数值简并子空间内同时对角化 $\rho$ 与 $\kappa^{pp}$，保留配对振幅符号，构造正规能级、占据数及配对隙。平均隙按代码的有符号 $uv$ 权重计算，只用正常单粒子能量期望 $h^D>0$ 的正规态：

$$
\overline\Delta_t=
\frac{\sum_a d_a\,\kappa^{pp}_a\Delta_a}
{\sum_a d_a\,\kappa^{pp}_a}.
$$

分母接近零时输出零平均隙并保留诊断。它不是占据数加权隙或人为固定的配对种子。

[hfb_cm.py](../src/finite_nucleus/observables/hfb_cm.py) 在变分求解后，用正规与异常收缩计算微观质心修正：

$$
E_{\mathrm{CM}}=-\frac{(\hbar c)^2}{2MA}\langle P^2\rangle,\qquad
E_{\mathrm{with\,CM}}=E_{\mathrm{no\,CM}}+E_{\mathrm{CM}}.
$$

这里 $\langle P^2\rangle$ 按代码的逆长度平方约定计算，单位是 $\mathrm{fm}^{-2}$，对应 `total_momentum_squared_inv_fm2`。

$r_t$ 由径向密度二阶矩得到。默认电荷半径包含微观位置质心修正与质子有限尺寸：

$$
r_{\mathrm{ch}}=\sqrt{r_p^2+\delta r_{p,\mathrm{CM}}^2+0.64\ \mathrm{fm}^2}.
$$

这些修正仅进入后处理，不反加到自洽方程。[output_conventions.py](../src/finite_nucleus/observables/output_conventions.py) 另按 `output.observables` 生成带明确口径的 `selected_observables`。

RHFB 后处理报告粒子数误差、广义密度幂等误差、交换子、海态耦合及正规基误差。这条路径没有 RH/RHF 的 `check_variation` 轨道旋转开关，不能把诊断画成该开关。成功时写 `result.json`、`history.json`、`status.json`，按设置保存 `state.npz` 和 `profiles.csv/.npz`，并保留 `resolved_config.json`。平稳收敛不等同于集体稳定极小或全局基态证明。

## 7. 与 RHB、无配对极限的关系

| 设置 | ph 通道 | pp 通道 | 含义 |
| --- | --- | --- | --- |
| `calculation=rhfb` | Hartree + Fock + 重排 | D1S 或 TMR | 本图完整配对流程 |
| `calculation=rhb` | Hartree + 相应重排或非线性场 | D1S 或 TMR | 入口强制 `fock_scale=0`，仍解 Bogoliubov 方程 |
| `pairing_strength=0`，无物种非零覆盖 | 保留所选 ph 模型 | $\Delta=0$ | 无配对极限；开壳层可等填充 |
| `pairing_strength_n/p` | 同上 | 分别覆盖物种强度 | 非空值是最终强度，不再与整体强度相乘 |

DD-ME2、NL3 等 Hartree 拟合应选择 `rhb` 而非强行打开交换。NL3 的 ph 内部还包括非线性介子场内层求解，详见 [NL3 架构](./NL3_Ca48_architecture.md)。

<details>
<summary>可编辑的 Mermaid 源码</summary>

以下数学标签需要支持数学排版的 Mermaid，页面顶部的 SVG 可直接显示。

```mermaid
flowchart TB
    accTitle: Spherical RHFB workflow
    accDescr: 内层满足粒子数约束，外层更新ph与pp场，双残差和已启用能量判据均达标后才后处理并输出。

    A["$$\begin{gathered}\text{输入与配置校验}\\ \text{PKO1 / RHFB / Gogny D1S}\\ Z=8,\ N=10,\ A=18\\\texttt{cli.py}\\\texttt{resolution.py}\end{gathered}$$"]
    B["$$\begin{gathered}\text{Dirac 谐振子基}\\ r_i,w_i,\ G,F,T_\kappa\\ d_\kappa=2|\kappa|\\\texttt{spherical\_basis.py}\\\texttt{radial.py}\end{gathered}$$"]
    C["$$\begin{gathered}\text{ph 泛函}\\ \text{Hartree + Fock + 重排}\\ V=V^H+V^F+V^R\\\texttt{parallel\_functional.py}\\\texttt{functional.py}\\\texttt{radial.py}\end{gathered}$$"]
    D["$$\begin{gathered}\text{pp 有限程配对核}\\ \text{Gogny D1S；可选 TMR}\\ \Delta=s_t\mathcal{P}[\kappa^{pp}]\\\texttt{pairing.py}\\\texttt{separable\_pairing.py}\end{gathered}$$"]
    E["$$\begin{gathered}\text{初始场或检查点}\\ \text{Woods-Saxon ph / pp}\\ V^{(0)},\ \Delta^{(0)}\\\texttt{solver\_controls.py}\\\texttt{rhfb.py}\end{gathered}$$"]
    F["$$\begin{gathered}\text{Dirac 海分支约定}\\ \text{full：完整空间平稳分支}\\ \text{projected：正能投影诊断}\\\texttt{dirac\_bogoliubov.py}\\\texttt{bogoliubov.py}\end{gathered}$$"]
    G["$$\begin{gathered}\text{内层 Bogoliubov 与粒子数根求解}\\ \mathcal{H}(\mu_t)(U,V)^{\mathsf{T}}=E(U,V)^{\mathsf{T}}\\ \sum_\kappa d_\kappa\mathrm{Tr}\rho_{t\kappa}=N_t\\\texttt{dirac\_bogoliubov.py}\\\texttt{bogoliubov.py}\end{gathered}$$"]
    H["$$\begin{gathered}\text{正规与异常密度}\\ \rho=VV^{\mathsf{T}}\\ \kappa^{pp}=\frac{VU^{\mathsf{T}}+UV^{\mathsf{T}}}{2}\\ \text{保留非对角元}\\\texttt{bogoliubov.py}\\\texttt{rhfb.py}\end{gathered}$$"]
    I["$$\begin{gathered}\text{更新 ph 场}\\ V^{\mathrm{new}}=V^H[\rho]+V^F[\rho]+V^R[\rho]\\\texttt{parallel\_functional.py}\\\texttt{functional.py}\end{gathered}$$"]
    J["$$\begin{gathered}\text{更新 pp 场}\\ \Delta^{\mathrm{new}}=s_t\mathcal{P}[\kappa^{pp}]\\ \text{中子、质子可分别缩放}\\\texttt{rhfb.py}\\\texttt{pairing.py}\\\texttt{separable\_pairing.py}\end{gathered}$$"]
    K["$$\begin{gathered}\text{本轮总能量}\\ E=E_{ph}+E_{\mathrm{pair},n}+E_{\mathrm{pair},p}\\ E_{\mathrm{pair}}=-\frac{1}{2}\sum_\kappa d_\kappa\mathrm{Tr}(\Delta\kappa^{pp})\\\texttt{rhfb.py}\\\texttt{pairing.py}\\\texttt{separable\_pairing.py}\end{gathered}$$"]
    L["$$\begin{gathered}\text{双场残差}\\ \mathcal{R}_{ph}=\max|V^{\mathrm{new}}-V|\\ \mathcal{R}_{pp}=\max|\Delta^{\mathrm{new}}-\Delta|\\\texttt{rhfb.py}\end{gathered}$$"]
    M{"$$\begin{gathered}\text{同时满足 ph / pp 收敛条件？}\\ \mathcal{R}_{ph}<\epsilon_{ph},\quad\mathcal{R}_{pp}<\epsilon_{pp}\\ \text{并满足已启用的能量差判据}\\\texttt{rhfb.py}\\\texttt{solver\_controls.py}\end{gathered}$$"}
    N["$$\begin{gathered}\text{联合混合 ph / pp 场}\\ \text{Anderson 或分别线性混合}\\ V\leftarrow V+\alpha_{ph}(V^{\mathrm{new}}-V)\\ \Delta\leftarrow\Delta+\alpha_{pp}(\Delta^{\mathrm{new}}-\Delta)\\\texttt{rhfb.py}\\\texttt{solver\_controls.py}\\\texttt{scf\_mixing.py}\end{gathered}$$"]
    O["$$\begin{gathered}\text{正规基与平均配对隙}\\ \text{同时对角化正规、异常密度}\\ \text{保留有符号配对振幅}\\\texttt{rhfb.py}\end{gathered}$$"]
    P["$$\begin{gathered}\text{半径与 HFB 质心修正}\\ E_{\mathrm{CM}}=-\frac{(\hbar c)^2\langle P^2\rangle}{2MA}\\ \text{后处理，不回馈自洽场}\\\texttt{rhfb.py}\\\texttt{hfb\_cm.py}\end{gathered}$$"]
    Q["$$\begin{gathered}\text{平稳与数值诊断}\\ \text{粒子数、幂等、交换子}\\ \text{海态耦合、正规基误差}\\\texttt{rhfb.py}\\\texttt{dirac\_bogoliubov.py}\\\texttt{bogoliubov.py}\end{gathered}$$"]
    R["$$\begin{gathered}\text{保存结果与状态}\\ \text{result / history / status / resolved\_config}\\ \text{按设置保存 profiles 与 state}\\\texttt{runtime.py}\\\texttt{solver\_controls.py}\\\texttt{rhfb.py}\end{gathered}$$"]

    A --> B
    A --> C
    A --> D
    B --> E
    C --> E
    D --> E
    B --> F
    E --> G
    F --> G
    G --> H
    H --> I
    H --> J
    I --> K
    I --> L
    J --> K
    J --> L
    K --> M
    L --> M
    M -->|否| N
    N -->|下一轮| G
    M -->|是| O
    O --> R
    M -->|是| P
    P --> R
    M -->|是| Q
    Q --> R
```

</details>

## 8. 节点与代码文件

图中每个节点的代码文件名与下表对应。路径从仓库根目录起算，可点击打开实现；分支文件表示配置选择后使用的实现，不表示同时运行两种算法。

| 节点 | 步骤与实现职责 | 代码文件 |
| --- | --- | --- |
| A | 解析 JSON、校验模式与参数，解析输出设置 | [`src/finite_nucleus/config/cli.py`](../src/finite_nucleus/config/cli.py)<br/>[`src/finite_nucleus/config/resolution.py`](../src/finite_nucleus/config/resolution.py) |
| B | 构造 Dirac HO 基、网格、权重及动能矩阵 | [`src/finite_nucleus/basis/spherical_basis.py`](../src/finite_nucleus/basis/spherical_basis.py)<br/>[`src/finite_nucleus/basis/radial.py`](../src/finite_nucleus/basis/radial.py) |
| C | 创建 ph 泛函并实现 Hartree、Fock、重排及能量收缩 | [`src/finite_nucleus/functionals/parallel_functional.py`](../src/finite_nucleus/functionals/parallel_functional.py)<br/>[`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py)<br/>[`src/finite_nucleus/numerics/radial.py`](../src/finite_nucleus/numerics/radial.py) |
| D | 构造 Gogny D1S 或 TMR 配对核 | [`src/finite_nucleus/pairing/pairing.py`](../src/finite_nucleus/pairing/pairing.py)<br/>[`src/finite_nucleus/pairing/separable_pairing.py`](../src/finite_nucleus/pairing/separable_pairing.py) |
| E | 初始化 Woods-Saxon 场、配对种子，或校验并加载检查点 | [`src/finite_nucleus/solvers/solver_controls.py`](../src/finite_nucleus/solvers/solver_controls.py)<br/>[`src/finite_nucleus/solvers/rhfb.py`](../src/finite_nucleus/solvers/rhfb.py) |
| F | 定义完整 Dirac 平稳分支或正能投影空间的求解约定 | [`src/finite_nucleus/pairing/dirac_bogoliubov.py`](../src/finite_nucleus/pairing/dirac_bogoliubov.py)<br/>[`src/finite_nucleus/pairing/bogoliubov.py`](../src/finite_nucleus/pairing/bogoliubov.py) |
| G | 对角化 Nambu 块，并在内层求化学势以满足粒子数约束 | [`src/finite_nucleus/pairing/dirac_bogoliubov.py`](../src/finite_nucleus/pairing/dirac_bogoliubov.py)<br/>[`src/finite_nucleus/pairing/bogoliubov.py`](../src/finite_nucleus/pairing/bogoliubov.py) |
| H | 生成正规与对称异常密度，投影分支另变换回原 Dirac 基 | [`src/finite_nucleus/pairing/bogoliubov.py`](../src/finite_nucleus/pairing/bogoliubov.py)<br/>[`src/finite_nucleus/solvers/rhfb.py`](../src/finite_nucleus/solvers/rhfb.py) |
| I | 由新正规密度计算 ph 势及其直接、交换、重排分量 | [`src/finite_nucleus/functionals/parallel_functional.py`](../src/finite_nucleus/functionals/parallel_functional.py)<br/>[`src/finite_nucleus/functionals/functional.py`](../src/finite_nucleus/functionals/functional.py) |
| J | 对异常密度作用所选配对核，并应用中子或质子最终强度 | [`src/finite_nucleus/solvers/rhfb.py`](../src/finite_nucleus/solvers/rhfb.py)<br/>[`src/finite_nucleus/pairing/pairing.py`](../src/finite_nucleus/pairing/pairing.py)<br/>[`src/finite_nucleus/pairing/separable_pairing.py`](../src/finite_nucleus/pairing/separable_pairing.py) |
| K | 汇总 ph 能量与两种物种的配对能，记录本轮总能量 | [`src/finite_nucleus/solvers/rhfb.py`](../src/finite_nucleus/solvers/rhfb.py)<br/>[`src/finite_nucleus/pairing/pairing.py`](../src/finite_nucleus/pairing/pairing.py)<br/>[`src/finite_nucleus/pairing/separable_pairing.py`](../src/finite_nucleus/pairing/separable_pairing.py) |
| L | 计算新旧 ph 与 pp 场的矩阵元最大差 | [`src/finite_nucleus/solvers/rhfb.py`](../src/finite_nucleus/solvers/rhfb.py) |
| M | 同时检查双残差与已启用的能量差条件 | [`src/finite_nucleus/solvers/rhfb.py`](../src/finite_nucleus/solvers/rhfb.py)<br/>[`src/finite_nucleus/solvers/solver_controls.py`](../src/finite_nucleus/solvers/solver_controls.py) |
| N | 配置双通道混合参数，执行带保护的 Anderson 或线性更新 | [`src/finite_nucleus/solvers/rhfb.py`](../src/finite_nucleus/solvers/rhfb.py)<br/>[`src/finite_nucleus/solvers/solver_controls.py`](../src/finite_nucleus/solvers/solver_controls.py)<br/>[`src/finite_nucleus/solvers/scf_mixing.py`](../src/finite_nucleus/solvers/scf_mixing.py) |
| O | 构造共同正规基，保留配对振幅符号并计算平均配对隙 | [`src/finite_nucleus/solvers/rhfb.py`](../src/finite_nucleus/solvers/rhfb.py) |
| P | 计算密度半径、HFB 正规与异常收缩的质心修正 | [`src/finite_nucleus/solvers/rhfb.py`](../src/finite_nucleus/solvers/rhfb.py)<br/>[`src/finite_nucleus/observables/hfb_cm.py`](../src/finite_nucleus/observables/hfb_cm.py) |
| Q | 汇总广义密度、粒子数、交换子、正规基及海态耦合诊断 | [`src/finite_nucleus/solvers/rhfb.py`](../src/finite_nucleus/solvers/rhfb.py)<br/>[`src/finite_nucleus/pairing/dirac_bogoliubov.py`](../src/finite_nucleus/pairing/dirac_bogoliubov.py)<br/>[`src/finite_nucleus/pairing/bogoliubov.py`](../src/finite_nucleus/pairing/bogoliubov.py) |
| R | 写结果、历史、剖面与成功或失败状态，保存重启检查点 | [`src/finite_nucleus/config/runtime.py`](../src/finite_nucleus/config/runtime.py)<br/>[`src/finite_nucleus/solvers/solver_controls.py`](../src/finite_nucleus/solvers/solver_controls.py)<br/>[`src/finite_nucleus/solvers/rhfb.py`](../src/finite_nucleus/solvers/rhfb.py) |

