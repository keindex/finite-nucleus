# A_PV 的实际计算流程

本页说明当前代码如何得到 Ca48 和 Pb208 的结果。使用已收敛的球形 RHFB 正常密度，
计算包含库仑畸变的弹性电子散射，再折叠实验角接受度。
下图实线表示正式结果路径，虚线表示独立的平面波诊断路径。

```mermaid
flowchart TB
    accTitle: RHFB to PV Asymmetry Workflow
    accDescr: 从已收敛 RHFB 正常密度重建核电流，构造电荷与弱密度，求解库仑畸变电子散射，最后使用实验接受度和截面进行角度加权。平面波结果仅为交叉检查。

    subgraph nuclear_input["核结构与单核子电流"]
        rhfb_state["1. 读取已收敛 RHFB 状态<br/>正常密度矩阵、HO 基参数、N 与 Z"]
        radial_currents["2. 重建径向核电流<br/>占据加权 G²+F² 与 2GF；检查粒子数"]
        nuclear_factors["3. 构造 F_ch(q) 与 F_W(q)<br/>核子形状因子、自旋轨道项、总弱电荷归一化"]
        rhfb_state --> radial_currents --> nuclear_factors
    end

    subgraph electron_scattering["电子散射与干涉"]
        scattering_potentials["4. 反变换并构造势场<br/>rho_ch、rho_W → 库仑势 V 与弱轴矢势 A"]
        distorted_waves["5. 求解分波 Dirac 方程<br/>库仑势全阶、弱势一阶；匹配解析库仑解"]
        angle_asymmetry["6. 计算逐角 A_PV 与截面<br/>由电磁振幅和弱振幅的干涉得到"]
        scattering_potentials --> distorted_waves --> angle_asymmetry
    end

    subgraph experimental_average["接受度平均与输出"]
        acceptance_average["7. 实验室系截面加权<br/>权重 = sin(theta) × epsilon(theta) × dσ/dΩ"]
        final_output["8. 输出平均 A_PV<br/>无量纲结果 × 10⁹，单位 ppb"]
        acceptance_average --> final_output
    end

    kinematic_input["运动学输入<br/>Ca48: 2180 MeV；Pb208: 953 MeV<br/>实验室系与质心系转换"]
    official_acceptance["官方 CREX / PREX-II 接受度<br/>100 个角度 bin，步长 0.05 degree"]
    plane_wave_check["PWBA 诊断支路<br/>Born 公式、参考 q 及接受度平均<br/>不进入正式 DWBA 结果"]

    nuclear_factors --> scattering_potentials
    kinematic_input --> distorted_waves
    angle_asymmetry --> acceptance_average
    official_acceptance --> acceptance_average
    nuclear_factors -.-> plane_wave_check
```

## 每一步实际做什么

1. 读取 `state.npz` 中的正常密度矩阵，配合 `resolved_config.json` 恢复原来的
   HO 振子长度、壳层及核子质量；确认 `result.json` 为已收敛 RHFB。
   本次散射后处理不重新做 RHFB 自洽迭代。
2. 用正常密度矩阵与 Dirac 上、下分量重建矢量和张量径向核电流。
   配对效应已包含在正常密度和分数占据中。检查中子和质子积分分别为 N、Z。
3. 对径向电流作球贝塞尔变换得到 `F_V`、`F_T`，与核子电磁、弱形状因子组合，
   得到归一化的 `F_ch`、`F_W`。保留张量电流所产生的相对论自旋轨道贡献。
4. 对未归一化的 `Z*F_ch` 和 `Q_W*F_W` 反傅里叶变换得到空间密度。
   再生成电子的吸引库仑势与弱轴矢势。
5. 给定电子能量，将实验角度转到质心系。在每个分波求解库仑场中的正规 Dirac 解，
   同时积分对弱势的线性响应，得到 `S_n` 和弱相移改变量。24 fm 处匹配
   Dirac-Coulomb Tricomi U 解；长程库仑振幅使用两次 Yennie 级数规约。
6. 分波求和得到库仑畸变下的电磁振幅 `f_0` 与一阶弱振幅 `f_W`，
   由干涉项得到逐角不对称度，同时计算对应弹性截面。
7. 将截面通过立体角 Jacobian 转回实验室系，与官方角接受度逐 bin 相乘。
   平均时使用 `sin(theta)*epsilon(theta)*(d sigma/d Omega)`，不是简单算术平均。
8. 保存平均不对称度、逐角截面与不对称度、参考形状因子和输入 SHA256。

## 计算关系式

以下势和波数采用自然单位 `hbar=c=1`，程序在边界显式换算为 fm 和 fm^-1。
用 `i=n,p` 表示核子种类，用 `a` 表示带占据数 `v_a²` 的轨道：

\[
F_V^i(q)=\sum_a(2j_a+1)v_a^2\int_0^\infty
\left[G_a^2(r)+F_a^2(r)\right]j_0(qr)\,dr,
\]

\[
F_T^i(q)=\sum_a2(2j_a+1)v_a^2\int_0^\infty
G_a(r)F_a(r)j_1(qr)\,dr.
\]

代码通过正常密度矩阵直接实现上式，不需要先对角化成逐轨道占据。

\[
ZF_{\rm ch}(q)=\sum_{i=n,p}\left[
G_E^i F_V^i+\frac{G_M^i-G_E^i}{1+\tau}
\left(\tau F_V^i+\frac{q}{2M}F_T^i\right)\right],
\qquad \tau=\frac{q^2}{4M^2}.
\]

弱形状因子采用相同表达式，将 `G_E,G_M` 换为核子的弱形状因子，
并将左侧改成 `Q_W*F_W`。核子的弱电磁组合为
`G_X^{W,p}=q_p*G_X^p+q_n*G_X^n` 和
`G_X^{W,n}=q_n*G_X^p+q_p*G_X^n`，其中 `X=E,M`。

\[
\rho_{\rm ch}(r)=\frac{1}{2\pi^2}\int_0^\infty q^2j_0(qr)ZF_{\rm ch}(q)\,dq,
\qquad
\rho_W(r)=\frac{1}{2\pi^2}\int_0^\infty q^2j_0(qr)Q_WF_W(q)\,dq.
\]

\[
V(r)=-4\pi\alpha\left[\frac1r\int_0^r r'^2\rho_{\rm ch}(r')\,dr'
+\int_r^\infty r'\rho_{\rm ch}(r')\,dr'\right],
\qquad A(r)=\frac{G_F}{2\sqrt2}\rho_W(r).
\]

正、负螺旋度电子分别感受到 `V+A` 与 `V-A`：

\[
\left[\boldsymbol\alpha\cdot\mathbf p+V(r)\pm A(r)\right]\psi_\pm
=E_{\rm cm}\psi_\pm.
\]

程序计算纯库仑解及其一阶弱响应，等价于在弱势一阶精度下得到上述两个通道。
对 `n=|kappa|` 的径向角变量 `phi_n`，以及弱响应 `chi_n`，实际积分的是

\[
\phi_n'=-\frac{n}{r}\sin(2\phi_n)-k+V(r),
\qquad
\chi_n'=-\frac{2n}{r}\cos(2\phi_n)\chi_n+A(r).
\]

这里 `chi_n` 是把势写成 `V+lambda*A` 后，对 `lambda` 在零点的导数。
由匹配得到 `delta_n^W`，分波求和后得到 `f_0`、`f_W`：

\[
A_{\rm PV}(\theta)=\frac{d\sigma_R-d\sigma_L}{d\sigma_R+d\sigma_L}
\simeq\frac{2\operatorname{Re}\!\left[f_0^*(\theta)f_W(\theta)\right]}
{|f_0(\theta)|^2}.
\]

其中 `f_0` 已含有限大小电荷分布的全阶库仑畸变，`f_W` 是该背景下的一阶弱振幅。
当前无质量电子实现的截面是 `|f_0|²/cos²(theta_cm/2)`。

\[
\boxed{\displaystyle
\langle A_{\rm PV}\rangle=
\frac{\sum_b\sin\theta_b\,\epsilon_b\,
\left(\frac{d\sigma}{d\Omega}\right)_{{\rm lab},b}A_{{\rm PV},b}}
{\sum_b\sin\theta_b\,\epsilon_b\,
\left(\frac{d\sigma}{d\Omega}\right)_{{\rm lab},b}}}
\]

官方表格使用等宽 bin，公共的角步长在分子、分母中抵消。

## 本次采用的参数和近似

- 核子电磁形状因子采用 dipole/Galster，奇异夸克形状因子取零。
- 基础核子弱电荷为 `q_n=-0.9890`、`q_p=0.0711`。
  弱密度再整体缩放为 `Q_W(Ca48)=-26.0`、`Q_W(Pb208)=-117.9`。
  gamma-Z 运动学修正由此近似为整体归一化；没有用测得的 A_PV 拟合密度或修正系数。
- 忽略电子质量；库仑势全阶、弱势一阶。
- 核密度尚未去除整体质心运动，没有核两体电弱电流或核激发色散修正。
  靶反冲的两体运动学转换与去除核密度质心运动是两个不同操作。
- 平面波公式只作校验；参考 `q=0.8733 fm^-1` 等数值不替代正式逐角计算。
- 既有 7 项独立测试和 PKO1 网格/分波复核检查散射后处理数值稳定性，
  不构成核结构模型误差或理论误差估计。

## 对应代码

| 步骤 | 实际实现 |
|---|---|
| 状态读取和径向核电流 | `scripts/calculate_apv.py:load_currents` |
| 核子及核形状因子 | `observables/parity_violating.py:nucleon_form_factors,current_transforms` |
| 空间密度和势场 | `inverse_transform,radial_potentials` |
| 电子分波及匹配 | `phase_response,coulomb_jost,match_coulomb` |
| 振幅和逐角观测量 | `coulomb_amplitude,scattering_observables` |
| 运动学与接受度平均 | `lab_to_cm,acceptance_average` |
| 单个算例的完整调度 | `scripts/calculate_apv.py:evaluate_case` |

更多出处、配置与限制见 [方法说明](PARITY_VIOLATING.md)。
