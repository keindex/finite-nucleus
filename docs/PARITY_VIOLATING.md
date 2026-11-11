# Ca48 与 Pb208 的宇称破坏电子散射

该后处理使用已有完整球形 RHFB 正常密度矩阵，计算 CREX 与 PREX-II 运动学条件下的
`A_PV = (sigma_R - sigma_L)/(sigma_R + sigma_L)`。输出单位为 ppb，即 `1e-9`。
不重新运行核结构自洽迭代，也不从中子皮半径拟合或反推散射不对称度。

从已收敛状态到最终不对称度的流程图和逐步公式见 [A_PV 计算流程](APV_WORKFLOW.md)。

## 运行

```powershell
python -m pip install -e ".[pv,plot]"
python scripts/calculate_apv.py --output validation/apv_new
python scripts/report_apv.py --source validation/apv_new
python -m pytest -q tests/test_parity_violating.py
```

默认读取 `output/li2026_delta_comparison_20261101/runs/`，支持 `--source` 指定其他目录。
目录中每例须有 `result.json`、`resolved_config.json`、`state.npz` 和 `profiles.npz`，
且结果为已收敛 RHFB。`--models PKO1 PKA1`、`--nuclei Ca48` 可缩小范围。
每次计算要求新的输出目录。`--fine` 加密核电流径向网格、傅里叶网格与电子径向积分。

官方接受度表已保存于 `examples/parity_violation/`，无需运行时联网。
`sources.json` 记录 arXiv 源码包 URL、附件路径、角度单位、步长和 SHA256。
原表均为 100 个等宽 `0.05 degree` bin，中心从 `3.025` 到 `7.975 degree`。
CREX 表有一行表头，PREX-II 表没有。数值是接受度，不是已经乘过截面的事件数。

## 核电流与弱电荷

由保存的正常密度矩阵和相同 HO 基重建占据加权的 `G^2+F^2` 及 `2GF` 径向电流，
适用于含分数占据的 RHFB。输入为同一个已收敛正常密度，不额外加入异常密度电流。
积分检查要求中、质子数分别等于 N、Z。

采用 Horowitz 与 Piekarewicz, PRC 86, 045503 (2012), Eqs. (14)-(15)：

```text
F_V^i(q) = sum_a (2j_a+1) integral (G_a^2+F_a^2) j0(qr) dr
F_T^i(q) = sum_a 2(2j_a+1) integral G_a F_a j1(qr) dr
Z F_ch(q) = sum_i [G_E^i F_V^i + (G_M^i-G_E^i)/(1+tau)
                  * (tau F_V^i + q/(2M) F_T^i)]
```

弱电流采用相同表达式，核子电磁形状因子换为弱形状因子。保留相对论张量项及其
自旋轨道贡献。核子形状因子使用该文 Eqs. (30)-(32) 的 dipole/Galster 参数化：
质子均方电荷半径 `0.769 fm^2`，中子 `-0.116 fm^2`，磁矩 `2.793` 和 `-1.913`。
核子质量沿用所选自洽解的参数。奇异夸克形状因子取零。

基础核子弱电荷取 CREX 补充材料的 `q_n=-0.9890`、`q_p=0.0711`。
完整弱密度统一乘以 `Q_W/(N*q_n+Z*q_p)`，使总弱电荷等于各实验采用的
`Q_W(Ca48)=-26.0` 与 `Q_W(Pb208)=-117.9`。这是把运动学相关 gamma-Z 修正
近似为整体归一化因子，未声称完整实现其空间依赖；缩放系数逐例写入输出。

## 库仑畸变与接受度

对无质量电子求解 `H = alpha.p + V(r) + gamma5*A(r)`，其中 `V` 是电荷密度生成的
吸引库仑势，`A = G_F*rho_W/(2*sqrt(2))`。
库仑势保留所有阶，弱势保留一阶。采用正规径向解角变量的微分方程及其对弱势的
线性响应，避免两个几乎相等截面直接相减造成精度损失。

在有限半径匹配解析 Dirac-Coulomb Tricomi U 解，减去点库仑分波后对短程差值求和。
长程库仑振幅用两次 Yennie 级数规约计算。保留质量为零时的自旋结构，截面为
`|f|^2/cos(theta/2)^2`，而不直接使用标量散射截面。

实验室系能量为 Ca48 的 `2180 MeV` 与 Pb208 的 `953 MeV`。
计算采用质量为零电子的两体弹性散射运动学转换到质心系，返回实验室系时带上立体角
Jacobian。靶质量近似为 `A*M - B`，其中 B 为已有的含微观质心修正总结合能。

```text
<A_PV> = sum_bins sin(theta_lab) epsilon(theta_lab)
         * (d sigma/d Omega)_lab * A_PV(theta_lab)
         / sum_bins sin(theta_lab) epsilon(theta_lab) * (d sigma/d Omega)_lab
```

同时输出 PWBA 交叉检查：

```text
A_PV^PWBA = -G_F Q^2/(4*pi*alpha*sqrt(2)) * Q_W/Z * F_W/F_ch
```

PWBA 的参考 q 分别为 `0.8733 fm^-1` 与 `sqrt(0.00616 GeV^2)/(hbar*c)`。
另输出在相同官方接受度下、使用 PWBA 截面权重的平均值。
两种平均值不能套用同一个普适库仑修正百分比。

## 输出、验证及解释范围

`summary.csv/json` 为各模型平均不对称度、参考形状因子、实验偏差、数目积分和运动学。
逐例 `*_angular.npz` 保存各 bin 的接受度、截面及 DWBA/PWBA 不对称度。
`provenance.json` 记录输入与代码 SHA256、物理近似和软件信息。
报告脚本生成结果表及 PNG/PDF/SVG 对比图。

独立测试覆盖解析正规库仑解、低电荷 Mott 极限、弱高斯势的 Born 截面与干涉项、
独立两势有限差分、解析高斯傅里叶变换、两体运动学及接受度截面权重。
生产数值检查还要加密网格、增加分波、改变匹配半径，记录差值。
这只检验电子散射后处理的数值稳定性，不代替核结构基空间外推。

实验对照使用直接测量的 `2668 +/-106(stat) +/-40(syst) ppb` 与
`550 +/-16(stat) +/-8(syst) ppb`。后者为 PREX-II，不使用 PREX-I+II 联合中子皮
作为散射不对称度。图中统计与系统误差分开显示，不估造其分布和协方差。

尚未从核电流密度中去除整体质心运动。这里的形状因子、电荷半径修正口径与旧版
`result.json` 中加 `0.64 fm^2` 和微观位置质心修正的电荷半径不同，不能混用。
未加入核两体电弱电流、核激发色散修正、非零电子质量和独立的逐事件辐射输运。
官方接受度已包含实验模拟的辐射与多次散射效应，不再次人为修正接受度。
未估计理论、核子形状因子、离散或模型外推误差，因此不据表中偏差做统计排除。
含 delta 与无 delta 组之间的差异仍然是整套参数重拟合效应。

## 文献

- D. Adhikari et al., PRL 129, 042501 (2022), https://doi.org/10.1103/PhysRevLett.129.042501,
  https://arxiv.org/abs/2205.11593，含官方接受度附件。
- D. Adhikari et al., PRL 126, 172502 (2021), https://doi.org/10.1103/PhysRevLett.126.172502,
  https://arxiv.org/abs/2102.10767，含官方接受度附件。
- C. J. Horowitz, PRC 57, 3430 (1998), https://doi.org/10.1103/PhysRevC.57.3430,
  https://arxiv.org/abs/nucl-th/9801011。
- C. J. Horowitz and J. Piekarewicz, PRC 86, 045503 (2012),
  https://doi.org/10.1103/PhysRevC.86.045503, https://arxiv.org/abs/1208.2249。
