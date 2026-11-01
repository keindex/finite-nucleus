# FSUGold、FSUGold2、NL3

这三组使用常数介子与核子之间的顶角，并显式求解非线性介子场；不是把非线性参数塞进密度依赖有理函数。参数采用 Chen & Piekarewicz, [PRC 90, 044305 (2014), Table I](https://doi.org/10.1103/PhysRevC.90.044305) 的同一约定。FSUGold 原始论文为 Todd-Rutel & Piekarewicz, [PRL 95, 122501 (2005)](https://arxiv.org/abs/nucl-th/0504034)。不使用 NL3* 或 FSU2R 代替这些名称。

定义 $\Phi=g_\sigma\sigma$、$W=g_\omega\omega_0$、$B=g_\rho^{\mathrm{lit}}b_0$，其中上标 $\mathrm{lit}$ 表示文献约定。非线性拉氏量为

$$
\mathcal{L}_{\mathrm{NL}} = -\frac{\kappa\Phi^3}{6} - \frac{\lambda\Phi^4}{24} + \frac{\zeta W^4}{24} + \Lambda_v W^2B^2
$$

本程序的 `g_rho` 是文献 $g_\rho^{\mathrm{lit}}/2$，即核子的实际顶角；不能直接将文献 $(g_\rho^{\mathrm{lit}})^2$ 开方后填入接口。中子与质子的 $\tau_3$ 符号可以整体反转，程序选 $B$ 对中子势贡献 $+B/2$，其来源为 $\rho_n-\rho_p$。

每次外层自洽迭代都重新求解 $\Phi$、$W$、$B$ 的耦合 Yukawa 方程，使用解析 Jacobian，要求内层积分方程最大残差 $\leq 2\times10^{-8}\ \mathrm{MeV}$；不收敛会终止并报告。$\omega$–$\rho$ 耦合同时进入两条场方程。

消去介子场后，在通常的半源场能量之外加入

$$
\Delta E = \frac{1}{(\hbar c)^3}\int d^3r\left[-\frac{\kappa\Phi^3}{12} - \frac{\lambda\Phi^4}{24} + \frac{\zeta W^4}{24} + \Lambda_v W^2B^2\right]
$$

其中场用 MeV、体积用 $\mathrm{fm}^3$。输出 `direct_energies` 分列 sigma_nonlinear、omega_nonlinear、omega_rho_mixed。常数顶角没有密度依赖重排项。

参数字段 kappa_sigma_mev、lambda_sigma、zeta_omega、lambda_omega_rho 对应 $\kappa$、$\lambda$、$\zeta$、$\Lambda_v$。接口中的 $\rho_0=0.148\ \mathrm{fm}^{-3}$ 是统一的参考刻度，在这些常数顶角模型中不影响场或能量，不是声明三组模型具有相同的计算饱和密度。所有形状系数固定为常数函数；改变它们来加入密度依赖会被拒绝。支持 `parameter_overrides` 修改常数顶角或四个非线性系数，但修改后的模型不再是原文献参数。

检查覆盖：关掉全部非线性项后恢复线性 Hartree 核；对标量源、重子源和同位旋源分别检查能量导数；实际 O16/Ca48 的轨道旋转变分检查；FSUGold/O18 的 Gogny D1S 配对求解。结果见 `validation/RH_PRESETS_REPORT.md`。没有借这些检查宣称全空间稳定或全局基态。
