# 内置文献参数与约定

PKO1/2/3：Long, Van Giai, Meng, *Relativistic Hartree-Fock theory. Part I: density-dependent effective Lagrangians*, [nucl-th/0608009v4](https://arxiv.org/abs/nucl-th/0608009v4)，Table I；保留发表的小数位。有限核基准取 Tables IV、V。

PKA1：Long et al., *Shell Structure and ρ-Tensor Correlations in Density-Dependent Relativistic Hartree-Fock theory*, [PRC 76, 034314 (2007)](https://doi.org/10.1103/PhysRevC.76.034314)，[arXiv:0706.3497](https://arxiv.org/abs/0706.3497v1)，Table I。$\rho$ 张量零密度耦合由 $\kappa_\rho\times g_\rho$ 得到，其密度指数独立于 $g_\rho$。

DD-ME2：Lalazissis et al., [PRC 71, 024312 (2005)](https://doi.org/10.1103/PhysRevC.71.024312)。按照独立输入 $b_\sigma$、$c_\sigma$、$c_\omega$ 以及 $f(1)=1$、$f''(0)=0$、$f_\sigma''(1)=f_\omega''(1)$ 重建从属系数，避免把分别四舍五入的从属数值当作额外独立参数。$g_\rho(\rho_0)=3.6836$ 转成接口中的 $g_\rho(0)=3.6836\exp(0.5647)$，这不是改拟合。输入参数和重建结果完整写入参数快照。

$\sigma$、$\omega$ 使用

$$
g_i(\rho)=g_i(\rho_0)a_i\frac{1+b_i(x+d_i)^2}{1+c_i(x+d_i)^2},\qquad x=\frac{\rho}{\rho_0}.
$$

$\rho$、$\pi$ 使用零密度耦合乘 $\exp(-a_i x)$。$\rho$ 为总重子密度；场中包含对应密度导数的重排项。

Gogny D1S：两高斯有限程 pp 相互作用；$\mu=(0.7,1.2)\ \mathrm{fm}$，$W=(-1720.30,103.639)$、$B=(1300.00,-163.483)$、$H=(-1813.53,162.812)$、$M=(1397.60,-223.934)\ \mathrm{MeV}$。完整常数在 pairing.py。相对论配对方法参见 [Long et al., arXiv:0812.1103](https://arxiv.org/abs/0812.1103)。这里使用 D1S 的有限程配对部分，不把 Gogny 的粒子与空穴的密度项加入 RHF。

TMR：Tian, Ma, Ring 的有限程可分离力，[PLB 676, 44 (2009)](https://arxiv.org/abs/0908.1844)。

$$
V=-G\,\delta(R-R')P(r)P(r')\frac{1-P_\sigma}{2},
$$

只作用于大分量。采用 DIRHBS 数值约定 $G=728\ \mathrm{MeV}\,\mathrm{fm}^3$、$a^2=0.415\ \mathrm{fm}^2$；常见文献将 $a$ 写为约 $0.644\ \mathrm{fm}$。TMR 不是完整 D1S，不把两者的输出视作精确相同。

较新的配对及 Hartree 对照采用 Wei et al., [CPC 44, 074107 (2020)](https://cpc.ihep.ac.cn/article/doi/10.1088/1674-1137/44/7/074107) 的 Tables 3–5。该文的径向坐标空间与本包 HO 基不同，本文献对照仅作此次要求的常规粗精度检验。


## 新增 RH 默认参数

DD-ME1：Nikšić et al., [PRC 66, 024306 (2002)](https://arxiv.org/abs/nucl-th/0205009)，Tables I–II。保持发表的有理函数系数及其舍入，$g_\rho(\rho_0)$ 转为 $g_\rho(0)$。

DD-LZ1：Wei et al., [CPC 44, 074107 (2020)](https://cpc.ihep.ac.cn/article/doi/10.1088/1674-1137/44/7/074107)，Table 1。原文 $\sigma/\omega$ 归一化在零密度。接口转换为 $g(\rho_0)=g(0)f(1)$、$a_{\mathrm{interface}}=a_{\mathrm{lit}}/f(1)$，整个密度函数及导数严格保持不变，没有重新拟合。$\rho$ 顶角保持原表7.575467，不额外除以2。

FSUGold、FSUGold2、NL3：采用 [Chen & Piekarewicz, PRC 90, 044305 (2014)](https://doi.org/10.1103/PhysRevC.90.044305) 的 Table I。输入是文献平方耦合的平方根，其中本程序 `g_rho` $=g_\rho^{\mathrm{lit}}/2$。对应非线性场方程与能量修正已实现，详见 NONLINEAR_HARTREE.md。
