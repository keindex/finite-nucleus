# RHFB 重排项的四核诊断

本项工作对 ¹⁶O、⁴⁸Ca、¹²⁰Sn、²⁰⁸Pb 计算重排场，并检查在 RHFB 正规场中省略重排项的自洽敏感性。完整数值、图和实验比较见 [定量报告](../validation/rhfb_rearrangement/README.md)。

## 方法

密度依赖相互作用的正规场是粒子空穴能量泛函对正规密度的导数。密度依赖顶角的链式法则产生局域重排场。Hartree、Fock、π、ρ 张量和混合顶角的密度导数必须保持一致。RHFB 的 Gogny D1S 配对场仍然自洽计算。

RHF-NK1-DELTA 和 RHF-NK2-DELTA 的 δ 耦合为常数，所以 δ 顶角自身的显式重排为零。其余密度依赖通道的总重排场仍然存在。平均重排场定义为 `∫ρB ΣR d³r/A`，不是一个额外的总结合能分项。

先从已验收的 32 个 RHFB 正规密度重构八套相互作用的总重排场，再对 RHF-NK1-DELTA 的四个核做自洽省略诊断。省略组在每次迭代中仅从正规场减去重排场的基空间投影，原能量泛函、配对力、基空间和粒子数约束保持相同。

删项组是非变分诊断，不是原泛函的新物理预测。正值总结合能仍采用 `B=-E_with_microscopic_cm`，差值一律为“省略组减完整组”。原生产数据和双核子分离能不变。

## 入口与复现

```powershell
python scripts/run_rearrangement_diagnostic.py --workers 4 --threads 2
python scripts/report_rearrangement_diagnostic.py
python scripts/verify_rearrangement_diagnostic.py
python scripts/extend_rhfb_rearrangement_presentation.py
python scripts/render_rhfb_presentation.py presentations/rhfb_rearrangement/RHFB_delta_with_rearrangement_20261102.pptx --output presentations/rhfb_rearrangement/rendered
```

第一步保留已完成的案例并核对源代码哈希。程序的生产求解器源码不需要修改；删项通过独立进程中的局域适配器完成。原始计算、诊断和日志位于 `output/rhfb_rearrangement_20261102`。

报告包含原始精度的 CSV/JSON、径向 CSV/NPZ、PNG/PDF/SVG 图、实验来源及校验哈希。补充 PPT 另存为新文件，并检查原有幻灯片文字、表格、图像和讲稿保持一致。图中的确定性理论值不附加没有建立模型的误差条。

## 数值检验

独立小基空间测试检查删项适配器只改变正规场，并通过中心差分检验能量泛函导数。四个主核还分别以两个步长检查实际生产密度上的方向导数。所有重构点核对原能量、径向粒子数及重排场矩阵迹。

自洽省略端点检查正规场和配对场残差、精确平均 N/Z、密度归一化、HFB 幂等性、原能量分解和质心能分解。删项方程的 HFB 对易子须足够小，同时报告原泛函在该密度上的非零对易子，防止把删项收敛误认为原泛函的变分一致性。

物理基线的引用为 Long et al., Phys. Rev. C 81, 024308 (2010), DOI: 10.1103/PhysRevC.81.024308，以及用户提供的 Li et al., arXiv:2608.13902v1。实验参考集沿用 AME2020 与 Angeli-Marinova 2013。绘图流程使用 Scientific Agent Skills，引用已写入数值报告，未将其作为核物理证据。
