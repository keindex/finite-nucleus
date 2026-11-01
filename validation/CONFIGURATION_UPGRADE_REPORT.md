# RHFSJTUv0.1 配置增强验证（2026-09-28）

本次补充球形求解器的生产控制接口，没有增加形变、阻塞或集体稳定性判据。内置文献参数、物理默认值和 make / ./RHFSJTUv0.1 的运行方式保持不变。

## 实现内容

- Woods–Saxon 初始场的上下分量深度、半径和弥散度。
- 带物理参数及基空间身份校验的场重启；定期保存、迭代上限失败时保存、正常结束保存；原子文件替换。
- 中子/质子独立配对强度和初始幅度，Gogny 与 TMR 力参数。
- Anderson 高级选项、配对场单独阈值、粒子数阈值和可选能量变化阈值。
- 能量质心修正、电荷半径位置质心及有限尺寸折叠选择；新结果放入 selected_observables，兼容旧字段。

## 检查结果

本地 Python/NumPy/SciPy 和服务器 make test 均通过全部 **33 项测试**。新增测试使用实际 SCF 计算检验 RH/RHB 重启、中子或质子单独配对、Gogny/TMR 两条配对路径、自定义 TMR 参数、定期检查点，以及核素/相互作用/基空间不匹配和损坏文件的拒绝行为。日志保留在本地 configuration_make_test.log，不再纳入 Git。

服务器通过编译后的 ./RHFSJTUv0.1 运行三组已有生产输入，并与此前交付的数据比较：

| 算例 | 迭代次数 | 总能量差（无 CM），MeV | 微观 CM 后能量差，MeV | 电荷半径差，fm |
|---|---:|---:|---:|---:|
| FSUGold，16O，RH | 21 | 0 | 0 | 0 |
| PKO1，16O，RHF | 18 | 0 | 0 | 0 |
| PKO1，18O，RHFB | 24 | 0 | 0 | 0 |

三个已收敛态的重启均在 1 次重新求解后达到原有场阈值。PKO1 两例能量差为 0；FSUGold 差 -3.68e-9 MeV，来自非线性介子场内层求解器重建后的数值差异，远低于外层 1e-5 MeV 场阈值。

PKO1 / 18O / RHFB 强制在第 3 次迭代停止后，读取保存的场继续，23 次新迭代收敛。相对完整冷启动结果，总能量差 -6.00e-11 MeV，中子平均配对隙约 1.950012 MeV。检查点恢复物理场而不恢复 Anderson 历史，因此后续迭代次数和路径不要求逐位一致。

Git 保留 configuration_upgrade/checks.json 和 python_configuration_upgrade/checks.json 检查摘要，以及 results/ 中各算例的 result.json、resolved_config.json 和 profiles.csv。原始输入、逐步日志、检查点、状态及其他运行明细继续保存在本地，不再纳入 Git。复现实验使用 `python validation/check_configuration_upgrade.py --output .scratch/configuration-upgrade-rerun`，输出目录须为新的路径；`--resume` 仅用于复用本地已有且配置一致的运行明细。

## 使用边界

重启只接受相同核素、相同基空间及相同物理模型；可改变数值收敛和线程设置。旧版无身份元数据的后处理 NPZ 不作自动迁移。改变 seed 不会覆盖从文件恢复的场；要比较不同初态，应冷启动。

本次验证说明配置确实接入计算、默认值保持原结果以及重启可用，不等价于完整基空间外推、集体稳定性检验或全局基态认证。输出口径选择仅影响后处理。
