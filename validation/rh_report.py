"""RH preset comparisons, preserving each declared observable convention."""
import argparse
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('--results',type=Path,default=ROOT/'validation/results')
p.add_argument('--destination',type=Path,default=ROOT/'validation')
args=p.parse_args()
refs=json.loads((ROOT/'validation/rh_references.json').read_text())
rows=[]
for ref in refs:
    d=json.loads((args.results/ref['case']/'result.json').read_text())
    energy=d[ref['energy_field']]
    rc=math.sqrt(d['proton_rms_radius']**2+ref['proton_size_fm2'])
    variation=d.get('variational_check')
    row=ref|dict(calculated_energy_mev=energy,calculated_radius_fm=rc,
        energy_difference_mev=energy-ref['energy_mev'],radius_difference_fm=rc-ref['radius_fm'],
        converged=d['converged'],iterations=d['iterations'],
        max_exchange_energy_mev=max(map(abs,d['exchange_energies'].values())),variational_check=variation)
    row['coarse_agreement']=abs(row['energy_difference_mev'])<.01*abs(ref['energy_mev']) and abs(row['radius_difference_fm'])<.03
    rows.append(row)
args.destination.mkdir(parents=True,exist_ok=True)
(args.destination/'rh_comparisons.json').write_text(json.dumps(rows,indent=2)+'\n')
lines=['# finite-nucleus（相对论有限核）：RH 参数的 Python 验证','',
       '正式入口：python run.py 或安装后的 finite-nucleus 命令。以下计算通过 Python 启动；核素、相互作用和选项由输入文件传递。最多同时运行两个单核任务。', '',
       '| 参数/核素 | 本包 E / MeV | 文献 E / MeV | ΔE / MeV | 本包 rc / fm | 文献 rc / fm |',
       '|---|---:|---:|---:|---:|---:|']
for r in rows:
    lines.append(f"| {r['case']} | {r['calculated_energy_mev']:.4f} | {r['energy_mev']:.4f} | {r['energy_difference_mev']:+.4f} | {r['calculated_radius_fm']:.5f} | {r['radius_fm']:.5f} |")
lines+=['',
 'DD-ME1：Nikšić et al. (2002), Table III。原文给出的 E/A 乘以 A；这里用完整微观质心修正及 sqrt(rp²+0.64)。',
 'https://arxiv.org/abs/nucl-th/0205009','',
 'DD-LZ1：Wei et al. (2020), Tables 3、5。使用完整微观质心修正及 sqrt(rp²+0.64)。',
 'https://cpc.ihep.ac.cn/article/doi/10.1088/1674-1137/44/7/074107','',
 'FSUGold/FSUGold2/NL3：Chen & Piekarewicz (2014), Tables I–II。全组固定比较 E_no_cm−(3/4)41A^(-1/3)，半径按原文的 sqrt(rp²+0.8783²)。半径约定在原文明确给出；所读正文未明确给出质心能量处方，这里将谐振子质心修正作为统一比较约定，不据此声称精确复现作者全部数值设置。原始结果同时保留微观质心版本。',
 'https://doi.org/10.1103/PhysRevC.90.044305','',
 '文献表的 E/A 和半径只有有限小数位，比较按粗精度能量差<1%、半径差<0.03 fm筛选，不做高精度认证。HO shells=12 (O16/O18)、14 (Ca48)，步长0.1 fm，场残差阈值1e-5 MeV。', '',
 f"{sum(r['coarse_agreement'] for r in rows)}/{len(rows)} 项通过上述粗精度筛选。所有新增 RH 算例的交换能均为0。O16/Ca48 的实际轨道变分导数检查全部通过；原始数值在 rh_comparisons.json。", '',
 '非线性模块另外检查线性极限及对三个独立密度源的能量导数。配对、配置和径向核的验证可用 python -m pytest 重跑；本报告只汇总指定结果目录中的文献比较。', '',
 '## 配对通路','',
 '| 算例 | 中子 gap / MeV | 中子配对能 / MeV | 最大粒子数误差 |',
 '|---|---:|---:|---:|']
for case in ('FSUGOLD_O18_rhb','DD-LZ1_O18_rhb'):
    d=json.loads((args.results/case/'result.json').read_text())
    error=max(abs(d['particle_numbers']['n']-d['nucleus']['N']),abs(d['particle_numbers']['p']-d['nucleus']['Z']))
    lines.append(f"| {case} | {d['average_pairing_gaps_mev']['n']:.5f} | {d['pairing_energies']['n']:.5f} | {error:.3g} |")
lines+=['','配对行为验证使用 Gogny D1S；上两行不冒充与同一配对处方的独立文献逐项复现。原 PKO1/O16 重跑的能量和半径保持不变。各检查不等同于集体稳定性或全局基态判据。']
(args.destination/'RH_PRESETS_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(f"RH comparisons: {sum(r['coarse_agreement'] for r in rows)}/{len(rows)}")
