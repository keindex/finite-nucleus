#!/usr/bin/env python3
"""Generate comparisons without changing the reference or CM conventions."""
import argparse
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--results',type=Path,default=ROOT/'validation/results')
parser.add_argument('--destination',type=Path,default=ROOT/'validation')
args=parser.parse_args()
rows=[]
for ref in json.loads((ROOT/'validation/references.json').read_text()):
    d=json.loads((args.results/ref['case']/'result.json').read_text())
    energy=d[ref['energy_field']]
    radius=(math.sqrt(d['proton_rms_radius']**2+.64) if ref['radius_field']=='simple' else d['charge_rms_radius'])
    row=ref|dict(calculated_energy_mev=energy,calculated_radius_fm=radius,
        energy_difference_mev=energy-ref['energy_mev'],radius_difference_fm=radius-ref['radius_fm'],
        iterations=d['iterations'],converged=d['converged'])
    # Coarse agreement screen only, not a precision or universal qualification.
    row['coarse_agreement']=(abs(row['energy_difference_mev'])<.01*abs(ref['energy_mev']) and abs(row['radius_difference_fm'])<.03)
    rows.append(row)
args.destination.mkdir(parents=True,exist_ok=True)
(args.destination/'comparisons.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
lines=['# 本次文献验证','',
       '全部数值由 Python 入口和 NumPy/SciPy 核计算。场残差阈值 1e-5 MeV，最多同时运行两个单核进程；原始输出保存于所选结果目录。', '',
       '| 算例 | 本包 E / MeV | 文献 E / MeV | ΔE / MeV | 本包 rc / fm | 文献 rc / fm |',
       '|---|---:|---:|---:|---:|---:|']
for r in rows:
    lines.append(f"| {r['case']} | {r['calculated_energy_mev']:.4f} | {r['energy_mev']:.4f} | {r['energy_difference_mev']:+.4f} | {r['calculated_radius_fm']:.5f} | {r['radius_fm']:.5f} |")
lines += ['',
 'PKO1/2/3 的 O16、Ca48：Long et al. (2006), Tables IV–V，使用 energy_with_long2006_componentwise_cm 以及含位置质心修正的 charge_rms_radius。',
 'https://arxiv.org/abs/nucl-th/0608009v4', '',
 '其余行：Wei et al. (2020), Tables 3–5，使用 energy_with_microscopic_cm，电荷半径采用 sqrt(rp²+0.64)，不含位置质心修正。此约定提前固定，未逐核挑选更接近的结果。',
 'https://cpc.ihep.ac.cn/article/doi/10.1088/1674-1137/44/7/074107', '',
 '数值设置：O16/O18 为 shells=12、rmax=16 fm；Ca48 为 shells=14、rmax=18 fm；Sn120 为 shells=14、rmax=20 fm；步长均0.1 fm。κ 截断及其余设置见各算例 resolved_config.json。未进行完整基空间外推。', '',
 '这里的粗精度筛选是能量相对差<1%、半径差<0.03 fm；它只量化本次“差不多即可”的要求，不代表所有核素或通道已高精度验证。闭壳层 PKO 对照明显好于这一宽限；配对核仍有0.6–1.8 MeV偏差，PKA1/O16约1.07 MeV，原因尚未逐项分解，未归因于某一因素。', '',
 '收敛与稳定极小不同；本次没有做集体 Hessian 扫描或多初态基态搜索。']
extras={}
off=args.results/'PKO2_O16_rh/result.json'
zero=args.results/'PKO1_O16_zero_pairing/result.json'
hf=args.results/'PKO1_O16/result.json'
if off.is_file():
    d=json.loads(off.read_text()); extras['PKO2_fock_off_max_exchange_mev']=max(map(abs,d['exchange_energies'].values()))
    lines += ['',f"PKO2 同参数关闭 Fock：所有交换能为0；E(microscopic CM)={d['energy_with_microscopic_cm']:.4f} MeV。这仅验证开关，不是 Hartree 文献拟合。"]
if zero.is_file() and hf.is_file():
    a=json.loads(zero.read_text());b=json.loads(hf.read_text())
    extras['zero_pairing_vs_hf_energy_error_mev']=abs(a['energy_no_cm']-b['energy_no_cm'])
    lines += ['',f"PKO1/O16 零配对 RHFB 与 RHF 的无质心能量差：{extras['zero_pairing_vs_hf_energy_error_mev']:.3g} MeV。"]
lines+=['','## 配对算例','','| 算例 | 中子平均 gap / MeV | 中子配对能 / MeV | 最大粒子数误差 |','|---|---:|---:|---:|']
for case in ('PKO1_O18_rhfb','DD-ME2_O18_rhb','PKO1_Sn120_rhfb','DD-ME2_Sn120_rhb','DD-ME2_O18_tmr'):
    file=args.results/case/'result.json'
    if file.is_file():
        d=json.loads(file.read_text()); error=max(abs(d['particle_numbers']['n']-d['nucleus']['N']),abs(d['particle_numbers']['p']-d['nucleus']['Z']))
        lines.append(f"| {case} | {d['average_pairing_gaps_mev']['n']:.5f} | {d['pairing_energies']['n']:.5f} | {error:.3g} |")
lines+=['','TMR 行验证名称选择和自洽求解，不与完整 D1S 的文献数值做等同比较。单元测试覆盖配对角积分、变分导数、Bogoliubov 约束、径向核及配置检查。Python dense/lowrank/并行路径的一致性可用 python validation/check_python.py 单独重跑，结果见 validation/python_equivalence.json。']
(args.destination/'checks.json').write_text(json.dumps(extras,indent=2)+'\n')
(args.destination/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(f"Wrote {args.destination/'REPORT.md'}; {sum(r['coarse_agreement'] for r in rows)}/{len(rows)} coarse comparisons")
