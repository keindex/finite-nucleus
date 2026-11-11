#!/usr/bin/env python3
"""Compare delta-DDRHF spectra with numerical records from the RBHF project."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calculate_matter_self_energies import MODELS, registered, write_csv
from calculate_saturation_spectrum import find_saturation, spectrum_rows
from finite_nucleus.constants import HBARC
from finite_nucleus.interactions.li2026_delta import build_model
from finite_nucleus.solvers.matter import solve_matter, solve_matter_spectrum

RBHF = "RBHF Bonn A (project)"
PAPER = "Wang 2021 (PDF path)"
COMPONENTS = ("S", "0", "V")
FIELDS = ("Sigma_S_mev", "Sigma_0_mev", "Sigma_V_mev", "E_minus_M_mev")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def density(kf):
    return float(2 * kf**3 / (3 * np.pi**2))


def fermi_momentum(rho):
    return float(np.cbrt(1.5 * np.pi**2 * rho))


def validate_record(record):
    """Reject a modified interaction or a failed fixed point before plotting."""
    config = record["config"]
    if (config.get("potential") != "A" or config.get("density_model", "bonn") != "bonn"
            or config.get("bonn_g2_over_4pi") or not config.get("include_eta", True)
            or not config.get("ladders", True)):
        raise ValueError("Expected the original six-meson Bonn A ladder calculation")
    if not record["numerically_converged"]:
        raise ValueError("Unconverged RBHF record")
    if record["history"][-1]["field_residual_mev"] >= config["tolerance_mev"]:
        raise ValueError("Saved fixed-point residual exceeds its tolerance")
    if record.get("finite_grid_result_usable") is False:
        raise ValueError("RBHF finite-grid record was rejected by its project")


def comparison_row(scenario, model, rho, kf, p, mass, fields, energy,
                   tensor=None, rearrangement=0., sampling="direct", source=""):
    return {"scenario": scenario, "model": model, "density_fm3": rho,
            "kF_fm_inv": kf, "p_fm_inv": float(p), "p_over_kF": float(p / kf),
            "mass_mev": mass, **{f"Sigma_{c}_mev": float(fields[c]) for c in COMPONENTS},
            "E_minus_M_mev": float(energy), "Sigma_T_independent_mev": 0.,
            "rho_tensor_energy_mev": None if tensor is None else tensor[0],
            "rho_vt_energy_mev": None if tensor is None else tensor[1],
            "tensor_sum_energy_mev": None if tensor is None else sum(tensor),
            "Sigma_R_mev": rearrangement, "sampling": sampling, "source": source}


def plot_results(rows, density_rows, bulk, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D

    colors = {RBHF: "#CC3311", MODELS[0]: "#0072B2", MODELS[1]: "#009E73", PAPER: "#777777"}
    labels = (r"$\Sigma_S$ [MeV]", r"$\Sigma_0$ [MeV]", r"$\Sigma_V$ [MeV]", r"$E(p)-M$ [MeV]")
    figs = []
    with plt.rc_context({"font.size": 10.5, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none", "pdf.fonttype": 42}):
        def finish(fig, stem):
            for ext in ("png", "pdf", "svg"):
                fig.savefig(output / f"{stem}.{ext}", dpi=220, facecolor="white")
            figs.append(fig)

        for scenario, title in (
                ("figure2", r"Matched density: $k_F=1.35$ fm$^{-1}$, $\rho=0.166192$ fm$^{-3}$"),
                ("paper_saturation", r"Matched Bonn-A paper saturation density: $\rho=0.188$ fm$^{-3}$"),
                ("project_saturation", "Matched RBHF-project EOS minimum density"),
                ("own_saturation", "Each model at its own saturation density")):
            fig, axes = plt.subplots(2, 2, figsize=(11.4, 7), layout="constrained")
            selected = [r for r in rows if r["scenario"] == scenario and r["p_over_kF"] <= 1 + 1e-12]
            for ax, field, label in zip(axes.flat, FIELDS, labels):
                for model, color in colors.items():
                    data = [r for r in selected if r["model"] == model]
                    if not data:
                        continue
                    xx, yy = [r["p_over_kF"] for r in data], [r[field] for r in data]
                    ax.plot(xx, yy, color=color, lw=1.6 if model == PAPER else 2,
                            ls="--" if model == PAPER else "-", label=model)
                    if model == RBHF:
                        ax.scatter(xx, yy, color=color, s=12, zorder=3)
                ax.set(xlabel=r"$p/k_F$", ylabel=label)
                ax.grid(alpha=.18)
            handles, names = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, names, loc="outside upper center", ncol=2, frameon=False,
                       title=title, title_fontsize=11)
            finish(fig, f"momentum_{scenario}")

        fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.3), layout="constrained")
        selected = [r for r in rows if r["scenario"] == "paper_saturation"]
        keys = ("E_minus_M_mev", "Sigma_S_mev", "Sigma_0_mev", "Sigma_V_mev",
                "tensor_sum_energy_mev", "Sigma_T_independent_mev")
        labs = (r"$E(p)-M$ [MeV]", *labels[:3], r"$e_{\rho T+\rho VT}$ [MeV]",
                r"Independent $\Sigma_T$ [MeV]")
        kf = selected[0]["kF_fm_inv"]
        for ax, key, lab in zip(axes.flat, keys, labs):
            for model, color in list(colors.items())[:3]:
                data = [r for r in selected if r["model"] == model and r[key] is not None]
                ax.plot([r["p_fm_inv"] for r in data], [r[key] for r in data], color=color,
                        lw=2, label=model)
            ax.axvspan(kf, 4, color="0.5", alpha=.06)
            ax.axvline(kf, color="0.5", ls=":", lw=1)
            ax.set(xlabel=r"$p$ [fm$^{-1}$]", ylabel=lab, xlim=(0, 4))
            ax.grid(alpha=.18)
        high_handles = [Line2D([], [], color=colors[model], lw=2, label=model)
                        for model in (RBHF, *MODELS)]
        fig.legend(handles=high_handles, loc="outside upper center", ncol=3, frameon=False,
                   title=r"$\rho=0.188$ fm$^{-3}$; RBHF fields frozen above $k_F$ (Eq. 23)")
        fig.supxlabel("Tensor-channel expectations: DDRHF only; RBHF channel decomposition is unavailable.", fontsize=9)
        finish(fig, "spectrum_high_momentum")

        fig, axes = plt.subplots(2, 2, figsize=(11.4, 7), layout="constrained")
        for ax, field, label in zip(axes.flat, FIELDS, labels):
            for model, color in colors.items():
                data = [r for r in density_rows if r["model"] == model]
                ax.plot([r["density_fm3"] for r in data], [r[field] for r in data],
                        color=color, lw=2, ls="--" if model == PAPER else "-", label=model)
            ax.set(xlabel=r"$\rho$ [fm$^{-3}$]", ylabel=label)
            ax.grid(alpha=.18)
        handles, names = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="outside upper center", ncol=2, frameon=False,
                   title="Fermi-surface fields at matched densities")
        finish(fig, "fermi_surface_density")

        fig, ax = plt.subplots(figsize=(8.1, 5.5), layout="constrained")
        for model, color in colors.items():
            data = [r for r in density_rows if r["model"] == model]
            ax.plot([r["density_fm3"] for r in data], [r["energy_per_particle_mev"] for r in data],
                    color=color, lw=2, ls="--" if model == PAPER else "-", label=model)
            if model != PAPER:
                sat = next(r for r in bulk if r["model"] == model)
                ax.scatter(sat["density_fm3"], sat["energy_per_particle_mev"], color=color, marker="*", s=100)
        ax.set(xlabel=r"$\rho$ [fm$^{-3}$]", ylabel=r"$E/A-M$ [MeV]", ylim=(-17, -8))
        ax.grid(alpha=.18)
        ax.legend(frameon=False, fontsize=9)
        finish(fig, "equation_of_state")
        with PdfPages(output / "all_comparisons.pdf") as pdf:
            for fig in figs:
                pdf.savefig(fig)
        plt.close("all")


def write_report(payload, endpoints, output):
    scenarios = {"figure2": "论文图 2 密度", "paper_saturation": "论文 Bonn A 饱和密度",
                 "project_saturation": "RBHF 项目 EOS 内插饱和密度", "own_saturation": "各自饱和点"}
    lines = ["# RBHF 项目数值与含 δ DDRHF 的比较", "",
             f"RBHF 项目：`{payload['rbhf_project']}`。", "",
             "主曲线直接读取 RBHF 自洽输出的动量、自能数组，不再使用前一轮 JPG 红线读数。",
             "论文 PDF 矢量路径仅作为单独标出的图形参考，不是作者原始数表。", "",
             "## 各自饱和性质", "",
             "| 模型 | ρ_sat (fm^-3) | E/A-M (MeV) | K (MeV) | M_D*/M |",
             "|---|---:|---:|---:|---:|"]
    for row in payload["saturation"]:
        lines.append(f"| {row['model']} | {row['density_fm3']:.6f} | {row['energy_per_particle_mev']:.4f} | "
                     f"{row['incompressibility_mev']:.2f} | {row['dirac_mass_ratio']:.4f} |")
    minimum = payload["rbhf_scan_minimum"]
    lines += ["", f"RBHF 项目饱和密度与 K 由 {payload['rbhf_scan_points']} 点 EOS 在密度坐标上的三次样条求得。",
              f"样条极小能量为 {minimum['binding_mev']:.6f} MeV；表内项目 E/A、质量比来自在该密度重新求解的自洽场。",
              "该 K 为有限密度网格的二阶导数估计。RHF 饱和点通过压强零点求解。", "",
              "## 相同密度的费米面比较", ""]
    for scenario, title in scenarios.items():
        lines += [f"### {title}", "", "| 模型 | ρ (fm^-3) | Σ_S | Σ_0 | Σ_V | E(k_F)-M |",
                  "|---|---:|---:|---:|---:|---:|"]
        for row in endpoints:
            if row["scenario"] == scenario and abs(row["p_over_kF"] - 1) < 1e-10:
                lines.append(f"| {row['model']} | {row['density_fm3']:.6f} | {row['Sigma_S_mev']:.4f} | "
                             f"{row['Sigma_0_mev']:.4f} | {row['Sigma_V_mev']:.4f} | {row['E_minus_M_mev']:.4f} |")
        lines.append("")
    lines += ["所有自能与能量单位为 MeV。四位小数用于追溯文件，不能解释为积分、截断已达到此精度。", "",
              "## 计算与比较约定", "",
              "- 对称、零温、无限核物质。三个自能的定义、符号均与论文一致。",
              "- RBHF 原始 Bonn A 包含 σ、ω、ρ、π、η、δ，保留梯形图 G 矩阵；未使用调整常数耦合、移除 η 或密度依赖混合模型的结果。",
              "- 新补算 ρ=0.188 fm^-3 和项目 EOS 极小密度，使用最近密度场暖启动后重新自洽求解，未对自能作密度插值。",
              "- RBHF 使用项目本征质量 M=938.926 MeV；DDRHF 使用 M=938.9 MeV。能谱均显示各自 E(p)-M，不人为平移能量。",
              "- RBHF 占据区圆点对应实际求解的外动量节点。节点间连线为视觉引导；CSV 另存原始节点。",
              "- p>k_F 时 RBHF 按原文 Eq. (23) 固定三个自能为费米面值，E(p) 继续随动量变化。DDRHF 对每个外动量直接积分；该区间表示两种处方的结果。",
              "- DDRHF 的 Σ_0 包含显式密度顶角重排；原始 Bonn A 的该项为零。当前 Brueckner 单粒子谱不包含完整的占据数、Pauli 算符与谱导数重排，因此不强制其 E(k_F)-M=E/A-M。", "",
              "## 张量", "",
              "均匀、无极化且保持宇称和时间反演的物质中，独立洛伦兹张量系数为零。",
              "DDRHF 的 ρ-T、ρ-VT 通道仍贡献于 Σ_S、Σ_0、Σ_V，及完整自洽旋量上的能量期望值。",
              "这些数值包含通道自身的密度重排，保存于 tensor_and_meson_channels.csv；",
              "能谱 CSV 另含两个张量通道的能量期望值。RBHF 输出只提供总自能，未提供按张量顶角的分解；对应数据留空，不能当作零。", "",
              "## 数值检查与实际精度", "",
              f"本次 {len(payload['checks'])} 项检查全部通过：复算原始 G 矩阵自能对应的两种总能量公式、核对保存值、",
              "验证高动量冻结处方、DDRHF 48/64 点求积及通道能量加和。新补算 RBHF 的最大未混合场残差阈值为 0.005 MeV。",
              "新点另进行了 p=k_F、J≤1 的有限采样极点检查，未检出极点；这不是全域无极点证明。",
              "原 RBHF 项目尚未完成积分与高动量截断收敛，保持 integration_converged=false、paper_reproduction_validated=false。",
              "项目已有 48 径向点检查显示，截断从 4000 增至 5000 MeV 时，k_F=1.35 处 E/A 变化约 0.526 MeV。",
              "当前原始数值消除了 JPG 读图误差，但不会消除这一计算误差。", "",
              "## 文件", "",
              "- all_comparisons.pdf：全部对比图。",
              "- momentum_paper_saturation.pdf：同一 ρ=0.188 的占据区自能和能谱。",
              "- spectrum_high_momentum.pdf：ρ=0.188、0≤p≤4 fm^-1，含张量贡献。",
              "- momentum_own_saturation.pdf：各自饱和密度下的比较。",
              "- momentum_comparison.csv、endpoint_values.csv：逐动量与端点数值。",
              "- rbhf_momentum_nodes.csv：RBHF 原始节点与实际数值来源。",
              "- tensor_and_meson_channels.csv：DDRHF 全介子、直接、交换、重排分解。",
              "- rbhf_runs/：两个新密度的自洽场、迭代历史、能量、有限极点筛查及代码 SHA256。",
              "- results.json：来源 SHA256、参数、质量、数值检查与比较边界。", "",
              "```powershell",
              f'python scripts/compare_rbhf_project.py --rbhf-project "{payload["rbhf_project"]}" --output output/rbhf_comparison_new --plot',
              "```", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def write_html(rows, density_rows, bulk, output):
    # Only columns used in the browser are embedded; raw provenance stays in CSV/JSON.
    keys = ("scenario", "model", "density_fm3", "p_fm_inv", "p_over_kF", *FIELDS,
            "rho_tensor_energy_mev", "rho_vt_energy_mev", "tensor_sum_energy_mev", "Sigma_T_independent_mev")
    density_keys = ("model", "density_fm3", *FIELDS, "energy_per_particle_mev")
    compact = lambda value: round(value, 6) if isinstance(value, (float, np.floating)) else value
    data = {"keys": keys, "density_keys": density_keys,
            "rows": [[compact(r[k]) for k in keys] for r in rows],
            "density": [[compact(r[k]) for k in density_keys] for r in density_rows], "bulk": bulk}
    html = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground);font:13px var(--font-sans,system-ui)}
.controls{display:flex;gap:9px;flex-wrap:wrap;align-items:center;margin-bottom:8px}select{font:inherit;color:var(--foreground);background:var(--secondary);border:1px solid var(--border);border-radius:var(--radius,6px);padding:7px;max-width:100%}
.note{font-size:12px;line-height:1.7;color:var(--muted-foreground);margin:7px 0}.legend{display:flex;gap:8px 16px;flex-wrap:wrap;margin:9px 0;font-size:12px}.key{display:inline-block;width:18px;border-top:3px solid;margin-right:5px;vertical-align:middle}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.panel{min-width:0}.panel svg{display:block;width:100%;height:208px;touch-action:pan-y}.label{font-weight:600;margin-bottom:2px}svg text{font:11px var(--font-sans,system-ui);fill:var(--muted-foreground)}
.table{overflow:auto;margin-top:8px}table{border-collapse:collapse;width:100%;min-width:510px;font-size:12px}th,td{border-bottom:1px solid var(--border);padding:8px 6px;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}.readout{min-height:42px;line-height:1.6;font-size:12px;background:var(--secondary);border-radius:var(--radius,6px);padding:8px;margin-top:9px}.wide{grid-column:1/-1}
@media(max-width:520px){.grid{grid-template-columns:minmax(0,1fr)}}</style></head><body>
<div class="controls"><label for="view">比较条件</label><select id="view"><option value="paper_saturation">同密度：论文饱和密度 0.188</option><option value="project_saturation">同密度：RBHF 项目饱和密度</option><option value="own_saturation">各模型自身饱和点</option><option value="figure2">论文图 2：kF=1.35</option><option value="density">费米面随密度变化</option><option value="bulk">状态方程与饱和性质</option><option value="tensor">ρ 张量通道的能量贡献</option></select><select id="range" aria-label="动量范围"><option value="occupied">占据区 p/kF≤1</option><option value="high">动量 0 至 4 fm⁻¹</option></select></div>
<div class="note" id="context"></div><div class="legend" id="legend"></div><div class="grid" id="plots"></div><div class="readout" id="readout">移动或点按曲线，查看最近数据点的数值。</div><div class="table" id="values"></div>
<div class="note">RBHF 圆点为项目实际求解节点，线段作视觉引导。灰虚线仅为论文 PDF 图形参考。固定点残差收敛与积分、截断收敛分别记录；RBHF 项目尚未完成后两者的精度认证。</div>
<script>const packed=__DATA__;const unpack=(keys,values)=>Object.fromEntries(keys.map((key,i)=>[key,values[i]]));const data={rows:packed.rows.map(v=>unpack(packed.keys,v)),density:packed.density.map(v=>unpack(packed.density_keys,v)),bulk:packed.bulk};
const rb='RBHF Bonn A (project)',paper='Wang 2021 (PDF path)',nk1='RHF-NK1-DELTA',nk2='RHF-NK2-DELTA';
const names={[rb]:'RBHF Bonn A · 项目数值',[paper]:'Wang 2021 · PDF 参考',[nk1]:'NK1＋δ',[nk2]:'NK2＋δ'};
const colors={[rb]:'var(--chart-3,#CC3311)',[paper]:'var(--muted-foreground,#777)',[nk1]:'var(--chart-1,#0072B2)',[nk2]:'var(--chart-2,#009E73)'};
let active=[];
function chart(title,series,key,xkey,xlabel,wide=false){
 const box=document.getElementById('plots'),width=box.clientWidth,W=Math.max(280,wide||width<520?width:(width-12)/2),H=208,L=54,R=12,T=10,B=35,pw=W-L-R,ph=H-T-B;
 const vals=series.flatMap(s=>s.points.filter(p=>p[key]!==null).map(p=>p[key]));if(!vals.length)return '';
 let low=Math.min(...vals),high=Math.max(...vals),pad=(high-low)*.13||1;low-=pad;high+=pad;
 const xs=series.flatMap(s=>s.points.map(p=>p[xkey])),xmin=Math.min(...xs),xmax=Math.max(...xs),x=v=>L+(v-xmin)/(xmax-xmin)*pw,y=v=>T+(high-v)/(high-low)*ph;
 let svg='<svg role="img" aria-label="'+title+'" viewBox="0 0 '+W+' '+H+'" data-chart="'+active.length+'">';
 for(let i=0;i<4;i++){const value=low+(high-low)*i/3,py=y(value);svg+='<line x1="'+L+'" x2="'+(W-R)+'" y1="'+py+'" y2="'+py+'" stroke="var(--border)" opacity=".65"/><text x="'+(L-7)+'" y="'+(py+4)+'" text-anchor="end">'+value.toFixed(high-low<30?1:0)+'</text>';}
 for(let i=0;i<5;i++){const value=xmin+(xmax-xmin)*i/4;svg+='<text x="'+x(value)+'" y="'+(H-17)+'" text-anchor="middle">'+value.toFixed(xmax<.5?3:2)+'</text>';}
 for(const s of series){const pts=s.points.filter(p=>p[key]!==null);if(!pts.length)continue;const path=pts.map((p,i)=>(i?'L':'M')+x(p[xkey]).toFixed(2)+','+y(p[key]).toFixed(2)).join(' ');svg+='<path d="'+path+'" fill="none" stroke="'+colors[s.model]+'" stroke-width="2.1"'+(s.model===paper?' stroke-dasharray="7 4"':'')+'/>';if(s.model===rb&&xmax<2)for(const p of pts)svg+='<circle cx="'+x(p[xkey])+'" cy="'+y(p[key])+'" r="2" fill="'+colors[s.model]+'"/>';}
 svg+='<text x="'+(L+pw/2)+'" y="'+(H-1)+'" text-anchor="middle">'+xlabel+'</text></svg>';active.push({series,key,xkey,xmin,xmax,W,L,pw,title});return '<div class="panel'+(wide?' wide':'')+'"><div class="label">'+title+'</div>'+svg+'</div>';
}
function group(rows){return [rb,nk1,nk2,paper].map(model=>({model,points:rows.filter(r=>r.model===model)})).filter(s=>s.points.length);}
function table(rows){return '<table><thead><tr><th>模型</th><th>ρ / fm⁻³</th><th>ΣS / MeV</th><th>Σ0 / MeV</th><th>ΣV / MeV</th><th>E(kF)−M / MeV</th></tr></thead><tbody>'+rows.map(r=>'<tr><td>'+names[r.model]+'</td><td>'+r.density_fm3.toFixed(6)+'</td>'+['Sigma_S_mev','Sigma_0_mev','Sigma_V_mev','E_minus_M_mev'].map(k=>'<td>'+r[k].toFixed(3)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';}
function render(){active=[];const mode=document.getElementById('view').value,high=document.getElementById('range').value==='high',plots=document.getElementById('plots');let rows=[],series=[],note='',html='';
 document.getElementById('range').hidden=['density','bulk'].includes(mode);
 if(mode==='density'||mode==='bulk'){rows=data.density;series=group(rows);note='对称核物质，相同密度重新求解。RBHF 为 27 个实际计算密度点；PDF 参考线保留其图形来源。';if(mode==='bulk'){html=chart('每粒子结合能 E/A−M [MeV]',series,'energy_per_particle_mev','density_fm3','ρ [fm⁻³]',true);document.getElementById('values').innerHTML='<table><thead><tr><th>模型</th><th>ρsat / fm⁻³</th><th>E/A−M / MeV</th><th>K / MeV</th><th>M* / M</th></tr></thead><tbody>'+data.bulk.map(r=>'<tr><td>'+names[r.model]+'</td><td>'+r.density_fm3.toFixed(6)+'</td><td>'+r.energy_per_particle_mev.toFixed(3)+'</td><td>'+r.incompressibility_mev.toFixed(1)+'</td><td>'+r.dirac_mass_ratio.toFixed(4)+'</td></tr>').join('')+'</tbody></table>';note+=' 项目 RBHF 的饱和密度与 K 来自 EOS 样条；在该密度重新求解场。';}else{for(const [label,key] of [['标量 ΣS [MeV]','Sigma_S_mev'],['时间矢量 Σ0 [MeV]','Sigma_0_mev'],['空间矢量 ΣV [MeV]','Sigma_V_mev'],['费米面单粒子能量 E(kF)−M [MeV]','E_minus_M_mev']])html+=chart(label,series,key,'density_fm3','ρ [fm⁻³]');document.getElementById('values').innerHTML='';}}
 else{const scenario=mode==='tensor'?'paper_saturation':mode;rows=data.rows.filter(r=>r.scenario===scenario&&(high?r.model!==paper:r.p_over_kF<=1+1e-12));series=group(rows);const xkey=high?'p_fm_inv':'p_over_kF',xlabel=high?'p [fm⁻¹]':'p/kF';note=scenario==='own_saturation'?'各自饱和密度，横轴按各自 kF 归一化，不能解释为相同密度比较。':'同一密度比较：ρ='+rows[0].density_fm3.toFixed(6)+' fm⁻³。';note+=' RBHF 使用 M=938.926 MeV，DDRHF 使用 M=938.9 MeV，均显示各自 E−M。';if(high)note+=' p>kF：RBHF 按 Eq.23 冻结自能；DDRHF 继续直接积分。';if(mode==='tensor'){series=series.filter(s=>s.model!==rb&&s.model!==paper);for(const [label,key] of [['ρ-T 能量期望值 [MeV]','rho_tensor_energy_mev'],['ρ-VT 能量期望值 [MeV]','rho_vt_energy_mev'],['ρ-T＋ρ-VT 合计 [MeV]','tensor_sum_energy_mev'],['独立洛伦兹张量系数 ΣT [MeV]','Sigma_T_independent_mev']])html+=chart(label,series,key,xkey,xlabel);note+=' RBHF 未输出张量顶角的通道分解，未将缺失数据画成零。';document.getElementById('values').innerHTML='';}else{for(const [label,key] of [['标量 ΣS [MeV]','Sigma_S_mev'],['时间矢量 Σ0 [MeV]','Sigma_0_mev'],['空间矢量 ΣV [MeV]','Sigma_V_mev'],['单粒子能量 E(p)−M [MeV]','E_minus_M_mev']])html+=chart(label,series,key,xkey,xlabel);const endpoints=data.rows.filter(r=>r.scenario===scenario&&r.model!==paper&&Math.abs(r.p_over_kF-1)<1e-10);document.getElementById('values').innerHTML=table(endpoints);}}
 plots.innerHTML=html;document.getElementById('context').textContent=note;document.getElementById('legend').innerHTML=series.map(s=>'<span><i class="key" style="border-color:'+colors[s.model]+';'+(s.model===paper?'border-top-style:dashed':'')+'"></i>'+names[s.model]+'</span>').join('');document.getElementById('readout').textContent='移动或点按曲线，查看最近数据点的数值。';}
document.getElementById('plots').addEventListener('pointermove',event=>{const svg=event.target.closest('svg[data-chart]');if(!svg)return;const c=active[Number(svg.dataset.chart)],rect=svg.getBoundingClientRect(),xx=(event.clientX-rect.left)/rect.width*c.W,value=c.xmin+Math.max(0,Math.min(1,(xx-c.L)/c.pw))*(c.xmax-c.xmin);document.getElementById('readout').innerHTML=c.title+'：'+c.series.map(s=>{const candidates=s.points.filter(p=>p[c.key]!==null);if(!candidates.length)return '';const near=candidates.reduce((a,b)=>Math.abs(a[c.xkey]-value)<Math.abs(b[c.xkey]-value)?a:b);return '<span style="color:'+colors[s.model]+'">'+names[s.model]+' '+near[c.key].toFixed(4)+' MeV ('+near[c.xkey].toFixed(4)+')</span>';}).filter(Boolean).join(' · ');});
document.getElementById('view').addEventListener('change',render);document.getElementById('range').addEventListener('change',render);window.addEventListener('resize',render);render();
</script></body></html>'''
    (output / "comparison.html").write_text(html.replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":"))), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rbhf-project", type=Path, required=True)
    parser.add_argument("--scan", type=Path, default=Path("outputs/density_recheck/bonn/scan.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--points", type=int, default=48)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args(argv)
    project = args.rbhf_project.resolve()
    scan_path = (project / args.scan).resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) and not args.resume:
        parser.error("Use an empty output directory or --resume")
    sys.path.insert(0, str(project))
    from rbhf.step01_units import NUCLEON_MASS
    from rbhf.step03_dirac import MeanFields
    from rbhf.step10_iteration import SolverConfig, solve_matter as solve_rbhf
    from rbhf.step11_eos import binding_energies, eos_derivatives
    from rbhf.step15_figure_calculations import fields_from_record
    from rbhf.step22_pole_audit import audit_record

    sources = [scan_path, project / "data/paper_figure_reference.json",
               project / "data/paper_table1.json", Path(__file__).resolve()]
    sources += sorted((project / "rbhf").glob("*.py"))
    sources += sorted((ROOT / "src/finite_nucleus").rglob("*.py"))
    sources += [ROOT / "scripts/calculate_matter_self_energies.py",
                ROOT / "scripts/calculate_saturation_spectrum.py"]
    scan = read_json(scan_path)
    runs = sorted(scan["runs"], key=lambda r: r["kf_fm_inverse"])
    for run in runs:
        validate_record(run)
    rho = [r["energy"]["density_fm_minus3"] for r in runs]
    ea = [r["energy"]["binding_eq20_mev"] for r in runs]
    minima = eos_derivatives(rho, ea)["interpolated_minima"]
    if len(minima) != 1:
        raise ValueError("Expected one interior minimum in the RBHF EOS scan")
    minimum = minima[0]
    print("RBHF scan minimum:", minimum, flush=True)
    rbhf_code = {str(p): sha256(p) for p in sorted((project / "rbhf").glob("*.py"))}
    config = dict(runs[0]["config"], tolerance_mev=.005)
    solver_config = SolverConfig(**config)

    def exact_record(rho_value, label):
        path = output / "rbhf_runs" / f"{label}.json"
        kf = fermi_momentum(rho_value)
        if path.exists():
            record = read_json(path)
            if (record.get("code_sha256") != rbhf_code
                    or record["config"] != asdict(solver_config)
                    or abs(record["kf_fm_inverse"] - kf) > 1e-12):
                raise ValueError(f"Cannot reuse stale RBHF output: {path}")
            validate_record(record)
            return record, path
        seed = min(runs, key=lambda r: abs(r["kf_fm_inverse"] - kf))
        print(f"Solving RBHF {label}, rho={rho_value:.10f}, kF={kf:.10f}", flush=True)
        checkpoint = path.with_suffix(".checkpoint.json")
        def save_checkpoint(result):
            save_json(checkpoint, result.to_dict())
        result = solve_rbhf(kf, solver_config, initial_fields=fields_from_record(seed),
                            checkpoint=save_checkpoint,
                            progress=lambda message: print(f"{label}: {message}", flush=True))
        record = result.to_dict()
        record["energy"] = binding_energies(kf, result.fields, result.sigma[0])
        record["code_sha256"] = rbhf_code
        record["seed_source"] = str(scan_path)
        record["seed_kF_fm_inv"] = seed["kf_fm_inverse"]
        validate_record(record)
        audit = audit_record(record, n_hole=16, n_angle=16, jmax=1)
        record["pole_audit"] = audit
        record["finite_grid_result_usable"] = audit["status"] == "clear_sampled"
        save_json(path, record)
        validate_record(record)
        return record, path

    paper_sat_record, paper_sat_path = exact_record(.188, "paper_saturation")
    project_sat_record, project_sat_path = exact_record(minimum["rho0_fm_minus3"], "project_saturation")
    sources += [paper_sat_path, project_sat_path]
    fig2_record = next(r for r in runs if abs(r["kf_fm_inverse"] - 1.35) < 1e-12)
    records = {"figure2": (fig2_record, str(scan_path)),
               "paper_saturation": (paper_sat_record, str(paper_sat_path)),
               "project_saturation": (project_sat_record, str(project_sat_path)),
               "own_saturation": (project_sat_record, str(project_sat_path))}
    rows, channels, density_rows, raw_nodes, checks, models = [], [], [], [], [], {}

    def check(name, error, tolerance, **context):
        checks.append({"check": name, "error": float(error), "tolerance": tolerance,
                       "passed": bool(abs(error) <= tolerance), **context})

    for scenario, (record, source) in records.items():
        native = fields_from_record(record)
        kf = record["kf_fm_inverse"]
        r = density(kf)
        saved_p = np.asarray(record["momenta_mev"]) / HBARC
        saved_p[-1] = kf
        momenta = np.unique(np.r_[saved_p, np.linspace(kf, 4, 100)])
        fields = dict(zip(COMPONENTS, native.at(momenta * HBARC)))
        energy = native.energy(momenta * HBARC) - NUCLEON_MASS
        for i, p in enumerate(momenta):
            sampling = "saved RBHF momentum node" if p <= kf + 1e-12 else "Eq.23 frozen Fermi fields"
            rows.append(comparison_row(scenario, RBHF, r, kf, p, NUCLEON_MASS,
                        {c: fields[c][i] for c in COMPONENTS}, energy[i], sampling=sampling, source=source))
        for i, p in enumerate(record["momenta_mev"]):
            raw_nodes.append({"scenario": scenario, "p_mev": p, "p_fm_inv": p / HBARC,
                              **{f"U_{c}_mev": record[f"U_{c}_mev"][i] for c in COMPONENTS},
                              "E_minus_M_mev": float(native.energy(p) - NUCLEON_MASS), "source": source})
        recalculated = binding_energies(kf, native, np.asarray(record["Sigma_pp_mp_mm_mev"])[0])
        for key in ("binding_eq20_mev", "binding_eq21_mev"):
            check("RBHF saved energy recomputation", recalculated[key] - record["energy"][key],
                  1e-8, scenario=scenario, energy_formula=key)
        check("RBHF two energy formulas", recalculated["energy_consistency_error_mev"], .01,
              scenario=scenario)
        for c, arr in zip(COMPONENTS, native.at(np.array([kf, 4]) * HBARC)):
            check("RBHF Eq23 frozen fields", arr[1] - arr[0], 1e-8, scenario=scenario, component=c)

    for record in runs:
        kf = record["kf_fm_inverse"]
        native = fields_from_record(record)
        row = comparison_row("density", RBHF, density(kf), kf, kf, NUCLEON_MASS,
                             {c: record[f"U_{c}_mev"][-1] for c in COMPONENTS},
                             native.energy(kf * HBARC) - NUCLEON_MASS, source=str(scan_path))
        density_rows.append(row | {"energy_per_particle_mev": record["energy"]["binding_eq20_mev"]})

    bulk = [{"model": RBHF, "density_fm3": minimum["rho0_fm_minus3"],
             "energy_per_particle_mev": project_sat_record["energy"]["binding_eq20_mev"],
             "incompressibility_mev": minimum["K_infinity_mev"],
             "dirac_mass_ratio": project_sat_record["energy"]["dirac_mass_at_kf_ratio"],
             "minimum_method": "EOS CubicSpline minimum; fields solved anew at this density"}]
    for name in MODELS:
        model = build_model(name)
        models[name] = model.metadata
        with registered(model.parameters):
            sat = find_saturation(model, args.points)
            bulk.append({"model": name, "density_fm3": sat["density_fm3"],
                         "energy_per_particle_mev": sat["state"]["energy_per_particle"],
                         "incompressibility_mev": sat["incompressibility_mev"],
                         "dirac_mass_ratio": sat["state"]["dirac_mass_ratios"]["n"],
                         "minimum_method": "Self-consistent zero-pressure root"})
            for scenario, (record, _) in records.items():
                r = sat["density_fm3"] if scenario == "own_saturation" else density(record["kf_fm_inverse"])
                kf = fermi_momentum(r)
                p = np.unique(np.r_[np.linspace(0, kf, 101), np.linspace(kf, 4, 100)])
                options = dict(density=r, asymmetry=0., parameter_set=name,
                               delta_extension=model.delta, tolerance=1e-10)
                spectrum = solve_matter_spectrum(p, points=args.points, **options)
                calculated, resolved = spectrum_rows(spectrum, model.parameters.M)
                calculated = [v for v in calculated if v["species"] == "n"]
                for row in calculated:
                    fields = {c: row[f"Sigma_{c}_mev"] for c in COMPONENTS}
                    rows.append(comparison_row(scenario, name, r, kf, row["k_fm_inv"],
                                model.parameters.M, fields, row["E_minus_M_mev"],
                                tensor=(row["rho_tensor_energy_mev"], row["rho_vt_energy_mev"]),
                                rearrangement=spectrum.matter.rearrangement, sampling="direct RHF momentum integral",
                                source="finite_nucleus.solvers.matter.solve_matter_spectrum"))
                channels += [dict(v, scenario=scenario) for v in resolved if v["species"] == "n"]
                check("RHF channel energy closure", max(abs(v["energy_decomposition_error_mev"]) for v in calculated),
                      1e-8, model=name, scenario=scenario)
                refined = solve_matter_spectrum([0, kf, 4], points=args.points + 16, **options)
                indices = [0, int(np.flatnonzero(np.isclose(p, kf, atol=1e-12, rtol=0))[0]), len(p)-1]
                check("RHF quadrature refinement", max(float(np.max(abs(
                      spectrum.self_energies["n"][c][indices] - refined.self_energies["n"][c])))
                      for c in COMPONENTS), 1e-6, model=name, scenario=scenario)
            for kf in [r["kf_fm_inverse"] for r in runs]:
                state = solve_matter(density(kf), 0., name, points=args.points,
                                     tolerance=1e-10, delta_extension=model.delta)
                row = comparison_row("density", name, density(kf), kf, kf, model.parameters.M,
                                     state.fermi_self_energies["n"], state.chemical_potentials["n"] - model.parameters.M,
                                     rearrangement=state.rearrangement,
                                     source="finite_nucleus.solvers.matter.solve_matter")
                density_rows.append(row | {"energy_per_particle_mev": state.energy_per_particle})
            print(f"Finished {name}", flush=True)

    reference = read_json(project / "data/paper_figure_reference.json")
    def reference_fields(number, x):
        fields = {}
        for c, key in zip(COMPONENTS, ("scalar", "time", "space")):
            points = np.asarray(reference["figures"][str(number)]["full_dirac_curves"][key])
            xx, index = np.unique(points[:, 0], return_index=True)
            fields[c] = np.interp(x, xx, points[index, 1])
        return fields
    kf = 1.35
    for fraction in np.linspace(0, 1, 101):
        fields = reference_fields(2, fraction)
        energy = fields["0"] + np.hypot(NUCLEON_MASS + fields["S"], HBARC * kf * fraction + fields["V"]) - NUCLEON_MASS
        rows.append(comparison_row("figure2", PAPER, density(kf), kf, kf * fraction, NUCLEON_MASS,
                                   fields, energy, sampling="PDF graphic path interpolation",
                                   source="RBHF/data/paper_figure_reference.json; not a solver output"))
    eos = np.asarray(reference["figures"]["4"]["full_dirac_curves"]["energy"])
    xx, index = np.unique(eos[:, 0], return_index=True)
    for kf in np.linspace(1.1, 1.6, 101):
        fields = reference_fields(3, kf)
        energy = fields["0"] + np.hypot(NUCLEON_MASS + fields["S"], HBARC * kf + fields["V"]) - NUCLEON_MASS
        row = comparison_row("density", PAPER, density(kf), kf, kf, NUCLEON_MASS,
                             fields, energy, sampling="PDF graphic path interpolation",
                             source="RBHF/data/paper_figure_reference.json; not a solver output")
        density_rows.append(row | {"energy_per_particle_mev": float(np.interp(kf, xx, eos[index, 1]))})
    table = read_json(project / "data/paper_table1.json")["RBHF_Bonn_A"]
    bulk.append({"model": PAPER, "density_fm3": table["rho0_fm_minus3"],
                 "energy_per_particle_mev": table["binding_mev"],
                 "incompressibility_mev": table["K_infinity_mev"],
                 "dirac_mass_ratio": table["dirac_mass_ratio"], "minimum_method": "Published Table I"})
    endpoints = [r for r in rows if r["model"] != PAPER
                 and (abs(r["p_over_kF"]) < 1e-12 or abs(r["p_over_kF"] - 1) < 1e-12)]
    write_csv(output / "momentum_comparison.csv", rows)
    write_csv(output / "fermi_surface_density.csv", density_rows)
    write_csv(output / "rbhf_momentum_nodes.csv", raw_nodes)
    write_csv(output / "tensor_and_meson_channels.csv", channels)
    write_csv(output / "saturation_properties.csv", bulk)
    write_csv(output / "endpoint_values.csv", endpoints)
    if args.plot:
        plot_results(rows, density_rows, bulk, output)
    payload = {"created_utc": datetime.now(timezone.utc).isoformat(), "rbhf_project": str(project),
               "rbhf_scan": str(scan_path), "rbhf_scan_points": len(runs), "rbhf_mass_mev": NUCLEON_MASS,
               "rhf_mass_mev": 938.9, "source_sha256": {str(p): sha256(p) for p in sources},
               "rbhf_config": asdict(solver_config), "rbhf_scan_minimum": minimum,
               "saturation": bulk, "rhf_models": models,
               "fixed_point_converged": True, "integration_converged": False,
               "paper_reproduction_validated": False, "checks": checks,
               "passed": all(c["passed"] for c in checks),
               "tensor_scope": "Independent tensor coefficient is zero; RBHF channel decomposition is unavailable, stored as null, never as zero.",
               "high_momentum_scope": "RBHF fields frozen for p>kF following Eq.23; DDRHF fields evaluated at external momentum.",
               "paper_reference_scope": "PDF path data are graphical references, not original author numerical tables.",
               "mass_scope": "Keep each project's native mass and compare E-M; Bonn mass 938.926, DDRHF mass 938.9 MeV.",
               "scan_scope": "RBHF saturation density and K from CubicSpline EOS interpolation; self-energies and E/A recomputed at that density."}
    save_json(output / "results.json", payload)
    write_report(payload, endpoints, output)
    write_html(rows, density_rows, bulk, output)
    print(f"Saved {len(rows)} momentum rows, {len(checks)} checks to {output}", flush=True)
    if not payload["passed"]:
        raise RuntimeError("Comparison checks failed; inspect results.json")


if __name__ == "__main__":
    main()
