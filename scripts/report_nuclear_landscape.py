#!/usr/bin/env python3
"""Audit a spherical even-even survey and report conditional nuclear boundaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

for _thread_variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_thread_variable] = "1"
import numpy as np

from nuclear_landscape_analysis import (attach_separations, density_observables, drip_crossings,
                                       even_isobar_minima, localization_crossings, low_l_tail, survey_model_matches)
from run_nuclear_landscape import SYMBOLS, read, write


TARGET_Z = (2, 4, 6, 8, 10, 12, 20)


def audit_case(case, source):
    directory = Path(case["directory"])
    row = dict(case=case["case"], Z=case["Z"], N=case["N"], A=case["A"],
               directory=str(directory), accepted=False, energy_mev=None, error=None)
    if not (directory / "status.json").exists():
        row["error"] = "not_completed"
        return row
    status = read(directory / "status.json")
    if not status.get("success"):
        row["error"] = status.get("error", "failed")
        return row
    try:
        result = read(directory / "result.json")
        config = read(directory / "resolved_config.json")
        settings = result["settings"]
        z, n = case["Z"], case["N"]
        checks = dict(converged=result["converged"] is True,
            identity=result["nucleus"] == dict(Z=z, N=n, A=z+n) and result["parameter_set"] == "PKA1",
            mode=result["mode"] == "rhfb" and config["calculation"] == "rhfb",
            survey_physics=survey_model_matches(settings, result.get("parameter_overrides")),
            ph_residual=result["field_residual_mev"] < settings["tolerance"],
            pp_residual=result["pairing_residual_mev"] < settings["pairing_tolerance"])
        if hashlib.sha256(Path(case["input"]).read_bytes()).hexdigest() != case["input_sha256"]:
            raise ValueError("Recorded input checksum changed")
        from finite_nucleus.basis.spherical_basis import DiracOscillatorBasis
        space = DiracOscillatorBasis(z+n, parameter_set="PKA1", shells=settings["shells"],
            kappa_max=settings["kappa_max"], spacing=settings["spacing"], radius=settings["radius"],
            oscillator_length=settings["oscillator_length"])
        with np.load(directory / "state.npz", allow_pickle=False) as state:
            np.testing.assert_allclose(state["r"], space.r, atol=0, rtol=0)
            np.testing.assert_allclose(state["w"], space.w, atol=0, rtol=0)
            pair, numbers = {}, {}
            fixed_bands = settings.get("sea_band_selection") == "free_dirac_dimensions"
            if fixed_bands:
                expected_counts = {str(k): int(np.count_nonzero(np.linalg.eigvalsh(h) < 0))
                                   for k, h in space.kinetic.items()}
                checks["sea_band_dimensions"] = settings.get("sea_band_counts") == expected_counts
            for t, species, target in ((0, "n", n), (1, "p", z)):
                numbers[species] = sum(2*abs(k)*float(np.trace(state[f"rho_{t}_{k}"])) for k in space.kappas)
                pair[species] = -.5*sum(2*abs(k)*float(np.trace(state[f"delta_{t}_{k}"] @ state[f"kappa_{t}_{k}"]))
                                         for k in space.kappas)
                diag = result["diagnostics"][species]
                checks[species + "_number"] = abs(numbers[species]-target) < 1e-8
                checks[species + "_pairing_trace"] = abs(pair[species]-result["pairing_energies"][species]) < 1e-8
                checks[species + "_canonical"] = diag["canonical_normalization_error"] < 1e-8
                checks[species + "_stationarity"] = diag["full_fresh_hfb_commutator_mev"] < 5*settings["tolerance"]
                if fixed_bands:
                    sea_number = 0.
                    for k in space.kappas:
                        _, vectors = np.linalg.eigh(state[f"h_{t}_{k}"])
                        q = vectors[:, :expected_counts[str(k)]]
                        sea_number += 2*abs(k)*float(np.trace(q.T @ state[f"rho_{t}_{k}"] @ q))
                    checks[species + "_sea_number_trace"] = abs(
                        sea_number-diag["virtual_sea_particle_number"]) < 1e-8
            energy = result["energy_with_microscopic_cm"]
            checks["energy_decomposition"] = abs(result["energy_no_cm"] -
                (result["energy_particle_hole"]+sum(pair.values()))) < 1e-8
            checks["finite"] = bool(np.isfinite(energy))
            observables = density_observables(state, result | {"_directory": str(directory)})
            tail = low_l_tail(state, space, observables["tail_core_radius_fm"])
            proton_tail = low_l_tail(state, space, observables["proton_tail_core_radius_fm"], "proton")
            checks["tail_trace"] = abs(tail["neutron_tail_from_normal_matrix"] -
                                      observables["neutrons_beyond_core_plus_2fm"]) < 1e-8
            checks["proton_tail_trace"] = abs(proton_tail["proton_tail_from_normal_matrix"] -
                observables["protons_beyond_neutron_core_plus_2fm"]) < 1e-8
            checks["density_n"] = abs(observables["density_integral_n"]-n) < 1e-7
            checks["density_p"] = abs(observables["density_integral_p"]-z) < 1e-7
        row.update(checks=checks)
        if not all(checks.values()):
            row["error"] = "audit_failed: " + ",".join(k for k, v in checks.items() if not v)
            return row
        row.update(accepted=True, energy_mev=energy, binding_mev=-energy,
            sea_band_selection=settings.get("sea_band_selection", "normal_energy_threshold"),
            energy_no_cm_mev=result["energy_no_cm"],
            cm_correction_mev=result["energy_cm_microscopic"],
            lambda_n_mev=result["chemical_potentials_mev"]["n"], lambda_p_mev=result["chemical_potentials_mev"]["p"],
            rn_fm=result["neutron_rms_radius"], rp_fm=result["proton_rms_radius"],
            matter_radius_fm=float(np.sqrt((n*result["neutron_rms_radius"]**2+z*result["proton_rms_radius"]**2)/(n+z))),
            skin_fm=result["neutron_rms_radius"]-result["proton_rms_radius"],
            pairing_n_mev=pair["n"], pairing_p_mev=pair["p"],
            gap_n_mev=result["average_pairing_gaps_mev"]["n"],
            virtual_sea_number_n=result["diagnostics"]["n"]["virtual_sea_particle_number"],
            virtual_sea_number_p=result["diagnostics"]["p"]["virtual_sea_particle_number"],
            dirac_gap_n_mev=result["diagnostics"]["n"]["dirac_spectral_gap_mev"],
            dirac_gap_p_mev=result["diagnostics"]["p"]["dirac_spectral_gap_mev"],
            iterations=result["iterations"], ph_residual_mev=result["field_residual_mev"],
            pp_residual_mev=result["pairing_residual_mev"], **observables, **tail, **proton_tail)
    except Exception as exc:
        row["error"] = type(exc).__name__ + ": " + str(exc)
    return row


def table_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(k for row in rows for k in row if k not in ("checks",)))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                         for k, v in row.items() if k in keys} for row in rows)


def plots(output, rows, minima, reference=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    good = [r for r in rows if r["accepted"]]
    norm = TwoSlopeNorm(vmin=-10., vcenter=0., vmax=30.)
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
        for row in rows:
            if not row["accepted"]:
                ax.scatter(row["N"], row["Z"], marker="x", s=36, color=".4")
        known = [r for r in good if r["S2n_mev"] is not None]
        image = ax.scatter([r["N"] for r in known], [r["Z"] for r in known],
                           c=[r["S2n_mev"] for r in known], marker="s", s=65,
                           cmap="RdBu", norm=norm, edgecolors=".5", linewidths=.4)
        fig.colorbar(image, ax=ax, label="S2n (MeV), clipped outside [-10, 30]", extend="both")
        unknown = [r for r in good if r["S2n_mev"] is None]
        ax.scatter([r["N"] for r in unknown], [r["Z"] for r in unknown], marker="s", s=65,
                   facecolors="none", edgecolors=".4", label="S2n unavailable")
        local_minima = [r for r in minima if r["both_neighbouring_even_isobars_computed"]
                        and r["localization_and_known_channels_compatible"]]
        ax.scatter([r["N"] for r in local_minima], [r["Z"] for r in local_minima], marker="*", s=90,
                   facecolors="none", edgecolors="black", linewidths=1., label="Even-isobar mass minimum")
        candidates = [r for r in good if r["halo_candidate_screen"]]
        if candidates:
            ax.scatter([r["N"] for r in candidates], [r["Z"] for r in candidates], marker="o", s=110,
                       facecolors="none", edgecolors="#009E73", linewidths=1.5, label="Halo screening candidate")
        ax.set(xlabel="Neutron number N", ylabel="Proton number Z", title="PKA1 + spherical RHFB: finite-basis even-even survey")
        ax.set_yticks(sorted({r["Z"] for r in rows}), [SYMBOLS[z] for z in sorted({r["Z"] for r in rows})])
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=3, fontsize=8)
        fig.savefig(output / "nuclide_chart.png", dpi=180)
        fig.savefig(output / "nuclide_chart.svg")
        plt.close(fig)
        fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
        for ax, z in zip(axes.flat, TARGET_Z):
            chain = sorted([r for r in rows if r["Z"] == z], key=lambda r: r["N"])
            values = [r["S2n_mev"] if r.get("S2n_mev") is not None else np.nan for r in chain]
            ax.plot([r["N"] for r in chain], values, "o-", markersize=3, color="#0072B2", label="PKA1 shell10, k<=5")
            evaluated = [r for r in (reference or {}).get("nuclei", []) if r["Z"] == z
                         and r.get("S2n") is not None and not r["S2n"]["extrapolated"]]
            if evaluated:
                ax.errorbar([r["N"] for r in evaluated], [r["S2n"]["value_mev"] for r in evaluated],
                            yerr=[r["S2n"]["uncertainty_mev"] for r in evaluated], fmt="s", ms=3,
                            color="#D55E00", alpha=.8, label="AME2020")
                ax.legend(fontsize=7)
            ax.axhline(0, color=".3", linewidth=.8)
            ax.set(title=SYMBOLS[z], xlabel="N", ylabel="S2n (MeV)")
            ax.grid(alpha=.15)
        axes.flat[-1].axis("off")
        axes.flat[-1].text(0, .8, "Missing endpoints remain gaps.\nSign changes require basis checks.\nNo continuum or deformation search.", va="top")
        fig.savefig(output / "s2n_chains.png", dpi=180)
        fig.savefig(output / "s2n_chains.svg")
        plt.close(fig)


def make_html(output, rows, minima, basis=None):
    # Interactive scatter with tabular values for every point, not interpolated cells.
    compact = [{k: r.get(k) for k in ("case", "Z", "N", "accepted", "S2n_mev", "S2p_mev", "rn_fm", "rp_fm",
        "lambda_n_mev", "lambda_p_mev", "neutrons_beyond_core_plus_2fm", "low_l_fraction_of_neutron_tail", "halo_candidate_screen", "proton_halo_candidate_screen", "error")} for r in rows]
    stars = [r["case"] for r in minima if r["both_neighbouring_even_isobars_computed"]
             and r["localization_and_known_channels_compatible"]]
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><style>
body{margin:0;color:var(--foreground,#17212b);font-family:var(--font-sans,system-ui,sans-serif);font-size:13px}
select,button{background:var(--secondary,#f1f4f7);color:var(--foreground,#17212b);border:1px solid var(--border,#d2d9e0);padding:5px;border-radius:var(--radius,6px)}
svg{width:100%;min-width:640px;display:block;height:340px}.chartwrap{overflow-x:auto}svg text{fill:var(--foreground,#17212b);font-size:11px}.axis{stroke:var(--border,#d2d9e0)}
.note{color:var(--muted-foreground,#526170);margin:7px 0}.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
#detail{background:var(--secondary,#f1f4f7);border-radius:var(--radius,6px);padding:12px;min-height:44px;margin-top:8px}
table{width:100%;border-collapse:collapse;font-size:12px}th,td{padding:4px 6px;text-align:right;border-bottom:1px solid var(--border,#d2d9e0)}
td:first-child,th:first-child{text-align:left}.tabwrap{max-height:230px;overflow:auto;margin-top:10px}
</style><body><div class="controls"><b>PKA1：偶偶核滴线与稳定带筛查</b><label>显示 <select id="metric"><option value="S2n_mev">双中子分离能 S₂n</option><option value="S2p_mev">双质子分离能 S₂p</option></select></label></div>
<p class="note">__BASIS_NOTE__</p>
<p class="note">方块为已计算点；× 为失败或未完成；灰框为分离能缺少端点；★ 为采样偶偶质量极小值；圆圈为中子晕筛查候选；斜线表示对应化学势非负。点击点查看数据。</p>
<div class="chartwrap"><svg id="chart" viewBox="0 0 700 320" role="img" aria-label="偶偶核的核素图"></svg></div>
<div id="detail">正分离能仅关闭相应的双核子发射通道。灰色或失败点不表示零能量。</div>
<p class="note">颜色：蓝色为正，橙色为负，色深按 |S₂q| 增加并在 15 MeV 饱和。范围仅为本次扫描；球形谐振子基不能确认连续谱晕核。</p>
<div class="tabwrap"><table><thead><tr><th>核素</th><th>S₂n / MeV</th><th>S₂p / MeV</th><th>rₙ / fm</th><th>λₙ / MeV</th></tr></thead><tbody id="values"></tbody></table></div>
<script>const rows=__DATA__,stars=new Set(__STARS__);const symbols={2:'He',4:'Be',6:'C',8:'O',10:'Ne',12:'Mg',14:'Si',16:'S',18:'Ar',20:'Ca',22:'Ti'};
const svg=document.getElementById('chart'),detail=document.getElementById('detail');const ns='http://www.w3.org/2000/svg';
function el(t,a,txt){let n=document.createElementNS(ns,t);for(const[k,v]of Object.entries(a))n.setAttribute(k,v);if(txt!==undefined)n.textContent=txt;svg.appendChild(n);return n;}
function fmt(v){return v===null||v===undefined?'未知':Number(v).toFixed(3)}
function draw(){svg.innerHTML='';const m=document.getElementById('metric').value,maxN=Math.max(...rows.map(r=>r.N)),x=n=>45+(n-1)/(maxN+1)*630,y=z=>275-(z-2)/Math.max(2,Math.max(...rows.map(r=>r.Z))-2)*245;
for(let n=0;n<=maxN;n+=8){el('line',{x1:x(n),x2:x(n),y1:20,y2:280,class:'axis'});el('text',{x:x(n),y:300,'text-anchor':'middle'},n)}
for(let z=2;z<=Math.max(...rows.map(r=>r.Z));z+=2){el('text',{x:30,y:y(z)+4,'text-anchor':'end'},symbols[z]);}
el('text',{x:360,y:317,'text-anchor':'middle'},'中子数 N');
for(const r of rows){const v=r[m],xx=x(r.N),yy=y(r.Z);let mark;if(!r.accepted){mark=el('text',{x:xx,y:yy+4,'text-anchor':'middle',fill:'var(--muted-foreground,#526170)'},'×')}else{const intensity=v===null?0:Math.min(Math.abs(v)/15,1);let fill=v===null?'none':v>=0?'var(--info,#0072b2)':'var(--warning,#d55e00)';mark=el('rect',{x:xx-5.5,y:yy-5.5,width:11,height:11,fill,stroke:'var(--muted-foreground,#526170)','fill-opacity':.25+.75*intensity});}
if(r.accepted&&r[m==='S2n_mev'?'lambda_n_mev':'lambda_p_mev']>=0)el('line',{x1:xx-5,y1:yy+5,x2:xx+5,y2:yy-5,stroke:'var(--foreground,#17212b)','stroke-width':1.2,'pointer-events':'none'});
if(r.halo_candidate_screen)el('circle',{cx:xx,cy:yy,r:8,fill:'none',stroke:'var(--chart-2,#009e73)','stroke-width':1.5,'pointer-events':'none'});if(stars.has(r.case))el('text',{x:xx,y:yy+4,'text-anchor':'middle','pointer-events':'none'},'★');mark.style.cursor='pointer';mark.setAttribute('tabindex','0');mark.setAttribute('aria-label',r.case+' '+fmt(v)+' MeV');let select=()=>{detail.textContent=r.case+' (Z='+r.Z+', N='+r.N+')：S₂n='+fmt(r.S2n_mev)+' MeV，S₂p='+fmt(r.S2p_mev)+' MeV，rₙ='+fmt(r.rn_fm)+' fm，rₚ='+fmt(r.rp_fm)+' fm，λₙ='+fmt(r.lambda_n_mev)+' MeV，λₚ='+fmt(r.lambda_p_mev)+' MeV。'+(r.halo_candidate_screen?' [中子晕筛查候选]':'')+(r.proton_halo_candidate_screen?' [质子晕筛查候选]':'')+(r.accepted?'':r.error);};mark.addEventListener('click',select);mark.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' ')select()});let title=document.createElementNS(ns,'title');title.textContent=r.case+': '+fmt(v)+' MeV';mark.appendChild(title);}}
document.getElementById('metric').addEventListener('change',draw);draw();let tbody=document.getElementById('values');for(const r of rows){let tr=document.createElement('tr');for(const v of [r.case,fmt(r.S2n_mev),fmt(r.S2p_mev),fmt(r.rn_fm),fmt(r.lambda_n_mev)]){let td=document.createElement('td');td.textContent=v;tr.appendChild(td)}tbody.appendChild(tr)}
</script></body></html>""".replace("__DATA__", json.dumps(compact, ensure_ascii=False, allow_nan=False)).replace("__STARS__", json.dumps(stars))
    basis_note = f"本页 {sum(r['accepted'] for r in rows)}/{len(rows)} 个点通过核验。"
    if basis:
        basis_note += f"设置：{basis['shells']} 壳，|κ|≤{basis['kappa_max']}，网格 {basis['spacing']} fm。不同基空间的比较见完整报告。"
    html = html.replace("__BASIS_NOTE__", basis_note)
    (output / "landscape.html").write_text(html, encoding="utf-8")


def summarize(study_dir, output, *, allow_partial=False, make_plots=False, supplements=(), reference_path=None):
    study = read(study_dir / "study.json")
    source = Path(study["source_root"])
    sys.path.insert(0, str(source / "src"))
    for relative, sha in study["source_sha256"].items():
        if hashlib.sha256((source / relative).read_bytes()).hexdigest() != sha:
            raise ValueError("Source changed since preparation: " + relative)
    output.mkdir(parents=True, exist_ok=True)
    raw_rows = [audit_case(case, source) | dict(study=str(study_dir)) for case in study["cases"]]
    attempts = [dict(case=r["case"], study=r["study"], accepted=r["accepted"], error=r["error"])
                for r in raw_rows]
    supplemental_checks = []
    for supplement in supplements:
        extra = read(supplement / "study.json")
        if extra["basis"] != study["basis"] or extra["source_sha256"] != study["source_sha256"]:
            raise ValueError("Supplements must use identical source and basis; report refinements separately")
        existing = {r["case"]: i for i, r in enumerate(raw_rows)}
        for case in extra["cases"]:
            candidate = audit_case(case, source) | dict(study=str(supplement))
            attempts.append(dict(case=candidate["case"], study=candidate["study"],
                                 accepted=candidate["accepted"], error=candidate["error"]))
            if case["case"] not in existing:
                raw_rows.append(candidate)
                continue
            index = existing[case["case"]]
            old = raw_rows[index]
            supplemental_checks.append(dict(case=case["case"], study=str(supplement),
                accepted=candidate["accepted"], replacing=not old["accepted"] and candidate["accepted"],
                energy_difference_mev=candidate["energy_mev"]-old["energy_mev"]
                    if candidate["accepted"] and old["accepted"] else None))
            if not old["accepted"] and candidate["accepted"]:
                raw_rows[index] = candidate
    rows = attach_separations(raw_rows)
    if not allow_partial and any(r["error"] == "not_completed" for r in attempts):
        raise ValueError("Incomplete runs; use --allow-partial for a labelled interim report")
    ncross, nlimits = drip_crossings(rows, kind="S2n")
    pcross, plimits = drip_crossings(rows, kind="S2p")
    minima = even_isobar_minima(rows)
    chemical_crossings = localization_crossings(rows)
    reference = read(reference_path) if reference_path else None
    if reference:
        by_case = {r["case"]: r for r in reference["nuclei"]}
        comparisons = []
        for row in rows:
            evaluated = by_case.get(row["case"], {})
            for kind in ("S2n", "S2p"):
                datum, calculated = evaluated.get(kind), row.get(kind + "_mev")
                if calculated is not None and datum is not None:
                    comparisons.append(dict(case=row["case"], kind=kind, calculated_mev=calculated,
                        evaluated_mev=datum["value_mev"], quoted_uncertainty_mev=datum["uncertainty_mev"],
                        extrapolated=datum["extrapolated"], difference_mev=calculated-datum["value_mev"]))
        write(output / "ame2020_comparison.json", comparisons)
        table_csv(output / "ame2020_comparison.csv", comparisons)
    for filename, values in (("nuclei", rows), ("neutron_crossings", ncross), ("proton_crossings", pcross),
                             ("neutron_scan_limits", nlimits), ("proton_scan_limits", plimits),
                             ("chemical_potential_crossings", chemical_crossings),
                             ("even_isobar_minima", minima), ("calculation_attempts", attempts)):
        write(output / (filename + ".json"), values)
        table_csv(output / (filename + ".csv"), values)
    selected = [r for r in rows if r["case"] in ("He6", "He8", "Be14", "C22", "O24", "O26", "Ne30", "Ne32", "Mg40", "Ca60")
                or r["halo_candidate_screen"] or r["proton_halo_candidate_screen"]]
    table_csv(output / "selected_halo_and_boundary_cases.csv", selected)
    verification = dict(total=len(rows), accepted=sum(r["accepted"] for r in rows),
        failures=[dict(case=r["case"], reason=r["error"]) for r in rows if not r["accepted"]],
        pending=sum(r["error"] == "not_completed" for r in attempts),
        calculation_attempts=len(attempts),
        accepted_attempts=sum(r["accepted"] for r in attempts),
        scope="even-even spherical oscillator-basis screening; odd thresholds, beta stability and lifetimes uncomputed",
        thresholds=dict(weak_binding_s2n_mev=[0, 2], exterior_neutrons=.1, low_l_tail_fraction=.5),
        thresholds_are_screening_not_halo_definitions=True,
        source_root=str(source), basis=study["basis"],
        supplemental_checks=supplemental_checks,
        reference=str(reference_path) if reference_path else None,
        report_sources_sha256={Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "nuclear_landscape_analysis.py": hashlib.sha256(Path(__file__).with_name("nuclear_landscape_analysis.py").read_bytes()).hexdigest()})
    write(output / "verification.json", verification)
    lines = ["# PKA1 轻核同位素链、双核子滴线与稳定带筛查", "",
        f"已核验 {verification['accepted']}/{len(rows)} 个球形偶偶 RHFB 解；待完成 {verification['pending']}。",
        "", "## 计算范围与判据", "",
        "目标链：He、Be、C、O、Ne、Mg、Ca；Si、S、Ar 为相邻质量与质子分离能支撑点。",
        "PKA1 + 自洽 Gogny D1S，no_sea=full。所有点采用 study.json 记录的相同数值截断。",
        "full 表示本程序连续连接到空 Dirac 海的完整 Dirac-Nambu 驻定分支；该准粒子求和约定尚未被证明与原始 PKA1/RHFB 文献实现等同。",
        "密度依赖顶点及其变分导数保留在自洽粒子空穴场中，包括重排自能。总能量使用原能量泛函，不另加一份 rho*Sigma_R，以免重复计数。",
        "B=-E_with_microscopic_cm；S2n=E(Z,N-2)-E(Z,N)；S2p=E(Z-2,N)-E(Z,N)。",
        "失败、未计算与缺失女核均记为未知，绝不作为零能量或不束缚判据。",
        "正分离能只说明对应双核子发射通道关闭，不能代替单核子阈值、β稳定或寿命。",
        "", "## 双中子分离能变号区间", "",
        "下表为谐振子基筛查结果，需要与加大基空间的端点复算一起阅读。多个变号区间全部保留。",
        "", "| 元素 | 最后一个 S2n>0 点 | 下一个 S2n≤0 点 | S2n 前/后 (MeV) |", "|---|---|---|---:|"]
    for r in ncross:
        if r["fixed_value"] in TARGET_Z:
            lines.append(f"| {SYMBOLS[r['fixed_value']]} | {r['last_positive']} | {r['first_nonpositive']} | {r['last_positive_separation_mev']:.6f} / {r['first_nonpositive_separation_mev']:.6f} |")
    for r in nlimits:
        if r["fixed_value"] in TARGET_Z and not r["positive_to_nonpositive_crossings"]:
            lines.append(f"\n{SYMBOLS[r['fixed_value']]}：扫描至 {r['last_scanned']} 未包围正负变号，不能把扫描终点当滴线。")
    lines += ["", "## 典型偶偶晕核及边界核", "", "| 核素 | S2n / MeV | λn / MeV | rn / fm | 外围中子数 | 低l尾部比例 |", "|---|---:|---:|---:|---:|---:|"]
    def fmt(value):
        return f"{value:.5f}" if value is not None else "未知"
    for r in selected:
        lines.append(f"| {r['case']} | {fmt(r.get('S2n_mev'))} | {fmt(r.get('lambda_n_mev'))} | {fmt(r.get('rn_fm'))} | {fmt(r.get('neutrons_beyond_core_plus_2fm'))} | {fmt(r.get('low_l_fraction_of_neutron_tail'))} |")
    lines += ["", "外围半径定义为 max(5 fm, 质子 R90 + 2 fm)。低l指中子上分量轨道 l≤1。",
        "自动筛查要求 0<S2n<2 MeV、λn<0、外围中子数>0.1、外围低l比例>0.5。",
        "这些是公开记录的筛查阈值，不是晕核的普适定义；未满足不能据此排除晕核。",
        "谐振子基具有高斯渐近尾，不能可靠认证近阈值的连续谱和指数尾部。",
        "质子晕另用 0<S2p<2 MeV、lambda_p<0、超过中子 R90+2 fm（至少5 fm）的质子数>0.1、低l比例>0.5 筛查；同样不能作为晕核认证。",
        "¹¹Li、¹¹Be 等奇核需要阻塞处理，未作本程序不支持的伪计算。",
        "", "## 稳定带", "",
        "even_isobar_minima.json 给出同一 A 中已采样偶偶核的质量极小值。",
        "使用 E - 0.782347 Z MeV 作为原子质量偏移量，省去同一 A 的共同常数；忽略轻核电子结合能。",
        "同时标出相邻 Z±2 偶偶同量异位素是否均已计算。扫描边缘的质量极小值只作单侧限制。",
        "这不是 β 稳定核素表：奇奇中间核、单β衰变、α衰变与寿命都未计算。",
        "", "## 核验与局限", "",
        "逐点核验身份、两类场残差、平均粒子数、异常密度配对能迹、能量分解、正规化及终态 HFB 对易子。",
        "λ>0 的收敛点仍保留其数值解身份，并明确标出未局域化风险，不能称为束缚核。",
        "配对坍缩的闭壳极限中，化学势在壳隙内不唯一；正λ只是本次保守筛查的警示，不能单独证明物理不束缚，仍需占据能级、渐近尾部及发射阈值诊断。",
        "neutron_scan_limits/proton_scan_limits 保留覆盖范围、失败点和再入区间。",
        "当前没有做形变搜索；轻核团簇、近阈值连续谱及基空间误差可能改变分离能符号。",
        "", "## 数据文件", "",
        "nuclei.csv/json 为完整表；neutron_crossings/proton_crossings 为变号区间；",
        "even_isobar_minima 为偶偶稳定带指标；verification.json 记录接受检查和筛查阈值。"]
    if verification["failures"]:
        lines += ["", "## 未接受的点", ""] + [f"- {r['case']}: {r['reason']}" for r in verification["failures"]]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if make_plots:
        plots(output, rows, minima, reference)
    make_html(output, rows, minima, study["basis"])
    print(json.dumps(dict(total=len(rows), accepted=verification["accepted"], pending=verification["pending"],
                         failures=[v for v in verification["failures"] if v["reason"] != "not_completed"],
                         neutron_crossings=ncross), ensure_ascii=False, indent=2))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--supplement", type=Path, action="append", default=[])
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    summarize(args.study.resolve(), args.output.resolve(), allow_partial=args.allow_partial, make_plots=args.plot,
              supplements=args.supplement, reference_path=args.reference)


if __name__ == "__main__":
    main()
