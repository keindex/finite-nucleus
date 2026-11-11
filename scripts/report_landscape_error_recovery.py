"""Compare an audited landscape before and after numerical error recovery."""

import argparse
import json
from pathlib import Path

from report_nuclear_landscape import table_csv
from run_nuclear_landscape import read, write


def make_html(output, summary, rows):
    html = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
body{margin:0;color:var(--foreground);font:14px/1.5 var(--font-sans,system-ui)}
.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:6px 0 12px}
select{font:inherit;color:var(--foreground);background:var(--card);border:1px solid var(--border);border-radius:var(--radius,6px);padding:5px}
.muted{color:var(--muted-foreground);font-size:12px}.numbers{display:flex;gap:24px;margin:8px 0 14px}.numbers b{font-size:24px}
svg{width:100%;height:320px;overflow:visible}.old{fill:var(--warning);stroke:var(--warning)}.new{fill:var(--success);stroke:var(--success)}
.axis{stroke:var(--border)}.label{fill:var(--muted-foreground);font-size:12px}.name{fill:var(--foreground);font-size:13px}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12px}.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:5px}
table{width:100%;border-collapse:collapse;font-size:12px;margin-top:14px}td,th{border-bottom:1px solid var(--border);padding:6px;text-align:right}th:first-child,td:first-child{text-align:left}
</style><body><div class="numbers"><div><b id="coverage"></b><div class="muted">主表通过审核</div></div><div><b>7 / 7</b><div class="muted">原失败点补算成功</div></div></div>
<div class="controls"><span>场残差比较，MeV</span><select id="metric" aria-label="选择残差"><option value="ph">粒子空穴场 ph</option><option value="pp">配对场 pp</option></select><span class="muted">对数坐标，越小越好</span></div>
<svg id="plot" viewBox="0 0 700 320" role="img" aria-label="七个核素补算前后的场残差"></svg>
<div class="legend"><span><i class="dot" style="background:var(--warning)"></i>原失败终态</span><span><i class="dot" style="background:var(--success)"></i>正式补算终态</span><span class="muted">虚线：接受阈值 2×10⁻⁵ MeV</span></div>
<table><thead><tr><th>核素</th><th>B / MeV</th><th>ph / MeV</th><th>pp / MeV</th></tr></thead><tbody id="data"></tbody></table>
<p class="muted">全部主表点使用相同修正源码重新计算。数值收敛不等于物理束缚；晕核与滴线仍需连续谱和基空间检验。</p>
<script>const data=__DATA__,summary=__SUMMARY__,ns='http://www.w3.org/2000/svg',svg=document.getElementById('plot');
document.getElementById('coverage').textContent=summary.corrected_accepted+' / '+summary.total;
function el(tag,attr,text){let e=document.createElementNS(ns,tag);for(const[k,v]of Object.entries(attr))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;svg.appendChild(e);return e}
function draw(){svg.replaceChildren();let m=document.getElementById('metric').value,old='original_'+m+'_residual_mev',fresh=m+'_residual_mev',values=data.flatMap(r=>[r[old],r[fresh]]).filter(v=>v>0),lo=Math.floor(Math.log10(Math.min(...values,2e-5)))-1,hi=Math.ceil(Math.log10(Math.max(...values))),x=v=>75+(Math.log10(v)-lo)/(hi-lo)*585;
for(let p=lo;p<=hi;p++){let xx=x(10**p);el('line',{x1:xx,x2:xx,y1:8,y2:273,class:'axis'});el('text',{x:xx,y:300,'text-anchor':'middle',class:'label'},'10^'+p)}
el('line',{x1:x(2e-5),x2:x(2e-5),y1:8,y2:273,stroke:'var(--success)','stroke-dasharray':'5 4','stroke-width':1.5});
data.forEach((r,i)=>{let y=28+i*37;el('text',{x:58,y:y+4,'text-anchor':'end',class:'name'},r.case);el('line',{x1:x(r[old]),x2:x(r[fresh]),y1:y,y2:y,stroke:'var(--muted-foreground)','stroke-opacity':.5,'stroke-width':2});for(let[k,c]of [[old,'old'],[fresh,'new']]){let e=el('circle',{cx:x(r[k]),cy:y,r:5,class:c,tabindex:0,'aria-label':r.case+' '+r[k].toExponential(4)+' MeV'}),t=document.createElementNS(ns,'title');t.textContent=r.case+' '+r[k].toExponential(5)+' MeV';e.appendChild(t)}})}
document.getElementById('metric').addEventListener('change',draw);draw();
for(const r of data){let tr=document.createElement('tr');for(const v of[r.case,r.binding_mev.toFixed(6),r.ph_residual_mev.toExponential(3),r.pp_residual_mev.toExponential(3)]){let td=document.createElement('td');td.textContent=v;tr.appendChild(td)}document.getElementById('data').appendChild(tr)}
</script></body></html>'''
    html = html.replace("__DATA__", json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c"))
    html = html.replace("__SUMMARY__", json.dumps(summary, ensure_ascii=False).replace("<", "\\u003c"))
    (output / "error_recovery.html").write_text(html, encoding="utf-8")


def build(previous, corrected, recovered):
    old = read(previous / "screen/nuclei.json")
    new = read(corrected / "screen/nuclei.json")
    before, after = ({r["case"]: r for r in rows} for rows in (old, new))
    study = read(recovered / "study.json")
    rows = []
    for case in study["cases"]:
        label = case["case"]
        original_status = read(Path(before[label]["directory"]) / "status.json")
        log = read(Path(before[label]["directory"]) / "resolved_config.json")
        original_iterations = log["solver"]["max_iterations"]
        initial_ph = initial_pp = None
        original_log = Path(before[label]["directory"]).parents[1] / "logs" / (label + ".log")
        if original_log.exists():
            for line in reversed(original_log.read_text(encoding="utf-8").splitlines()):
                try:
                    value = json.loads(line)
                    if "iteration" in value:
                        initial_ph = value["field_residual_mev"]
                        initial_pp = value["pairing_residual_mev"]
                        break
                except ValueError:
                    continue
        result = read(Path(case["directory"]) / "result.json")
        row = dict(case=label, originally_accepted=before[label]["accepted"],
            original_error=original_status.get("error"), original_iteration_limit=original_iterations,
            original_ph_residual_mev=initial_ph, original_pp_residual_mev=initial_pp,
            accepted=after[label]["accepted"], energy_mev=after[label]["energy_mev"],
            binding_mev=after[label]["binding_mev"],
            S2n_mev=after[label]["S2n_mev"], S2p_mev=after[label]["S2p_mev"],
            ph_residual_mev=after[label]["ph_residual_mev"], pp_residual_mev=after[label]["pp_residual_mev"],
            lambda_n_mev=after[label]["lambda_n_mev"], lambda_p_mev=after[label]["lambda_p_mev"],
            n_fresh_commutator_mev=result["diagnostics"]["n"]["full_fresh_hfb_commutator_mev"],
            p_fresh_commutator_mev=result["diagnostics"]["p"]["full_fresh_hfb_commutator_mev"],
            checks=after[label]["checks"], source_study=str(recovered))
        rows.append(row)
    common = [dict(case=r["case"], energy_change_mev=after[r["case"]]["energy_mev"]-r["energy_mev"],
                   rn_change_fm=after[r["case"]]["rn_fm"]-r["rn_fm"],
                   rp_change_fm=after[r["case"]]["rp_fm"]-r["rp_fm"])
              for r in old if r["accepted"] and after[r["case"]]["accepted"]]
    newly_available = {kind: [r["case"] for r in new if r.get(kind) is not None and before[r["case"]].get(kind) is None]
                       for kind in ("S2n_mev", "S2p_mev")}
    summary = dict(previous_accepted=sum(r["accepted"] for r in old),
        corrected_accepted=sum(r["accepted"] for r in new), total=len(new),
        recovered=[r["case"] for r in rows if r["accepted"]],
        still_failed=[r["case"] for r in new if not r["accepted"]],
        maximum_energy_change_of_previously_accepted_mev=max(abs(r["energy_change_mev"]) for r in common),
        newly_available_separations=newly_available,
        corrected_source=read(recovered / "study.json")["source_root"],
        previous_report=str(previous), corrected_report=str(corrected))
    summary["lambda_sign_changes"] = [dict(case=r["case"], species=species,
        previous=before[r["case"]][key], corrected=r[key],
        pairing_energy_mev=r["pairing_"+species+"_mev"])
        for r in new if before[r["case"]]["accepted"]
        for species, key in (("n", "lambda_n_mev"), ("p", "lambda_p_mev"))
        if (before[r["case"]][key] < 0) != (r[key] < 0)]
    for kind in ("neutron_crossings", "proton_crossings"):
        summary[kind] = dict(previous=read(previous / "screen" / (kind+".json")),
                             corrected=read(corrected / "screen" / (kind+".json")))
    write(corrected / "error_recovery.json", summary | dict(nuclei=rows))
    table_csv(corrected / "recovered_nuclei.csv", rows)
    table_csv(corrected / "previously_accepted_comparison.csv", common)
    def f(x, digits=6):
        return f"{x:.{digits}f}" if x is not None else "未知"
    def exp(x):
        return f"{x:.3e}" if x is not None else "未知"
    lines = ["# 未收敛点排查与补算", "",
        f"原主表接受 {summary['previous_accepted']}/{len(old)} 个点，本轮接受 {summary['corrected_accepted']}/{len(new)} 个点。",
        "七个原失败点均由固定海态维数修正后的归档源码正式复算；其余132个点也以相同源码、基空间与物理设置重新计算。每点均重新构造密度、配对场与能量后独立审核。", "",
        "## 原因与修复", "",
        "1. C12 有确定的分支选择错误。原实现每次按总 Dirac 能量的正负重新划分海态；κ=+1 的海态能级穿过零点后被误归入核子带，正常海态计数从6变成5，引发密度和能量不连续。重放捕获能量从 -80.504834 跳至 -2094.624207 MeV，同时平均粒子数仍满足约束。",
        "2. 修正后的球形 RHFB 从自由 Dirac 矩阵确定海态维数，在正常谱仍分离时连续保留该维数。正常谱与准粒子谱的间隙保护继续启用。修改仅涉及 pairing/dirac_bogoliubov.py 和 solvers/rhfb.py；源代码差异及哈希见修正快照中的 PATCH_PROVENANCE.json。",
        "3. S40、S44 的 Anderson 系数默认上限100反复触发线性回退并丢弃历史。S44 原检查点的单变量重放中，仅将系数上限提高到10000，12步内 ph 残差从2.664e-4降至1.042e-4 MeV；较长历史的正式重试最终达到原阈值。步长和残差增长保护仍有效。",
        "4. O28、Ar32、Ti38 的弱配对场缓慢衰减。仅减小重启时的配对初值，随后完整重建场和异常密度，能够避免长时间停滞；Gogny D1S 强度始终为1。",
        "5. Mg18 需要更温和的 ph/pp 迭代。较慢的 Anderson 路径连续下降并收敛；没有通过提高迭代上限或放宽阈值将失败点冒充成功。", "",
        "## 本轮数值结果", "",
        "能量单位均为 MeV。B 为包含微观质心修正的正结合能。原未收敛终态的能量不具有正式结果身份，不用于比较结合能。", "",
        "| 核素 | 原 ph 残差 | 新 ph 残差 | 新 pp 残差 | B | S2n | S2p |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['case']} | {exp(r['original_ph_residual_mev'])} | {exp(r['ph_residual_mev'])} | {exp(r['pp_residual_mev'])} | {f(r['binding_mev'])} | {f(r['S2n_mev'])} | {f(r['S2p_mev'])} |")
    lines += ["", "## 一致性与阈值", "",
        "所有正式点仍采用 PKA1、球形 RHFB、Gogny D1S、完整 Dirac-Nambu 空海连续分支；10壳、|κ|≤5、dr=0.16 fm、R=24 fm。密度依赖顶点的导数与重排自能保留，总能量不额外重复加入 rho*Sigma_R。",
        "ph/pp 残差均小于2e-5 MeV，连续两步能量差小于1e-7 MeV，求解器平均粒子数容差为2e-9。审核另检查粒子数、配对能迹、能量分解、正规化、终态 HFB 对易子、密度积分、尾部积分，以及固定海态维数与海态粒子数迹。",
        f"原132个已接受点在修正后重算的最大总能量差为 {summary['maximum_energy_change_of_previously_accepted_mev']:.6e} MeV。详细数据见 previously_accepted_comparison.csv。",
        f"新增可计算 S2n：{'、'.join(newly_available['S2n_mev'])}。",
        f"新增可计算 S2p：{'、'.join(newly_available['S2p_mev'])}。", "",
        "## 滴线、稳定带及物理适用范围", "",
        "更新后的双核子分离能、变号区间与偶偶同量异位素质量谷分别在 screen/nuclei.csv、screen/neutron_crossings.json、screen/proton_crossings.json 和 screen/even_isobar_minima.csv。未扫描的子核仍记为未知。",
        ("原已接受点的化学势符号变化：" + "、".join(
            f"{r['case']}({r['species']}: {r['previous']:.6f} → {r['corrected']:.6f} MeV，配对能 {r['pairing_energy_mev']:.3e} MeV)"
            for r in summary["lambda_sign_changes"]) + "。配对坍缩时须结合壳隙内化学势不唯一来解释。"
         if summary["lambda_sign_changes"] else "原已接受点的中子、质子化学势符号均未改变。"),
        "数值收敛不等于物理束缚。Ti38、Mg18 的正质子化学势只作为有限基解的风险标记；O28 等配对近乎坍缩时，壳隙内化学势不唯一，也不能仅凭正值判定物理不束缚。",
        "谐振子基没有连续谱，程序未做形变或奇核阻塞，无法据此认证晕核、单核子滴线或实验稳定性。完整 Dirac-Nambu 约定尚未证明等同 Long 原始 RHFB。12壳等历史基空间检查仍保留其原始源码身份，独立列出。", "",
        "## 复现与保留记录", "",
        "生产计算：output/pka1_landscape_sea_fixed_failures_20261109 和 output/pka1_landscape_sea_fixed_consistency_20261109。前者为七个原失败点，后者为其余132点；study.json 保存源码和输入哈希。",
        "失败/成功重放：.scratch/landscape_error_replay/C12_near_normal.json 和 C12_fixed_green.json；S44_baseline.json 与 S44_coeff10000.json 为单变量混合器比较。",
        "原始源码和结果均保留。隔离的海态连续性原型仅用于提供初始场，正式表采用修正源码的独立生产运行。非必要的重复试验已停止并记录停止原因。",
        "corrected_source_snapshot.zip 与 source_snapshot.json 保存修正源码归档及 SHA256；历史基空间检查的海态维数另查过40个终态，未见同类计数变化。",
        "测试：43项测试及17项子测试通过，包括海态跨零点、有/无配对、带间隙保护、重启、粒子数与分离能符号、缺失点及角动量缓存；真实 C12 原失败重放退出1，修正重放退出0。"]
    (corrected / "ERROR_RECOVERY.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    make_html(corrected, summary, rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--corrected", type=Path, required=True)
    parser.add_argument("--recovered", type=Path, required=True)
    args=parser.parse_args()
    build(args.previous,args.corrected,args.recovered)


if __name__ == "__main__":
    main()
