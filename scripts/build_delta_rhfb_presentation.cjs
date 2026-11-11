/* Build an editable, data-driven scientific presentation from accepted RHFB artifacts. */
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const ROOT = path.resolve(__dirname, '..');
const pptxgen = require(path.join(ROOT, '.scratch/pptx-builder/node_modules/pptxgenjs'));
const draft = process.argv.includes('--draft');
const read = p => JSON.parse(fs.readFileSync(path.join(ROOT, p), 'utf8').replace(/^\uFEFF/, ''));
const sha = p => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const main = read('validation/li2026_finite/summary.json');
const comparisons = read('validation/li2026_finite/experiment_comparisons.json');
const sep = read('validation/li2026_separation/separation_energies.json');
const study = read('validation/li2026_separation/study.json');
const verification = read('validation/li2026_separation/verification.json');
const refs = read('validation/li2026_separation/experimental_references.json');
const finiteRefs = read('references/finite_nucleus_experiment.json');
const endpointNotes = read('validation/li2026_separation/endpoint_notes.json');
const bibliographyFile = fs.existsSync(path.join(ROOT,'.scratch/presentation_sources/bibliography.json'))
  ? '.scratch/presentation_sources/bibliography.json' : 'presentations/rhfb_delta/bibliography.json';
const bibliography = read(bibliographyFile);
const accepted = sep.filter(r => r.success).length;
if (main.length !== 32 || !main.every(r => r.success)) throw new Error('All 32 parent RHFB cases are required');
if (!draft && (accepted !== 64 || !verification.production_complete)) throw new Error('Final deck requires 64 accepted separations and completed production verification');
for (const r of sep) {
  if (r.success && (r.method !== 'RHFB' || Math.abs(r.separation_mev - r.parent_binding_mev + r.daughter_binding_mev) > 1e-10)) throw new Error('Invalid RHFB total-binding difference');
  if (!r.success && r.separation_mev !== null) throw new Error('Unaccepted separation must remain null');
}
const out = path.join(ROOT, draft ? '.scratch/rhfb_delta_presentation_draft' : 'presentations/rhfb_delta');
fs.mkdirSync(out, {recursive:true});
const models = study.models, nuclei = study.parent_nuclei;
const M = Object.fromEntries(main.map(r => [r.case,r]));
const modelName = m => m.replace('-DELTA',' + δ');
const nucName = {O16:'¹⁶O',Ca48:'⁴⁸Ca',Sn120:'¹²⁰Sn',Pb208:'²⁰⁸Pb'};
const rms = a => Math.sqrt(a.reduce((s,x)=>s+x*x,0)/a.length);
const metrics = {};
for (const model of models) {
  const c = comparisons.filter(r=>r.model===model);
  metrics[model] = {};
  for (const field of ['binding_per_nucleon_mev','charge_radius_fm','neutron_skin_fm']) {
    const a=c.map(r=>r['residual_'+field]).filter(v=>v!==null);
    metrics[model][field] = {rms:rms(a),n:a.length};
  }
  for (const obs of ['S2n','S2p']) {
    const a=sep.filter(r=>r.model===model&&r.observable===obs&&r.success).map(r=>r.theory_minus_experiment_mev);
    metrics[model][obs]={rms:a.length===4?rms(a):null,n:a.length};
  }
}
const pptx = new pptxgen();
pptx.layout='LAYOUT_WIDE';
pptx.author=''; pptx.subject='Spherical RHFB finite nuclei with isovector scalar delta mesons';
pptx.title='含 δ 介子的有限核 RHFB 计算与实验比较';
pptx.company=''; pptx.lang='zh-CN';
pptx.theme={headFontFace:'Microsoft YaHei',bodyFontFace:'Microsoft YaHei',lang:'zh-CN'};
const C={navy:'18263D',ink:'223047',muted:'526177',paper:'F7F9FC',white:'FFFFFF',purple:'6541A4',green:'23776C',line:'DCE3ED',soft:'EDF1F7',gold:'BD8522'};
const W=13.333333,H=7.5,slides=[],notes=[];
const fmt=(v,n=4)=>v===null?'待验收':Number(v).toFixed(n);
function text(s,t,x,y,w,h,size=23,color=C.ink,extra={}) {
  s.addText(String(t),{x,y,w,h,fontFace:'Microsoft YaHei',fontSize:size,color,margin:0,breakLine:false,vertAlign:'mid',...extra});
}
function shape(s,type,x,y,w,h,color,extra={}) {s.addShape(type,{x,y,w,h,fill:{color},line:{color},...extra});}
function card(s,title,body,x,y,w,h,accent=C.purple) {
  shape(s,pptx.ShapeType.roundRect,x,y,w,h,C.white,{radius:0.12,line:{color:C.line,width:0.8}});
  shape(s,pptx.ShapeType.rect,x+.18,y+.24,.05,.37,accent);
  text(s,title,x+.38,y+.22,w-.58,.50,24,accent,{bold:true});
  text(s,body,x+.30,y+.95,w-.60,h-1.12,22,C.ink,{valign:'top',paraSpaceAfterPt:12,breakLine:false});
}
function slide(title,section,source,note='') {
  const s=pptx.addSlide(); s.background={color:C.paper};
  shape(s,pptx.ShapeType.rect,0,0,W,.12,C.navy);
  text(s,section,.55,.30,11,.25,12,C.purple,{bold:true,charSpacing:1.4});
  text(s,title,.55,.77,12.2,.62,30,C.navy,{bold:true});
  shape(s,pptx.ShapeType.line,.55,6.98,12.2,0,C.line,{line:{color:C.line,width:1}});
  text(s,source,.58,7.10,11.9,.20,10,C.muted);
  text(s,String(slides.length+1).padStart(2,'0'),12.50,7.08,.35,.23,10,C.muted,{align:'right'});
  if(draft) text(s,`计算验收中：${accepted}/64` ,10.12,.30,2.6,.26,11,C.gold,{align:'right'});
  slides.push({title,section,source}); notes.push(note||title); s.addNotes(`${note||title}\n\n来源：${source}`);
  return s;
}
function image(s,rel,x,y,w,h,alt) {
  const file=path.join(ROOT,rel),b=fs.readFileSync(file);
  const iw=b.readUInt32BE(16),ih=b.readUInt32BE(20),scale=Math.min(w/iw,h/ih);
  s.addImage({path:file,x:x+(w-iw*scale)/2,y:y+(h-ih*scale)/2,w:iw*scale,h:ih*scale,altText:alt});
}
function table(s,rows,x,y,w,h,widths,size=18) {
  const styled=rows.map((r,i)=>r.map(t=>({text:String(t),options:{bold:i===0,color:i===0?C.white:C.ink,fill:i===0?C.navy:(i%2?C.white:C.soft)}})));
  s.addTable(styled,{x,y,w,h,colW:widths,fontFace:'Microsoft YaHei',fontSize:size,color:C.ink,
    margin:.08,border:{type:'solid',color:C.line,pt:.6},rowH:.40,autoPage:false,breakLine:false,
    align:'center',valign:'mid',bold:false});
}
function plotSlide(title,file,callout,source,note) {
  const s=slide(title,'实验比较',source,note);
  card(s,'读图要点',callout,.55,1.65,3.05,4.75);
  image(s,file,3.85,1.47,8.95,5.20,title+'；原始计算图按原比例完整嵌入，未重绘数据点');
  return s;
}
const localPaper='Li et al., arXiv:2608.13902v1；用户提供的论文版本';
let s=slide('含 δ 介子的有限核 RHFB 计算','研究汇报',localPaper+'；本项目验收数据，2026-11-02',
  '本报告从用户提供的 DDRHF 核物质参数出发，在球形 RHFB 中研究有限核，并与 PKO/PKA 及固定选取的实验评估基准比较。原论文没有给出有限核结果，本工作属于探索性外推。没有提供报告人或单位，因此不填写。');
shape(s,pptx.ShapeType.rect,0,1.62,W,4.95,C.navy);
text(s,'从相互作用到实验可观测量',.75,2.05,11.9,.80,39,C.white,{bold:true});
text(s,'自洽 RHFB  →  总结合能与密度  →  双核子分离能  →  实验比较',.78,3.23,11.8,1.10,25,C.white);
text(s,'8 套相互作用  ·  4 个母核  ·  Gogny D1S 配对',.78,5.10,11.8,.50,23,'C9D8EF');

s=slide('研究设计：把核物质参数外推到有限核','问题与证据链',localPaper,
  '比较 RHF-NK1、RHF-NK1-DELTA、RHF-NK2、RHF-NK2-DELTA、PKO1、PKO2、PKO3、PKA1。原论文仅考察无限核物质及中子星，本研究没有用有限核实验重新拟合参数。每套相互作用计算四个母核，并补算两个相邻偶偶核得到双中子和双质子分离能。');
card(s,'论文输入','RHF-NK1 / NK2\n及两套含 δ 的重拟合参数',.55,1.85,3.85,3.5);
card(s,'有限核计算','¹⁶O、⁴⁸Ca、¹²⁰Sn、²⁰⁸Pb\n32 个母核 + 64 个邻核算例',4.74,1.85,3.85,3.5,C.green);
card(s,'外部检验','PKO1 / PKO2 / PKO3 / PKA1\n质量、半径、中子皮与分离能',8.93,1.85,3.85,3.5);
text(s,'核心问题：含 δ 的整套重拟合，能否同时改善多种有限核观测量？',.65,5.90,12,.55,25,C.navy,{bold:true});

s=slide('求解方法是 RHFB：同时保留交换场和配对场','理论框架','Long et al., Phys. Rev. C 81, 024308 (2010)；src/finite_nucleus/pairing/dirac_bogoliubov.py',
  '方程严格采用本程序实时间反演约化基的符号约定：HFB 矩阵为 [[h-lambda,Delta],[Delta,-h+lambda]]。h 和 lambda 使用程序一致的能量零点。h 含 Dirac 单粒子项、Hartree、非局域 Fock 及密度依赖重排项。Delta 由 Gogny D1S 与反常密度自洽产生。RHF-NK 是相互作用名，不是此次求解器的名称。闭壳层配对自然塌缩后仍属于同一 RHFB 计算。');
card(s,'正规场 h','Dirac 单粒子项\nHartree + 非局域 Fock\n密度依赖重排项',.55,1.68,3.5,3.60);
shape(s,pptx.ShapeType.roundRect,4.37,1.68,8.4,3.60,C.white,{line:{color:C.line}});
text(s,'[ h − λ       Δ ] [ Uμ ]       [ Uμ ]\n[   Δ     −h + λ ] [ Vμ ] = Eμ [ Vμ ]',4.68,2.15,7.7,1.85,31,C.navy,{fontFace:'Cambria Math'});
text(s,'实时间反演约化基；能量零点与原始输出一致',4.75,4.48,7.4,.40,17,C.muted);
text(s,'RHF-NK 是相互作用名称；本次全部有限核采用 RHFB + 自洽 Gogny D1S。',.65,5.75,12,.65,24,C.purple,{bold:true});

s=slide('δ 通道：同位旋矢量、洛伦兹标量介子','理论框架',localPaper+'，Eq. (1)-(4)；interactions/delta_channel.py',
  'delta 是同位旋矢量、Lorentz 标量介子，不是 Delta(1232) 重子。相互作用项为 -g_delta bar(psi) tau dot delta psi。程序保留 delta 的 Hartree 和 Fock 能量分项。论文采用 sigma/omega 有理型密度依赖和 rho/pi 指数型密度依赖，所选 delta 重拟合为常数耦合。两对参数还同时改变其他顶点，因此差值是整套重拟合效应。');
image(s,'presentations/rhfb_delta/assets/delta_lagrangian.png',.80,1.70,11.8,1.0,'L_delta,int = -g_delta psi_bar tau dot delta psi');
card(s,'标量同位旋通道','改变质子与中子的标量自能\nHartree 与 Fock 分项均保留',.65,3.02,5.8,2.45);
card(s,'常数 δ 耦合','所选含 δ 参数组取 aδ = 0\n其余顶点也经过重新拟合',6.85,3.02,5.8,2.45,C.green);
text(s,'成对差值应解释为“整套参数重拟合差异”，不能归为孤立的 δ 开关效应。',.70,5.92,12,.65,23,C.navy,{bold:true});

s=slide('原论文到有限核：显式记录输入选择','输入与边界',localPaper+'；docs/DELTA_MESON_PAPER.md；validation/li2026_matter/REPORT.md',
  'sigma 和 omega 幅度按 Eq.(2) 使用 rho0 参考密度。原文表头与正文有歧义，本程序没有自动归一化印刷的有理密度函数。低阶核物质检查支持 rho0 解释，但并不取代作者确认。原文未给出的核子及部分介子质量明确借用仓库约定。rho-tensor 和 pion 短程接触项沿用有限核程序的减除约定。');
card(s,'幅度参考密度','按 Eq. (2) 采用 ρ₀ 解释\n不暗中重新归一化印刷函数',.55,1.80,3.90,3.65);
card(s,'补充质量 / MeV','M=938.9，mω=783\nmρ=769，mπ=138\nmδ=980',4.72,1.80,3.90,3.65,C.green);
card(s,'接触项约定','ρ-T 与 π 的短程项减除\n模型身份及完整参数可追溯',8.88,1.80,3.90,3.65);
text(s,'这些补充假设属于本次实现；有限核结果是外推，不是原论文有限核结果的复现。',.65,5.91,12,.65,23,C.navy,{bold:true});

s=slide('配对与总能量：分离能必须来自两端自洽解','理论到可观测量','Long et al. (2010)；Berger et al., Comput. Phys. Commun. 63, 365 (1991)；程序能量约定',
  'Gogny D1S 有限程配对在两种粒子中自洽求解；配对强度为 1，不用实验奇偶质量差替换平均配对隙。E_with_cm = E_particle_hole + E_pair,n + E_pair,p + E_cm,microscopic。正值总结合能 B=-E_with_cm。闭壳层可以配对自然塌缩，不切换成其他计算框架。');
card(s,'自洽配对','有限程 Gogny D1S\nΔ 与反常密度迭代更新\n配对强度保持为 1',.55,1.80,4.0,3.85);
image(s,'presentations/rhfb_delta/assets/energy_total.png',4.75,2.05,8.1,1.0,'E = E_ph + E_pair,n + E_pair,p + E_CM');
image(s,'presentations/rhfb_delta/assets/binding_total.png',4.75,3.40,8.1,1.0,'B(Z,N) = -E_with_microscopic_cm(Z,N)');
text(s,'总结合能；含微观质心修正。',5.02,4.76,7.4,.55,23,C.muted);

s=slide('统一数值设置：核素内横向可比','数值方案','validation/li2026_separation/study.json；checks.json；完整 resolved_config.json',
  '每个邻核继承相应母核的壳层数、kappa_max、径向网格、盒半径及配对、容限；保留原程序依赖质量数的振子长度处方，所以不声称不同质量数具有逐项相同的基函数。全部保留完整 Dirac-Nambu 无海分支及 Fock scale=1。数值重启只调整文档列出的 Anderson 迭代控制，不改变固定点物理或阈值。');
table(s,[['母核','HO 壳层','κ_max','盒半径 / fm','步长 / fm'],['¹⁶O','12','4','16','0.1'],['⁴⁸Ca','14','5','18','0.1'],['¹²⁰Sn','14','7','20','0.1'],['²⁰⁸Pb','16','8','22','0.1']],.70,1.75,11.9,2.75,[2.3,2.3,2.3,2.5,2.5],21);
text(s,'ph / pp 残差阈值：10⁻⁵ MeV      粒子数容限：2×10⁻⁹',.80,5.02,11.8,.55,25,C.navy,{bold:true});
text(s,'邻核沿用质量数依赖的振子基处方；重启记录明确列出，不放宽验收。',.80,5.98,11.8,.50,21,C.muted);

s=slide('¹²⁰Sn 开壳层：配对由 RHFB 自洽决定','配对结果','validation/li2026_finite/summary.json；signed uv 加权平均配对隙；单位 MeV',
  '八套相互作用的 Sn120 均由 RHFB 求解，中子配对均非零。表中平均配对隙按程序的 signed uv 权重定义，配对能保留原符号。RHF-NK2 在 Z=50 仍预测非零质子配对，说明相互作用导致的壳结构可能不同，不能假定所有相互作用的质子配对都塌缩。其他模型的小质子配对能按数值原值列为科学记数法，不用任意阈值置零。这些平均配对隙未直接与实验奇偶质量差等同。');
const pairRows=[['相互作用','平均 Δ_n','平均 Δ_p','E_pair,n','E_pair,p']];
for(const model of models) {
  const r=M[model+'_Sn120'];
  pairRows.push([modelName(model),fmt(r.neutron_pairing_gap_mev,3),Math.abs(r.proton_pairing_gap_mev)<1e-3?r.proton_pairing_gap_mev.toExponential(1):fmt(r.proton_pairing_gap_mev,3),fmt(r.neutron_pairing_energy_mev,3),Math.abs(r.proton_pairing_energy_mev)<1e-3?r.proton_pairing_energy_mev.toExponential(1):fmt(r.proton_pairing_energy_mev,3)]);
}
table(s,pairRows,.65,1.70,12.0,4.45,[3.6,2.1,2.1,2.1,2.1],18);
text(s,'RHF-NK2 的 ¹²⁰Sn 质子配对非零；配对塌缩与否由各自自洽解决定。',.75,6.40,11.9,.40,20,C.purple,{bold:true});

s=slide('双核子分离能：保持核素、相互作用和能量口径一致','可观测量定义','AME2020；scripts/run_two_nucleon_separation.py；正值总结合能 B',
  'S2n(Z,N)=B(Z,N)-B(Z,N-2)，S2p(Z,N)=B(Z,N)-B(Z-2,N)。不能用 B/A 的差、-2 lambda 或平均配对隙代替。相邻核均为独立的自洽 RHFB 解，两端都通过验收后才公布分离能。表中给出每个母核对应的两个邻核。');
image(s,'presentations/rhfb_delta/assets/s2n_definition.png',.80,1.55,11.8,.95,'S2n(Z,N) = B(Z,N) - B(Z,N-2)');
image(s,'presentations/rhfb_delta/assets/s2p_definition.png',.80,2.43,11.8,.95,'S2p(Z,N) = B(Z,N) - B(Z-2,N)');
table(s,[['母核','S₂n 所需邻核','S₂p 所需邻核'],['¹⁶O','¹⁴O','¹⁴C'],['⁴⁸Ca','⁴⁶Ca','⁴⁶Ar'],['¹²⁰Sn','¹¹⁸Sn','¹¹⁸Cd'],['²⁰⁸Pb','²⁰⁶Pb','²⁰⁶Hg']],1.15,3.50,11.0,2.65,[3.6,3.7,3.7],21);

s=slide('实验比较采用五类可观测量','实验与评估基准','AME2020；Angeli & Marinova (2013)；CREX (2022)；PREX (2021)；Hashimoto et al. (2015)',
  '质量与分离能采用 AME2020 评估，而不是直接量热测量。S2n/S2p 和误差直接取 rct1.mas20，不将两端质量误差假设独立。电荷半径采用 Angeli-Marinova 2013 已发表评估。Ca48 皮来自 CREX，实验和模型误差分列。Sn120 为电偶极极化率与 EDF 相关性提取，具有模型依赖。Pb208 使用 PREX-I 与 PREX-II 联合提取。O16 不填造中子皮实验值。');
table(s,[['观测量','固定选取的基准','误差与解释'],['B/A、S₂n、S₂p','AME2020','保留表列评估误差'],['电荷半径 R_ch','Angeli-Marinova 2013','已发表 rms 半径评估'],['⁴⁸Ca 中子皮','CREX 2022','实验 ±0.026；模型 ±0.024 fm'],['¹²⁰Sn 中子皮','Hashimoto et al. 2015','α_D + EDF 相关性提取'],['²⁰⁸Pb 中子皮','PREX 2021','PREX-I + PREX-II 联合提取']],.65,1.80,12.05,3.98,[3.25,4.35,4.45],18);
text(s,'不补造 O16 中子皮实验值；不制造理论误差、分布或综合 χ²。',.75,6.17,11.9,.45,22,C.purple,{bold:true});

s=slide('实验数值：结合能、电荷半径与中子皮','固定比较基准','AME2020；Angeli-Marinova 2013；CREX 2022；Hashimoto 2015；PREX 2021',
  '此页直接读取带来源和误差定义的实验参考 JSON。B/A 单位 MeV，两个半径单位 fm。Ca48 的 0.026 为实验误差，另有 0.024 模型误差，两者分别列出。Sn120 中子皮来自 alpha_D 与 EDF 相关性提取。Pb208 为 PREX-I 与 PREX-II 联合提取。O16 不填中子皮实验值。');
const expRows=[['核素','B/A / MeV','R_ch / fm','ΔR_np / fm']];
for(const n of nuclei) {
  const r=finiteRefs.nuclei[n],b=r.binding_per_nucleon_mev,ch=r.charge_radius_fm,skin=r.neutron_skin_fm;
  const sk=skin===null?'未选取实验基准':`${fmt(skin.value,3)} ± ${fmt(skin.uncertainty,3)}${skin.additional_model_uncertainty?' (exp)\n± '+fmt(skin.additional_model_uncertainty,3)+' (model)':''}`;
  expRows.push([nucName[n],`${fmt(b.value,7)}\n± ${b.uncertainty.toExponential(1)}`,`${fmt(ch.value,4)}\n± ${fmt(ch.uncertainty,4)}`,sk]);
}
table(s,expRows,.65,1.80,12.0,3.80,[1.6,3.4,3.1,3.9],20);
text(s,'¹²⁰Sn 皮厚具有提取模型依赖；⁴⁸Ca 的实验与模型误差分别保留。',.75,6.10,11.9,.55,22,C.muted);

s=slide('实验数值：双核子分离能及 AME 表列误差','固定比较基准','AME2020 rct1.mas20；直接采用表列 S(2n)、S(2p) 及其评估误差',
  '分离能实验参考直接读取原始 AME2020 反应能表中的线性质量组合及评估误差，单位从 keV 精确换算为 MeV。此处显示的位数便于核对来源，不代表理论误差已达到相同量级。没有假设两端质量误差独立后重新传播。所有选取条目均无 AME 的外推标记。');
const expSep=[['核素','S₂n / MeV','S₂p / MeV']];
for(const n of nuclei) expSep.push([nucName[n],...['S2n','S2p'].map(k=>`${fmt(refs.nuclei[n][k].value,7)}\n± ${fmt(refs.nuclei[n][k].uncertainty,7)}`)]);
table(s,expSep,.85,1.80,11.6,3.90,[2.0,4.8,4.8],23);
text(s,'评估质量差及其误差；未自行合并端点误差，未给理论结果附加虚构误差。',.80,6.15,11.7,.50,22,C.muted);

s=slide('验收先于差分：数值收敛与物理结论分开','质量控制','checks.json；verification.json；numerical_retries.json；endpoint_notes.json',
  `当前验收 ${accepted}/64。实际 raw mode 必须为 rhfb；检查 ph/pp、粒子数、密度积分、能量分解、正规基归一和适用的 HFB 幂等性及新鲜场对易子。软件测试与生产数值验收是两层不同证据。数值重启原过程保留，不按实验接近程度挑选解。`);
card(s,'原始方法标识','mode = rhfb\nFock scale = 1\nGogny D1S 自洽配对',.55,1.80,3.90,3.85);
card(s,'两端独立验收',`${draft?accepted:64} / 64 分离能\n粒子数与密度积分\nph / pp 与 HFB 诊断`,4.72,1.80,3.90,3.85,C.green);
card(s,'记录与复核','原输入、原尝试与结果哈希\n数值重启及检查点来源\n验收阈值始终保持不变',8.88,1.80,3.90,3.85);
text(s,`软件验证：${verification.tests_passed} 项测试 + ${verification.subtests_passed} 项子测试通过；不替代生产验收。`,.70,6.10,11.9,.50,21,C.muted);

plotSlide('每核子结合能：核物质拟合不能替代有限核检验','validation/li2026_finite/binding_per_nucleon.png',
  'B/A 统一含微观质心修正\n\n观察每个核的理论减实验偏差\n\n模型比较采用相同后处理',
  '本项目 32 个 RHFB 母核解；AME2020',
  '图为原始确定性结果图，完整嵌入。蓝/紫模型标签代表相互作用而非求解器变更。结合能实验评估误差通常小于标记尺寸。有限核未重新拟合；不把核物质低阶性质吻合等同于质量精度已获保证。');
plotSlide('电荷半径：比较时保留修正口径','validation/li2026_finite/charge_radius.png',
  'R_ch² = R_p² + 位置 CM 修正 + 0.64 fm²\n\n未额外加入中子电荷、Darwin-Foldy 与自旋轨道项',
  '本项目 RHFB 结果；Angeli & Marinova, At. Data Nucl. Data Tables 99, 69 (2013)',
  '程序使用已有微观位置质心修正及 0.64 fm² 质子有限尺寸项。其他电荷半径修正没有补入，因此残差可能混合修正口径差与模型误差。没有按实验重新调整计算结果。');
plotSlide('中子皮：δ 重拟合使 Sn/Pb 的皮更薄','validation/li2026_finite/neutron_skin.png',
  'ΔR_np = R_n − R_p\n\nCa48：CREX 模型误差另列\nSn120：提取有模型依赖\nPb208：PREX 联合结果',
  'CREX 2022；Hashimoto et al. 2015；PREX 2021；本项目 RHFB 点核子半径',
  '中子皮是点中子和点质子 rms 半径之差。图中 Ca48 误差棒仅为实验分量，另有 ±0.024 fm 模型误差；未自行合并。Sn120 依赖 alpha_D 与 EDF 相关性。含 delta 参数在 Sn/Pb 给出更薄的皮，但更薄不意味着对所有实验基准都更准确。');
plotSlide('双中子分离能：用总结合能检验中子方向趋势','validation/li2026_separation/s2n.png',
  'S₂n = B(Z,N) − B(Z,N−2)\n\n两端均为自洽 RHFB\n\n实验采用 AME 表列差值及误差',
  '本项目 RHFB；AME2020 rct1.mas20',
  '此图按四个母核排列，理论连线仅引导视线，不构成连续同位素链。每个点对应两个独立通过检查的总结合能之差。平均配对隙和化学势均未用作分离能近似。');
plotSlide('双质子分离能：同时检验质子方向的质量差','validation/li2026_separation/s2p.png',
  'S₂p = B(Z,N) − B(Z−2,N)\n\n总能量差保留质心修正\n\n关注与实验的有符号偏差',
  '本项目 RHFB；AME2020 rct1.mas20',
  'S2p 的两个计算端点在相同相互作用下求解。所有差值保留原符号，不截断负值。闭壳层配对是否塌缩由自洽结果决定，不手动改变 RHFB 方法。');

s=slide('五项观测量的描述性 RMS：只在各列内部比较','结果汇总','experiment_comparisons.json；separation_energies.json；RMS = sqrt(mean(residual²))',
  '残差统一理论减实验。RMS 是此小样本的描述性量，不是带理论协方差的卡方或显著性检验。B/A、半径和两种分离能各四个核，中子皮三个核。各列单位不同，不能相加为综合分数。草稿中未完整验收的列保留待验收，不使用不等样本数的模型排名。');
const metricRows=[['相互作用','B/A\nMeV (n=4)','R_ch\nfm (n=4)','皮厚\nfm (n=3)','S₂n\nMeV (n=4)','S₂p\nMeV (n=4)']];
for(const model of models) metricRows.push([modelName(model),...['binding_per_nucleon_mev','charge_radius_fm','neutron_skin_fm','S2n','S2p'].map(k=>fmt(metrics[model][k].rms,k.includes('_fm')?4:3))]);
table(s,metricRows,.55,1.80,12.2,4.35,[3.45,1.75,1.75,1.75,1.75,1.75],16);
text(s,'无理论误差和协方差估计：不作综合 χ² 或统计显著性排名。',.70,6.40,12,.35,20,C.muted);

s=slide('成对重拟合的结果：更薄的皮，不等于全面改善','机制与解释','summary.json；comparisons.json；'+localPaper,
  '这里比较完整相互作用重拟合，不将差值解释为纯 delta 通道贡献。Sn120 和 Pb208 的两对模型均使中子皮变薄。与实验接近与否必须逐核、逐观测量判断；PREX 的中心值与 CREX 的倾向不能简单当作相同方向的约束。质量、半径和分离能提供互补检验。');
const skinRows=[['参数对','¹²⁰Sn ΔR_np / fm','²⁰⁸Pb ΔR_np / fm']];
for(const base of ['RHF-NK1','RHF-NK2']) {
  const del=base+'-DELTA';
  skinRows.push([base+' → +δ',`${fmt(M[base+'_Sn120'].neutron_skin_fm)} → ${fmt(M[del+'_Sn120'].neutron_skin_fm)}`,`${fmt(M[base+'_Pb208'].neutron_skin_fm)} → ${fmt(M[del+'_Pb208'].neutron_skin_fm)}`]);
}
table(s,skinRows,.75,1.90,11.8,1.95,[3.4,4.2,4.2],21);
card(s,'解释必须保留','δ、ρ、π 及等标量交换通道共同重分配；不是仅打开一个 δ 顶点。',.75,4.42,11.8,1.8);

s=slide('实验比较的结论：含 δ 重拟合未全面优于 PKO/PKA','结论',draft?'计算验收中：完整结果到齐后定稿':'本项目最终验收的 RHFB 结果与固定实验评估基准',
  '结论只覆盖本批次的四个母核及八套相互作用。含 delta 重拟合显著改变同位旋结构，Sn/Pb 的中子皮更薄；但是质量、半径和分离能需要同时考察，不能从单一观测量宣称全面提高。原论文是核物质参数研究，有限核约束仍然必要。未量化理论误差，因此没有统计显著性或整体优劣的概率结论。');
card(s,'质量得到改善',`B/A 的 RMS / MeV\nNK1：${fmt(metrics['RHF-NK1'].binding_per_nucleon_mev.rms,3)} → ${fmt(metrics['RHF-NK1-DELTA'].binding_per_nucleon_mev.rms,3)}\nNK2：${fmt(metrics['RHF-NK2'].binding_per_nucleon_mev.rms,3)} → ${fmt(metrics['RHF-NK2-DELTA'].binding_per_nucleon_mev.rms,3)}`,.55,1.80,3.90,3.90);
card(s,'改进并不统一',`NK1 的 S₂p RMS / MeV\n${fmt(metrics['RHF-NK1'].S2p.rms,3)} → ${fmt(metrics['RHF-NK1-DELTA'].S2p.rms,3)}\n更薄的皮也未普遍更接近实验`,4.72,1.80,3.90,3.90,C.green);
card(s,'PKO 仍为有力基准',`PKO1-3 的 B/A RMS\n${fmt(Math.min(...['PKO1','PKO2','PKO3'].map(m=>metrics[m].binding_per_nucleon_mev.rms)),3)} 至 ${fmt(Math.max(...['PKO1','PKO2','PKO3'].map(m=>metrics[m].binding_per_nucleon_mev.rms)),3)} MeV\n需加入有限核约束重新标定`,8.88,1.80,3.90,3.90);
text(s,draft?`当前仅 ${accepted}/64 项分离能验收，最终版不保留待验收数值。`:'这些结论针对球形 RHFB 自洽解及本批次样本，不扩展为全核区的普遍结论。',.70,6.20,12,.40,21,C.purple,{bold:true});

s=slide('解释边界：配对塌缩、化学势与连续谱','讨论与后续','endpoint_notes.json；RHFB 数目约束；本项目未做形变与基空间外推',
  'RHF-NK1-DELTA O14 的质子化学势为正，同时质子配对能数值上塌缩。闭壳层配对塌缩时，粒子数约束可在占据不变的区间内允许化学势非唯一；不能仅由其符号判定滴线或束缚性。本工作未建立单粒子发射阈值、连续谱边界或全局基态认证。正规基零占据子空间可以任意旋转，其对角能量不直接当作实验单粒子谱。');
const positive=endpointNotes.find(r=>r.case==='RHF-NK1-DELTA_O14'&&r.species==='p');
card(s,'一个必须注明的诊断',positive?`RHF-NK1 + δ：¹⁴O\nλ_p = +${fmt(positive.chemical_potential_mev,6)} MeV\nE_pair,p = ${positive.pairing_energy_mev.toExponential(2)} MeV`:'详见 endpoint_notes.json 中逐例诊断',.55,1.80,5.90,3.75);
card(s,'进一步检验','形变搜索与基空间外推\n连续谱及粒子发射阈值\n完整电荷半径修正与误差预算',6.85,1.80,5.90,3.75,C.green);
text(s,'保留原始诊断；不把化学势、平均配对隙或正规基对角能量等同于实验分离能。',.70,6.05,12,.55,21,C.navy,{bold:true});

for(const obs of ['S2n','S2p']) {
  s=slide(`${obs==='S2n'?'双中子':'双质子'}分离能数值表 / MeV`,'附录：完整数值','AME2020 rct1.mas20；本项目 RHFB；完整精度与误差见 separation_energies.csv',
    '此表列出八套相互作用和四个母核的全部分离能。表格为可编辑原生 PowerPoint 文本。实验误差直接取 AME2020 表列值，不假设两端误差独立。显示小数位用于复核数值，不代表已量化相同量级的理论或离散误差。');
  const rows=[['相互作用',...nuclei.map(n=>nucName[n])]];
  for(const model of models) rows.push([modelName(model),...nuclei.map(n=>{const r=sep.find(x=>x.model===model&&x.nucleus===n&&x.observable===obs);return r.success?fmt(r.separation_mev,4):'待验收';})]);
  rows.push(['AME2020',...nuclei.map(n=>fmt(refs.nuclei[n][obs].value,4))]);
  table(s,rows,.55,1.70,12.2,4.72,[3.5,2.175,2.175,2.175,2.175],18);
  text(s,'原表的评估误差与两端总结合能完整保留于 CSV / JSON；未将误差四舍五入为零。',.70,6.53,12,.30,16,C.muted);
}

const refs1=[
 'Li Q. et al. Role of the δ Meson in Softening the Symmetry Energy within the DDRHF Model. arXiv:2608.13902v1 (2026).',
 'Long W. H. et al. Relativistic Hartree-Fock-Bogoliubov theory with density dependent meson-nucleon couplings. Phys. Rev. C 81, 024308 (2010). DOI:10.1103/PhysRevC.81.024308',
 'Long W. H. et al. Density-dependent relativistic Hartree-Fock approach. Phys. Lett. B 640, 150 (2006). DOI:10.1016/j.physletb.2006.07.064',
 'Long W. H. et al. Shell structure and ρ-tensor correlations in density dependent relativistic Hartree-Fock theory. Phys. Rev. C 76, 034314 (2007). DOI:10.1103/PhysRevC.76.034314',
 'Berger J. F., Girod M., Gogny D. Time-dependent quantum collective dynamics applied to nuclear fission. Comput. Phys. Commun. 63, 365 (1991). DOI:10.1016/0010-4655(91)90263-K'
];
const refs2=[
 'Wang M. et al. The AME 2020 atomic mass evaluation (II). Chinese Phys. C 45, 030003 (2021). DOI:10.1088/1674-1137/abddaf',
 'Angeli I., Marinova K. P. Table of experimental nuclear ground state charge radii: An update. At. Data Nucl. Data Tables 99, 69 (2013). DOI:10.1016/j.adt.2011.12.006',
 'Adhikari D. et al. (CREX). Phys. Rev. Lett. 129, 042501 (2022). DOI:10.1103/PhysRevLett.129.042501',
 'Adhikari D. et al. (PREX). Phys. Rev. Lett. 126, 172502 (2021). DOI:10.1103/PhysRevLett.126.172502',
 'Hashimoto T. et al. Dipole polarizability of ¹²⁰Sn and nuclear energy density functionals. Phys. Rev. C 92, 031305(R) (2015). DOI:10.1103/PhysRevC.92.031305'
];
for(const [i,list] of [refs1,refs2].entries()) {
  s=slide(`参考文献 ${i+1} / 2`,'来源与复现','题录经 Crossref / arXiv 核对；原始实验表的 SHA256 随计算产物保存',
    '引用提供理论方法和实验评估的来源，不把外部论文的结果作为本项目计算结果。Scientific Agent Skills 只用于制作与审阅流程，不是核物理证据来源。');
  list.forEach((r,j)=>{text(s,String(i*5+j+1).padStart(2,'0'),.65,1.78+j*.77,.45,.35,15,C.purple,{bold:true});text(s,r,1.22,1.75+j*.77,11.40,.64,14,C.ink);});
  if(i===1) text(s,'制作流程：Kassis T. et al., Scientific Agent Skills (2026), arXiv:2609.00065；PptxGenJS 4.0.1。',.70,6.27,12,.42,12,C.muted);
}

const file=path.join(out,`RHFB_delta_finite_nuclei_20261102${draft?'_DRAFT':''}.pptx`);
const sourceFiles=['validation/li2026_finite/summary.json','validation/li2026_finite/experiment_comparisons.json',
 'references/finite_nucleus_experiment.json','references/two_nucleon_experiment.json',
 'validation/li2026_finite/checks.json','validation/li2026_separation/checks.json',
 'references/2608.13902v1.pdf-1f149e91-2c7c-41d1-8115-202109f1a6b4/full.md',
 'validation/li2026_separation/separation_energies.json','validation/li2026_separation/study.json',
 'validation/li2026_separation/verification.json','validation/li2026_separation/endpoint_notes.json',
 'validation/li2026_finite/binding_per_nucleon.png','validation/li2026_finite/charge_radius.png',
 'validation/li2026_finite/neutron_skin.png','validation/li2026_separation/s2n.png','validation/li2026_separation/s2p.png'];
for(const filename of fs.readdirSync(path.join(ROOT,'presentations/rhfb_delta/assets')).filter(p=>p.endsWith('.png'))) sourceFiles.push('presentations/rhfb_delta/assets/'+filename);
const metadata={as_of:'2026-11-02',draft,method:'spherical RHFB with self-consistent Gogny D1S pairing',
 accepted_separations:accepted,expected_separations:64,parent_cases:32,slide_count:slides.length,
 source_sha256:Object.fromEntries(sourceFiles.map(p=>[p,sha(path.join(ROOT,p))])),
 builder_sha256:sha(__filename),bibliography,metrics,slides,
 interpretation:'Complete refit differences, not an isolated delta switch. Descriptive RMS only; no theory-error-weighted chi-square. Spherical stationary solutions, not certified global ground states.'};
fs.writeFileSync(path.join(out,'sources_and_metrics.json'),JSON.stringify(metadata,null,2)+'\n');
fs.writeFileSync(path.join(out,'speaker_notes.md'),notes.map((n,i)=>`## ${i+1}. ${slides[i].title}\n\n${n}\n\n来源：${slides[i].source}\n`).join('\n'));
fs.writeFileSync(path.join(out,'PLAN.md'),slides.map((x,i)=>`${String(i+1).padStart(2,'0')}. ${x.section}：${x.title}\n`).join(''));
fs.writeFileSync(path.join(out,'bibliography.json'),JSON.stringify(bibliography,null,2)+'\n');
pptx.writeFile({fileName:file}).then(()=>console.log(JSON.stringify({file,slides:slides.length,accepted,draft},null,2)));
