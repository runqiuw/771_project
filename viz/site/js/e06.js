// E06: depth restoration / learned stereo vs thin cylinders
import { fetchJSON, loadPack, el, card, heading, select, checks, toolbar, plot, replot, PAL, fmt, note } from './lib.js';
import { DepthComparer } from './depthcmp.js';

export const METHOD_LABEL = {
  ideal: '理想深度', raw: '原始 SGM 7×7', sgm5: 'SGM 5×5', sgm3: 'SGM 3×3', fill: 'hole filling', guided: 'filling + guided filter',
  fs_vits_full: 'FoundationStereo ViT-S 全分辨率', fs_vits_half: 'FoundationStereo ViT-S 1/2', fs_vitl_half: 'FoundationStereo ViT-L 1/2',
  fs_vitl_full: 'FoundationStereo ViT-L 全分辨率', cdm_s518: 'CDM 518', cdm_s728: 'CDM 728',
  cdm_s518_truergb: 'CDM 518 颜色顺序修正（诊断）', cdm_s518_idealprompt: 'CDM 518 理想深度作 prompt（诊断）',
  swindr_full: 'SwinDRNet 整帧→224（官方）', swindr_tile: 'SwinDRNet 224 切块 1:1',
};
const METHOD_COLOR = {
  ideal: '#000000', raw: '#0072B2', sgm5: '#56B4E9', sgm3: '#9bd0f0', fill: '#009E73', guided: '#7fcdb5',
  fs_vits_full: '#D55E00', fs_vits_half: '#e9996b', fs_vitl_half: '#b2182b', fs_vitl_full: '#7a0f1c',
  cdm_s518: '#CC79A7', cdm_s728: '#e0a9c8', cdm_s518_truergb: '#a0507f', cdm_s518_idealprompt: '#6d2e55',
  swindr_full: '#E69F00', swindr_tile: '#a6761d',
};
const CFG_LABEL = { D415: 'D415 有源（主结果）', D415_passive: 'D415 被动（对照）', D405_active: 'D405 几何 + 散斑（有源）', D405_passive: 'D405 被动' };
const METRIC = {
  frac_correct: '正确率（|err| < 5 mm）', frac_bg: 'bg-filled（被背景填平）', frac_fg: 'present（有效且未被背景填平）',
  frac_20mm: '±20 mm 内比例', retention: 'retention（点数保留率）', halo: 'halo（飞点 / 圆柱点数）',
};

export async function init(root) {
  const [sum, idx, figs] = await Promise.all(['summary', 'index', 'figs'].map(n => fetchJSON(`data/e06/${n}.json`)));
  const rows = sum.rows.map(r => Object.fromEntries(sum.cols.map((c, i) => [c, r[i]])));
  const fits = sum.fit;
  const methods = [...new Set(rows.map(r => r.method))];
  const groups = [...new Set(rows.map(r => r.config))];

  root.append(el('div', { class: 'lead', html:
    `<b>结论（REPORT §0）</b>
     <ul><li>没有任何模型稳定地救回 &lt; 6 px 的细结构：有源（D415）下 &lt; 6 px 的正确率，原始 SGM 0.05、FoundationStereo 0.02、CDM 0.06、SwinDRNet 0.02–0.04、hole filling 0.05；所有方法的 w50 都 ≥ 5.9 px。</li>
     <li>背景填平没有被修好，反而更彻底：&lt; 6 px 的 bg-filled 从原始 SGM 的 0.88 升到 0.94–1.00。CDM 例外——不填平但有 20–45 mm 偏差和大量飞点。</li>
     <li>被动（关投射器）是强对照：原始 SGM 在 0.3 m 就保住 1 mm，FoundationStereo 还能去掉加粗 → 丢失主要来自散斑图案和匹配窗口，而不是缺少学习先验（依赖我们的高对比度纹理）。</li></ul>` }));

  // ---------- ① S-curve browser ----------
  heading(root, '结论图', 'summary.csv / scurve_fit.csv · 每个点 = 一个 (距离, 直径) 格子，3 帧平均');
  const g = el('div', { class: 'grid' });
  root.append(g);
  const c1 = card(g, '① S 曲线浏览器：指标 vs 圆柱像素宽度',
    '看什么：选一个传感配置，勾选要对比的方法。有源配置下所有曲线都没有向左移（w50 ≥ 5.9 px）；切到“被动”配置曲线整体左移。选 <b>正确率</b> 时可叠加 logistic 拟合 top / (1 + exp(−(w − w50)/k))（拟合值见 scurve_fit.csv；正确率始终达不到平台值一半的方法拟合无意义，未画）。灰色区域为 &lt; 6 px。', { wide: true });
  const tb1 = toolbar(c1);
  const st = { cfg: 'D415', metric: 'frac_correct', fit: true, sel: ['ideal', 'raw', 'fill', 'fs_vits_full', 'cdm_s518', 'swindr_tile'] };
  select(tb1, '配置', groups.map(c => [c, CFG_LABEL[c] || c]), st.cfg, v => { st.cfg = v; draw1(); });
  select(tb1, '指标', Object.entries(METRIC), st.metric, v => { st.metric = v; draw1(); });
  const fitCb = el('input', { type: 'checkbox' });
  fitCb.checked = true;
  fitCb.addEventListener('change', () => { st.fit = fitCb.checked; draw1(); });
  tb1.append(el('label', { class: 'ctl' }, fitCb, '叠加 logistic 拟合'));
  checks(c1, '方法', methods.map(m => [m, METHOD_LABEL[m] || m, METHOD_COLOR[m]]), st.sel, v => { st.sel = v; draw1(); });
  let div1;
  const logistic = (w, w50, k, top) => top / (1 + Math.exp(-(w - w50) / k));
  function draw1() {
    const tr = [];
    for (const m of st.sel) {
      const rs = rows.filter(r => r.config === st.cfg && r.method === m).sort((a, b) => a.width_px - b.width_px);
      if (!rs.length) continue;
      const col = METHOD_COLOR[m];
      tr.push({ x: rs.map(r => r.width_px), y: rs.map(r => r[st.metric]), name: METHOD_LABEL[m] || m, mode: 'lines+markers', marker: { color: col, size: 6 }, line: { color: col, width: 1.2 },
        customdata: rs.map(r => [r.dist, r.diam_mm]), hovertemplate: `<b>${METHOD_LABEL[m] || m}</b><br>距离 %{customdata[0]} m · 直径 %{customdata[1]} mm · %{x:.1f} px<br>${st.metric} = %{y:.3f}<extra></extra>` });
      const f = fits.find(x => x.group === st.cfg && x.method === m);
      if (st.fit && st.metric === 'frac_correct' && f && f.w50_px != null && f.plateau >= 0.4 && Math.max(...rs.map(r => r.frac_correct)) >= f.plateau / 2 && m !== 'ideal') {
        const xs = Array.from({ length: 80 }, (_, i) => Math.exp(Math.log(0.6) + i / 79 * (Math.log(60) - Math.log(0.6))));
        tr.push({ x: xs, y: xs.map(w => logistic(w, f.w50_px, f.slope_px, f.plateau)), name: `${m} 拟合 w50=${fmt(f.w50_px, 1)} px`, mode: 'lines', line: { color: col, dash: 'dot', width: 2 }, showlegend: false, hoverinfo: 'name' });
      }
    }
    const lay = { xaxis: { title: '圆柱在深度图中的宽度 (px, 对数轴)', type: 'log', range: [Math.log10(0.6), Math.log10(60)], tickvals: [1, 2, 3, 4, 6, 8, 12, 16, 24, 40], ticktext: ['1', '2', '3', '4', '6', '8', '12', '16', '24', '40'] },
      yaxis: { title: METRIC[st.metric], rangemode: 'tozero' }, margin: { l: 56, r: 12, t: 12, b: 50 }, legend: { orientation: 'h', y: -0.25 },
      shapes: [{ type: 'rect', xref: 'x', yref: 'paper', x0: 0.6, x1: 6, y0: 0, y1: 1, fillcolor: 'rgba(120,120,120,.12)', line: { width: 0 }, layer: 'below' }] };
    if (!div1) div1 = plot(c1, tr, lay, 440); else replot(div1, tr, lay);
  }
  draw1();

  // ---------- ② heatmap ----------
  const c2 = card(g, '② 方法 × (距离, 直径) 热力图',
    '看什么：每格 = 该方法在该 (距离, 直径) 圆柱上的指标。<b>正确率</b>（亮 = 好）：右上（宽圆柱）亮，左侧（细圆柱）几乎全暗；<b>bg-filled</b>（亮 = 被背景填平）：FoundationStereo / SwinDRNet / hole filling 把细圆柱列整列填平（REPORT §3.2），CDM 例外。列按像素宽度排序，括号内是宽度。', { wide: true });
  const tb2 = toolbar(c2);
  const h = { cfg: 'D415', metric: 'frac_correct' };
  select(tb2, '配置', groups.map(c => [c, CFG_LABEL[c] || c]), h.cfg, v => { h.cfg = v; draw2(); });
  select(tb2, '指标', [['frac_correct', '正确率 correct'], ['frac_bg', 'bg-filled']], h.metric, v => { h.metric = v; draw2(); });
  let div2;
  function draw2() {
    const rs = rows.filter(r => r.config === h.cfg);
    const cells = [];
    const seen = new Set();
    for (const r of rs.filter(r => r.method === 'raw').sort((a, b) => a.width_px - b.width_px)) {
      const k = r.dist + '_' + r.diam_mm;
      if (!seen.has(k)) { seen.add(k); cells.push({ k, label: `${r.dist} m · ${r.diam_mm} mm (${fmt(r.width_px, 1)} px)`, dist: r.dist, diam: r.diam_mm }); }
    }
    const ms = methods.filter(m => m !== 'ideal' && rs.some(r => r.method === m));
    const z = ms.map(m => cells.map(c => rs.find(r => r.method === m && r.dist === c.dist && r.diam_mm === c.diam)?.[h.metric] ?? null));
    const tr = [{ type: 'heatmap', x: cells.map(c => c.label), y: ms.map(m => METHOD_LABEL[m] || m), z, zmin: 0, zmax: 1,
      colorscale: h.metric === 'frac_correct' ? 'Viridis' : 'YlOrRd', text: z.map(r => r.map(v => v == null ? '' : v.toFixed(2))), texttemplate: '%{text}', textfont: { size: 9 },
      hovertemplate: '%{y}<br>%{x}<br>' + h.metric + ' = %{z:.3f}<extra></extra>', xgap: 1, ygap: 1 }];
    const lay = { xaxis: { tickangle: -50, automargin: true, tickfont: { size: 10 } }, yaxis: { autorange: 'reversed', automargin: true, tickfont: { size: 11 } }, margin: { l: 200, r: 10, t: 10, b: 120 } };
    if (!div2) div2 = plot(c2, tr, lay, 120 + ms.length * 26 + 140); else { div2.style.height = (120 + ms.length * 26 + 140) + 'px'; replot(div2, tr, lay); Plotly.Plots.resize(div2); }
  }
  draw2();

  // ---------- ③ depth comparer ----------
  heading(root, '原始数据查看器：深度对比器', 'runs/E06_depth_restore/data/*_f0.npz · 第 0 帧；学习模型的逐帧输出已删除，见下方静态图');
  const body = card(root, '理想 / 背景 / SGM 7×7 / 5×5 / 3×3',
    '看什么：圆柱在理想深度里完整；“背景”是把圆柱移除后的深度（= 被填平时会得到的值）。点 <b>“放大到 圆柱 1（最细）”</b>：SGM 7×7 在那里的深度和“背景”一样，误差图是一条红线。SGM 窗口越小空洞越多（REPORT §3.4）。滑块在理想与 SGM 7×7 之间切换。set A = 1/2/5 mm，set B = 0.5/3/8 mm（外圈轮廓：黄/青/粉 依次为三根圆柱，从细到粗）。', { wide: true });
  const tb = toolbar(body);
  const sc = idx.scenes;
  const cur = { cfg: 'D415', dist: 0.3, set: 'A' };
  const cfgs = [...new Set(sc.map(s => s.config))];
  select(tb, '配置', cfgs.map(c => [c, CFG_LABEL[c] || c]), cur.cfg, v => { cur.cfg = v; fill(); go(); });
  const selD = el('select'), selS = el('select');
  selS.append(el('option', { value: 'A' }, 'A'), el('option', { value: 'B' }, 'B'));
  tb.append(el('label', { class: 'ctl' }, '距离 (m)', selD), el('label', { class: 'ctl' }, '圆柱组', selS));
  const fill = () => {
    const ds = [...new Set(sc.filter(s => s.config === cur.cfg).map(s => s.dist))].sort((a, b) => a - b);
    selD.innerHTML = '';
    ds.forEach(d => selD.append(el('option', { value: d }, d)));
    if (!ds.includes(cur.dist)) cur.dist = ds[0];
    selD.value = cur.dist;
  };
  selD.addEventListener('change', () => { cur.dist = +selD.value; go(); });
  selS.addEventListener('change', () => { cur.set = selS.value; go(); });
  fill();
  const cmp = new DepthComparer(body, {
    cols: 3, maxH: 380,
    panels: [
      { id: 'ir', title: '左红外图', short: '红外', type: 'ir', layer: 'ir' },
      { id: 'ideal', title: '理想深度 (mm)', short: '理想', type: 'depth', layer: 'ideal' },
      { id: 'bg', title: '背景深度（圆柱移除后）', short: '背景', type: 'depth', layer: 'bg' },
      { id: 'raw', title: 'SGM 7×7（原始）', short: 'SGM7', type: 'depth', layer: 'stereo' },
      { id: 'sgm5', title: 'SGM 5×5', short: 'SGM5', type: 'depth', layer: 'sgm5' },
      { id: 'sgm3', title: 'SGM 3×3', short: 'SGM3', type: 'depth', layer: 'sgm3' },
      { id: 'err', title: '误差 = SGM7 − 理想', short: '误差', type: 'err', layer: 'stereo', ref: 'ideal' },
    ],
    blend: { a: 'ideal', b: 'stereo', title: '混合：理想 ⇄ SGM 7×7', aLabel: '理想', bLabel: 'SGM7' },
    segNames: ['背景/桌面', '圆柱 1（最细）', '圆柱 2', '圆柱 3（最粗）'], segColors: [null, '#ffd400', '#00e5ff', '#ff4fd8'], segLabel: '显示圆柱外圈轮廓', focus: [1, 2, 3],
  });
  const info = el('div', { class: 'stat' });
  body.append(info);
  async function go() {
    const key = `${cur.cfg}_${cur.dist}_${cur.set}`;
    const pack = await loadPack(`data/e06/scenes/${key}.bin`);
    await cmp.load(pack);
    const d = pack.h.cyl_d;
    info.innerHTML = `圆柱直径 ${d.map(x => x + ' mm').join(' / ')}（轮廓黄 / 青 / 粉）· fx = ${pack.h.fx} px · 基线 ${pack.h.baseline * 1000} mm · ${pack.h.active ? '有源（散斑）' : '被动'}`;
  }
  await go();

  // ---------- static learned-model crops ----------
  const cs = card(root, '学习模型输出（静态图）',
    '每行一种方法（深度，黑 = 无效）；右列误差，蓝 −50 到红 +50 mm，黑线 = 圆柱轮廓。FS ViT-L 全分辨率把 5 mm 圆柱整根抹平，CDM 圆柱完整但整体偏近，SwinDRNet 整帧连 8 mm 也糊掉（REPORT §3.3）。', { wide: true });
  note(cs, '<b>preds 已删除，需要重跑推理才能交互。</b>FoundationStereo / CDM / SwinDRNet 的逐帧深度输出（约 1.6 GB）已被删除，因此这里只能看 REPORT 里生成的 5 张静态 crop 图，无法像上面那样缩放、读数、混合。重生成：见 REPORT §8（约 15 分钟 GPU）。', 'callout');
  const tbs = toolbar(cs);
  const img = el('img', { style: { width: '100%', borderRadius: '6px' }, alt: '' });
  select(tbs, '图', figs.figs.map(f => [f.file, f.title]), figs.figs[0].file, v => { img.src = 'data/e06/figs/' + v; box.scrollTop = 0; });
  img.src = 'data/e06/figs/' + figs.figs[0].file;
  // the crops are ~7000 px tall: show them in a fixed-height scroll box, collapsed by default
  const box = el('div', { class: 'figs scrollbox' }, img);
  cs.append(el('details', {}, el('summary', {}, '展开静态图（每行一种方法，在框内滚动）'), box));
}
