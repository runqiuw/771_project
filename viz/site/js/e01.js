// E01: synthetic sampling study
import { fetchJSON, loadPack, el, card, heading, select, checks, toolbar, plot, replot, PAL, fmt, mean } from './lib.js';
import { CloudViewer, dequant, hexToRgb } from './cloud.js';

const SAMPLER_LABEL = {
  fps_xyz: 'fps_xyz（均匀 FPS，基线）', fps_xyz_crop: 'fps_xyz_crop（工作空间裁剪）', random: 'random',
  voxel_random: 'voxel_random（iDP3 式）', camera_quota: 'camera_quota（50/50）',
  global_plus_gripper: 'global_plus_gripper', mask_fps: 'mask_fps（特权 mask）',
  weighted_fps_max: 'weighted_fps_max（ε=0.05）', weighted_fps_hier: 'weighted_fps_hier（分层预算）',
  oracle_critical: 'oracle_critical（特权）',
};
const SAMPLER_COLOR = {
  fps_xyz: '#0072B2', fps_xyz_crop: '#56B4E9', random: '#7f7f7f', voxel_random: '#bcbd22', camera_quota: '#009E73',
  global_plus_gripper: '#8c564b', mask_fps: '#CC79A7', weighted_fps_max: '#E69F00', weighted_fps_hier: '#D55E00', oracle_critical: '#000000',
};
const PART_COLOR = { table: '#3b82f6', robot: '#2fbf71', box: '#c58b4e', cyl_table: '#e8423a', cyl_air: '#ff9f1c' };

export async function init(root) {
  const [sw, eps, wt, sens, index] = await Promise.all(['sweep', 'eps', 'weight', 'sensor', 'index'].map(n => fetchJSON(`data/e01/${n}.json`)));
  root.append(el('div', { class: 'lead', html:
    `<b>结论（REPORT §6）</b>
     <ul><li>均匀 FPS 下，1/2/5/10 mm 结构在 N=128→2048 时只拿到约 3→16/19/23/31 个点（占 1–2%），点数几乎不随直径变化；原始点云里 1 mm 结构只有约 54 个点——这是传感上限。</li>
     <li>camera_quota 约 1.5×，weighted_fps_max 约 2.7×（cov 0.79），分层加权约 3.7×（cov 0.94），mask_fps cov 1.0；对 ≤2 mm 的结构 N≥256 后瓶颈在传感。</li>
     <li>w² / w 关系成立（面上 1.8–2.1，线上 0.85–1.0）；去掉 thin 项后 ε 主导背景占比（1%→80%）。</li></ul>` }));

  // ---------------- chart 1 -----------------
  heading(root, '结论图', 'sweep.csv · 8 个随机场景的平均（阴影 = ±1 标准差）');
  const g = el('div', { class: 'grid' });
  root.append(g);
  const diams = [...new Set(sw.cells.map(c => c.d))].sort((a, b) => a - b);
  const samplers = sw.samplers;
  let d1 = 1;
  const c1 = card(g, '① r=5 mm 内的采样点数 / 覆盖率 vs N',
    '看什么：同样的预算 N 下，每个采样器落在关键圆柱上的点数（左，对数轴）和可见关键点被覆盖的比例（右）。<b>粗蓝线 = 均匀 FPS 基线</b>：几乎线性增长但只有 1–2% 命中；加权、分层、特权采样器明显更高。默认只画 6 个代表，勾选框可加其余 4 个。右图切到 <b>cov_gt</b> 时，灰色带是传感上限（保留全部原始点时的覆盖率），带内的部分采样器再怎么调也拿不到。', { wide: true });
  const tb1 = toolbar(c1);
  let m2 = 'cov_vis', bands = false;
  // default: the baseline plus one representative per family; the rest are one click away
  let shown = ['fps_xyz', 'random', 'camera_quota', 'weighted_fps_max', 'weighted_fps_hier', 'oracle_critical'];
  select(tb1, '圆柱直径', diams.map(d => [d, d + ' mm']), d1, v => { d1 = +v; draw1(); });
  select(tb1, '右图指标', [['cov_vis', 'cov_vis（只含采样损失）'], ['cov_gt', 'cov_gt（传感 + 采样损失）']], m2, v => { m2 = v; draw1(); });
  const bandCb = el('input', { type: 'checkbox' });
  bandCb.addEventListener('change', () => { bands = bandCb.checked; draw1(); });
  tb1.append(el('label', { class: 'ctl' }, bandCb, '显示 ±1σ 色带（8 个场景）'));
  checks(c1, '采样器（两张图同步）', samplers.map(s => [s, SAMPLER_LABEL[s] || s, SAMPLER_COLOR[s]]), shown, v => { shown = v; draw1(); });
  const row1 = el('div', { class: 'cols2' });
  c1.append(row1);
  const pA = el('div'), pB = el('div');
  row1.append(pA, el('div'));
  row1.lastChild.append(pB);
  const traces1 = (key) => {
    const out = [];
    for (const s of samplers.filter(x => shown.includes(x))) {
      const cs = sw.cells.filter(c => c.d === d1 && c.sampler === s).sort((a, b) => a.N - b.N);
      const col = SAMPLER_COLOR[s];
      if (bands) {
        out.push({ x: cs.map(c => c.N), y: cs.map(c => c[key] + c[key + '_sd']), mode: 'lines', line: { width: 0 }, showlegend: false, hoverinfo: 'skip' });
        out.push({ x: cs.map(c => c.N), y: cs.map(c => Math.max(0, c[key] - c[key + '_sd'])), mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: col + '22', showlegend: false, hoverinfo: 'skip' });
      }
      out.push({ x: cs.map(c => c.N), y: cs.map(c => c[key]), name: SAMPLER_LABEL[s] || s, mode: 'lines+markers',
        line: { color: col, width: s === 'fps_xyz' ? 3.5 : 1.8, dash: ['mask_fps', 'oracle_critical'].includes(s) ? 'dot' : 'solid' }, marker: { size: s === 'fps_xyz' ? 7 : 5 },
        hovertemplate: `<b>${s}</b> N=%{x}<br>${key} = %{y:.3f}<extra></extra>` });
    }
    return out;
  };
  let divA, divB;
  function draw1() {
    const lay = { xaxis: { title: 'N（采样点数）', type: 'log', tickvals: [128, 256, 512, 1024, 2048] }, showlegend: false, margin: { l: 56, r: 12, t: 24, b: 46 } };
    const la = { ...lay, yaxis: { title: `r ≤ 5 mm 内的采样点数 (${d1} mm 圆柱)`, type: 'log' }, title: { text: 'on_target_count', font: { size: 12 } } };
    const ceil = sw.ceiling[d1];
    const shapes = m2 === 'cov_gt' ? [{ type: 'rect', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: ceil, y1: 1.02, fillcolor: 'rgba(150,150,150,.28)', line: { width: 0 }, layer: 'below' }] : [];
    const ann = m2 === 'cov_gt' ? [{ xref: 'paper', x: 0.02, yref: 'y', y: Math.min(1, (ceil + 1.02) / 2), text: `传感上限 ${fmt(ceil)}：色带内的点在原始点云里就不存在`, showarrow: false, xanchor: 'left', font: { size: 11 } }] : [];
    const lb = { ...lay, yaxis: { title: m2, range: [0, 1.02] }, title: { text: m2, font: { size: 12 } }, shapes, annotations: ann };
    const tA = traces1('on_target_count'), tB = traces1(m2);
    if (!divA) { divA = plot(pA, tA, la, 420); divB = plot(pB, tB, lb, 420); } else { replot(divA, tA, la); replot(divB, tB, lb); }
  }
  draw1();

  // ---------------- chart 2: eps sweep -----------------
  const c2 = card(g, '② 预算分配 vs ε（加权 FPS，去掉/保留 kNN 线性度项）',
    '看什么：weighted_fps_max 的 N 个点分给了桌面 / 机器人 / 盒子 / 圆柱各多少。去掉 thin 项（thin = none）后，ε 主导背景占比（0.6% → 80%），与 w² 预测（黑色菱形）趋势一致、实测略高；保留 kNN 线性度（thin = knn）后桌面权重约 0.3，ε 在 0.01–0.2 内<b>完全不起作用</b>（背景一直约 76%）。');
  const tb2 = toolbar(c2);
  let e = { d: 2, N: 256, thin: 'none' };
  select(tb2, '直径', [2, 5].map(d => [d, d + ' mm']), e.d, v => { e.d = +v; draw2(); });
  select(tb2, 'N', [256, 1024], e.N, v => { e.N = +v; draw2(); });
  select(tb2, 'thin 项', [['none', 'none（去掉）'], ['knn', 'knn（proposal 原样）']], e.thin, v => { e.thin = v; draw2(); });
  let div2;
  function draw2() {
    const rs = eps.rows.filter(r => r.d === e.d && r.N === e.N && r.thin === e.thin).sort((a, b) => a.eps - b.eps);
    const x = rs.map(r => String(r.eps));
    const tr = [
      { name: '桌面', y: rs.map(r => r.table), color: '#6f7782' },
      { name: '机器人', y: rs.map(r => r.background - r.table), color: '#3d9970' },
      { name: '盒子', y: rs.map(r => r.box), color: '#a47e5b' },
      { name: '圆柱（关键）', y: rs.map(r => r.critical), color: '#e8423a' },
    ].map(t => ({ type: 'bar', x, y: t.y, name: t.name, marker: { color: t.color }, hovertemplate: `${t.name}: %{y:.3f}<extra></extra>` }));
    tr.push({ type: 'scatter', mode: 'lines+markers', x, y: rs.map(r => r.pred), name: 'w² 预测的背景占比', marker: { symbol: 'diamond', size: 10, color: '#000' }, line: { color: '#000', dash: 'dot', width: 1 }, hovertemplate: 'w² 预测背景: %{y:.3f}<extra></extra>' });
    const lay = { barmode: 'stack', xaxis: { title: 'ε（权重下限）', type: 'category' }, yaxis: { title: '预算占比', range: [0, 1.02] }, margin: { l: 56, r: 12, t: 12, b: 46 } };
    if (!div2) div2 = plot(c2, tr, lay, 400); else replot(div2, tr, lay);
  }
  draw2();

  // ---------------- chart 3: weight scaling -----------------
  const c3 = card(g, '③ w² / w 关系：拟合指数',
    '看什么：把点数比对权重比 k 做对数拟合得到的指数。面上应接近 2、线上应接近 1（虚线参考）。实测面 1.78–2.11、线 0.87–0.99，整体略偏低 5–10%（边界平均权重 + 离散网格）。实心 = 阶跃权重，空心 = 线性渐变权重。');
  const tr3 = [];
  for (const [geo, col] of [['surface', '#0072B2'], ['curve', '#D55E00']]) {
    for (const [kind, rows, fill] of [['阶跃', wt.step, true], ['渐变', wt.ramp, false]]) {
      const rs = rows.filter(r => r.geometry === geo);
      tr3.push({ type: 'scatter', mode: 'markers', name: `${geo === 'surface' ? '面' : '线'} · ${kind}`, x: rs.map(r => r.k + (Math.random() - 0.5) * 0.12), y: rs.map(r => r.exponent),
        marker: { color: fill ? col : 'rgba(0,0,0,0)', size: 7, symbol: fill ? 'circle' : 'circle-open', line: { color: col, width: 1.5 } },
        customdata: rs.map(r => [r.N, r.seed]), hovertemplate: `${geo} ${kind} k=%{x:.1f}<br>指数 %{y:.2f}<br>N=%{customdata[0]} seed=%{customdata[1]}<extra></extra>` });
    }
  }
  const lay3 = { xaxis: { title: '权重比 k' }, yaxis: { title: '拟合指数', range: [0.4, 2.8] },
    shapes: [2, 1].map(v => ({ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: v, y1: v, line: { color: '#555', dash: 'dash', width: 1 } })),
    annotations: [{ xref: 'paper', x: 1, y: 2, yshift: 8, text: '面：w² → 2', showarrow: false, xanchor: 'right', font: { size: 11 } }, { xref: 'paper', x: 1, y: 1, yshift: 8, text: '线：w → 1', showarrow: false, xanchor: 'right', font: { size: 11 } }],
    margin: { l: 56, r: 12, t: 12, b: 46 } };
  plot(c3, tr3, lay3, 400);

  // ---------------- chart 4: sensor raw -----------------
  const c4 = card(g, '④ 传感侧：原始关键点数 vs 渲染分辨率',
    '看什么：光线投射下，关键圆柱在<b>原始点云</b>里有多少点（8 个场景平均）。点数 ∝ 直径、≈ 分辨率²（灰色点线 = 斜率 2）。1 mm 结构在 84–128 px 时只有约 5–15 个点——采样之前就已经稀少。实线 = 场景相机，虚线 = 腕部相机。');
  const tr4 = [];
  const resS = [...new Set(sens.rows.map(r => r.scene_res))].sort((a, b) => a - b);
  const resW = [...new Set(sens.rows.map(r => r.wrist_res))].sort((a, b) => a - b);
  diams.forEach((d, i) => {
    tr4.push({ x: resS, y: resS.map(r => mean(sens.rows.filter(x => x.d === d && x.scene_res === r).map(x => x.scene))), name: `${d} mm · 场景相机`, mode: 'lines+markers', line: { color: PAL[i] }, hovertemplate: `${d} mm 场景 %{x}px: %{y:.1f} 点<extra></extra>` });
    tr4.push({ x: resW, y: resW.map(r => mean(sens.rows.filter(x => x.d === d && x.wrist_res === r).map(x => x.wrist))), name: `${d} mm · 腕部相机`, mode: 'lines+markers', line: { color: PAL[i], dash: 'dash' }, hovertemplate: `${d} mm 腕部 %{x}px: %{y:.1f} 点<extra></extra>` });
  });
  tr4.push({ x: [84, 320], y: [4, 4 * (320 / 84) ** 2], mode: 'lines', name: '∝ 分辨率²', line: { color: '#999', dash: 'dot' } });
  plot(c4, tr4, { xaxis: { title: '渲染分辨率 (px)', type: 'log', tickvals: [84, 128, 224, 320] }, yaxis: { title: '原始关键点数', type: 'log' }, margin: { l: 56, r: 12, t: 12, b: 46 }, legend: { font: { size: 10 } } }, 400);

  // ---------------- viewer -----------------
  heading(root, '原始数据查看器：3D 点云 + 采样结果', '灰色 = 全部原始点；被采到的点放大着色；红 = 被采到的关键点，橙 = 没被采到的关键点');
  const body = card(root, '选场景（直径 × seed）+ 采样器 + N',
    '看什么：切换采样器和 N，观察被采样点（大点）落在哪里。FPS 把点均匀撒在桌面上，圆柱上只有寥寥几个红点；weighted_fps_hier / mask_fps / oracle 则把预算集中到细圆柱。采样索引由 <code>lodsampling.sample</code> 在 Python 里预先算好（sampling seed = 场景 seed）。', { wide: true });
  const tb = toolbar(body);
  const st = { d: 1, seed: 0, sampler: 'fps_xyz', N: 512 };
  const sceneKeys = new Map(index.scenes.map(s => [`${s.diameter_mm}_${s.seed}`, s.key]));
  select(tb, '直径', diams.map(d => [d, d + ' mm']), st.d, v => { st.d = +v; show(); });
  select(tb, 'seed', [...Array(8).keys()], st.seed, v => { st.seed = +v; show(); });
  select(tb, '采样器', index.samplers.map(s => [s, SAMPLER_LABEL[s] || s]), st.sampler, v => { st.sampler = v; show(); });
  select(tb, 'N', index.Ns, st.N, v => { st.N = +v; show(); });
  let view = 'crit';
  select(tb, '视角', [['crit', '聚焦关键圆柱'], ['all', '整个场景']], view, v => { view = v; show(true); });
  const sz = el('input', { type: 'range', min: 0.5, max: 3, step: 0.1, value: 1 });
  tb.append(el('label', { class: 'ctl slider' }, '点大小', sz));
  const viewer = new CloudViewer(body, { height: 560 });
  sz.addEventListener('input', () => viewer.setSizeMul(+sz.value));
  const legend = el('div', { class: 'legend' });
  const stat = el('div', { class: 'stat' });
  body.append(legend, stat);
  let first = true;
  async function show(refit = false) {
    const key = sceneKeys.get(`${st.d}_${st.seed}`);
    const pack = await loadPack(`data/e01/scenes/${key}.bin`);
    const h = pack.h, M = h.M;
    const xyz = dequant(pack.get('xyz'), h.lo, h.hi);
    const flags = pack.get('flags');
    // locate idx slice
    let off = 0, sel = null;
    for (const [s, N, len] of h.order) { if (s === st.sampler && N === st.N) { sel = pack.get('idx').subarray(off, off + len); break; } off += len; }
    const rgb = new Float32Array(M * 3), size = new Float32Array(M);
    const gray = hexToRgb('#8d939c');
    const orange = hexToRgb('#ff9f1c'), red = hexToRgb('#ff2a2a');
    for (let i = 0; i < M; i++) { rgb.set(gray, i * 3); size[i] = 1.6; }
    const seen = new Uint8Array(M);
    const partCount = {};
    let critHit = 0;
    for (const j of sel) {
      if (seen[j]) continue;
      seen[j] = 1;
      const part = h.part_names[flags[j] & 0x7f], crit = flags[j] & 0x80;
      partCount[part] = (partCount[part] || 0) + 1;
      if (crit) { critHit++; rgb.set(red, j * 3); size[j] = 11; } else { rgb.set(hexToRgb(PART_COLOR[part] || '#fff'), j * 3); size[j] = 5; }
    }
    let nCrit = 0;
    for (let i = 0; i < M; i++) if ((flags[i] & 0x80) && !seen[i]) { rgb.set(orange, i * 3); size[i] = 4.5; nCrit++; }
    nCrit += critHit;
    let lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (let i = 0; i < M; i++) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], xyz[i * 3 + k]); hi[k] = Math.max(hi[k], xyz[i * 3 + k]); }
    let center = lo.map((v, k) => (v + hi[k]) / 2);
    let radius = Math.hypot(hi[0] - lo[0], hi[1] - lo[1]) / 2 * 0.62;
    if (view === 'crit') {
      // frame the critical cylinders (+ a margin) instead of the whole table
      const cl = [1e9, 1e9, 1e9], ch = [-1e9, -1e9, -1e9];
      for (let i = 0; i < M; i++) if (flags[i] & 0x80) for (let k = 0; k < 3; k++) { cl[k] = Math.min(cl[k], xyz[i * 3 + k]); ch[k] = Math.max(ch[k], xyz[i * 3 + k]); }
      if (ch[0] > cl[0]) {
        center = cl.map((v, k) => (v + ch[k]) / 2);
        radius = Math.max(0.06, Math.hypot(ch[0] - cl[0], ch[1] - cl[1], ch[2] - cl[2]) / 2 * 0.75);
      }
    }
    viewer.setCloud({ xyz, rgb, size }, { center, radius, floor: lo[2] }, !(first || refit));
    first = false;
    viewer.setMarkers([{ pos: h.ee, color: '#ffffff', scale: 1.2 }]);
    legend.innerHTML = [['全部原始点', '#8d939c'], ['被采到：桌面', PART_COLOR.table], ['被采到：机器人', PART_COLOR.robot], ['被采到：盒子', PART_COLOR.box],
      ['被采到的关键点（圆柱）', '#ff2a2a'], ['未被采到的关键点', '#ff9f1c'], ['末端 ee_pos（白球）', '#ffffff']]
      .map(([t, c]) => `<span><i style="background:${c}"></i>${t}</span>`).join('');
    const uniq = seen.reduce((a, b) => a + b, 0);
    stat.innerHTML = `场景 <b>${key}</b>：M = ${M} 个原始点，其中关键点 ${nCrit} 个。采样 N = ${st.N}，去重后 ${uniq} 个；` +
      `被采到的关键点 <b>${critHit}</b> 个（占关键点 ${(100 * critHit / nCrit).toFixed(0)}%，占采样点 ${(100 * critHit / uniq).toFixed(1)}%）；` +
      `分布：` + Object.entries(partCount).map(([k, v]) => `${k} ${v}`).join(' / ');
  }
  await show();
}
