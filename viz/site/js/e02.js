// E02: MimicGen / Adapt3R point-cloud audit
import { fetchJSON, loadPack, el, card, heading, select, checks, toolbar, plot, replot, PAL, fmt, mean, note } from './lib.js';
import { CloudViewer, dequant, hexToRgb } from './cloud.js';

const CRIT = { threading: ['needle', 'needle_tip', 'ring_rim'], square: ['nut_rim', 'peg_square'] };
const PART_PAL = ['#8d939c', '#3d9970', '#e8423a', '#ff9f1c', '#2d7dd2', '#b36ae2', '#7a5230', '#00b3b3'];
const CAM_LABEL = { agentview: 'agentview（场景相机）', robot0_eye_in_hand: 'robot0_eye_in_hand（腕部相机）', both: '两台合计' };

export async function init(root) {
  const [cnt, index] = await Promise.all([fetchJSON('data/e02/counts.json'), fetchJSON('data/e02/index.json')]);
  root.append(el('div', { class: 'lead', html:
    `<b>结论（REPORT §0）</b>
     <ul><li>Adapt3R 默认管线里，Threading 的关键几何在插入阶段几乎是 0 个点：128×128 渲染图被最近邻缩到 32×32 网格（每台相机 1024 点），对准/插入阶段针 2.8–3.2 点、针尖 0 点；再经过默认的手坐标系裁剪，剩针 <b>0</b> 点、针尖 0、环沿 0–0.4（2026-10-19 勘误后的数字）。</li>
     <li>元凶是默认开启的手坐标系裁剪（只保留手坐标系 z&gt;0 的半空间）：128 分辨率下插入阶段针 55.4 → 0.4 点、环沿 23.2 → 0.2 点。腕部相机在 Threading 全程看不到针杆（0 点）。</li>
     <li>所以 Adapt3R 对 p=128..1024 不敏感：瓶颈在采样之前（网格分辨率 + 手坐标系裁剪 + 腕部遮挡），关键几何分不到点。</li></ul>` }));

  heading(root, '结论图', 'counts_threading.csv / counts_square.csv · 对示范取平均（Threading 5 条，Square 3 条）');
  const g = el('div', { class: 'grid' });
  root.append(g);
  const rowsOf = task => cnt[task].rows.map(r => ({ demo: r[0], phase: r[1], t: r[2], res: r[3], cam: r[4], stage: r[5], part: r[6], n: r[7], n_crop: r[8] }));
  const data = { threading: rowsOf('threading'), square: rowsOf('square') };

  // ---- funnel
  const c1 = card(g, '① 漏斗：每个关键部件在各阶段剩多少点',
    '看什么：从原始点云 → 世界盒 + 手坐标系裁剪 → 32×32 网格（Adapt3R 编码器的实际输入）→ 网格 + 裁剪 → xyz-FPS 512，每个阶段平均还剩多少点。Threading 的针尖、环沿在网格 + 裁剪之后几乎为 0；Square 的螺母沿受影响小得多。最后一个阶段（FPS 512）csv 里只有两台相机合计。', { wide: true });
  const tb1 = toolbar(c1);
  const f = { task: 'threading', phase: 'align', cam: 'agentview', res: 128, mode: 'abs', parts: CRIT.threading.slice() };
  const partsOf = task => [...new Set(data[task].map(r => r.part))].filter(p => p !== 'all');
  let partChecks;
  const partBox = el('div');
  select(tb1, '任务', [['threading', 'Threading'], ['square', 'Square']], f.task, v => { f.task = v; f.parts = CRIT[v].slice(); rebuildParts(); drawF(); drawH(); });
  select(tb1, '阶段', [['reach', 'reach'], ['align', 'align'], ['insert', 'insert'], ['all', '三阶段平均']], f.phase, v => { f.phase = v; drawF(); });
  select(tb1, '相机', Object.entries(CAM_LABEL), f.cam, v => { f.cam = v; drawF(); });
  select(tb1, '原始分辨率', [84, 128, 256], f.res, v => { f.res = +v; drawF(); });
  select(tb1, '纵轴', [['abs', '平均点数'], ['rel', '占原始点数 (%)']], f.mode, v => { f.mode = v; drawF(); });
  c1.append(partBox);
  function rebuildParts() {
    partBox.innerHTML = '';
    partChecks = checks(partBox, '部件', partsOf(f.task).map((p, i) => [p, p, PART_PAL[i % PART_PAL.length]]), f.parts, v => { f.parts = v; drawF(); });
  }
  rebuildParts();
  const sel = (rows, o) => rows.filter(r => (o.phase === 'all' || r.phase === o.phase) && (!o.stage || r.stage === o.stage) && (!o.res || r.res === o.res) && (!o.cam || r.cam === o.cam || (o.cam === 'both' && r.cam !== 'all')) && (!o.part || r.part === o.part));
  function avg(task, o, key) {
    // sum over cameras (for 'both'), mean over (demo, phase)
    const rs = sel(data[task], o);
    if (!rs.length) return null;
    const by = new Map();
    for (const r of rs) { const k = r.demo + '_' + r.phase; by.set(k, (by.get(k) || 0) + r[key]); }
    return mean([...by.values()]);
  }
  let divF;
  function drawF() {
    const task = f.task;
    const stages = [
      [`原始 r${f.res}`, { stage: 'raw', res: f.res }, 'n'],
      ['+ 世界盒/手系裁剪', { stage: 'raw', res: f.res }, 'n_crop'],
      ['32×32 网格 (128)', { stage: 'adapt3r_grid32', res: 128 }, 'n'],
      ['网格 + 裁剪', { stage: 'adapt3r_grid32', res: 128 }, 'n_crop'],
      ['+ xyz-FPS 512（两台合计）', { stage: 'adapt3r_grid32_xyzfps512', res: 128, cam: 'all' }, 'n_crop'],
    ];
    const tr = f.parts.map((p, i) => {
      const ys = stages.map(([, o, key]) => avg(task, { ...o, cam: o.cam || f.cam, phase: f.phase, part: p }, key));
      const y0 = ys[0] || 1;
      const yy = f.mode === 'abs' ? ys : ys.map(v => v == null ? null : v / y0 * 100);
      return { type: 'bar', name: p, x: stages.map(s => s[0]), y: yy, marker: { color: PART_PAL[partsOf(task).indexOf(p) % PART_PAL.length] },
        text: yy.map(v => v == null ? '' : (v >= 100 ? v.toFixed(0) : v.toFixed(1))), textposition: 'outside', hovertemplate: `${p}<br>%{x}: %{y:.2f}<extra></extra>` };
    });
    const lay = { barmode: 'group', yaxis: { title: f.mode === 'abs' ? '平均点数' : '占原始点数 (%)', rangemode: 'tozero' }, xaxis: { tickfont: { size: 11 } }, margin: { l: 60, r: 12, t: 12, b: 60 } };
    if (!divF) divF = plot(c1, tr, lay, 400); else replot(divF, tr, lay);
  }
  drawF();

  // ---- heatmap
  const c2 = card(g, '② 分辨率 × 部件 的点数热力图',
    '看什么：原始点云（未裁剪）里每个部件在 84 / 128 / 256 分辨率下的平均点数。点数随分辨率平方增长（128→256 约 ×4.2），但即便 256 px，针尖也只有个位数；切换“裁剪后”可看到手坐标系裁剪的代价。', { wide: true });
  const tb2 = toolbar(c2);
  const h = { task: 'threading', phase: 'align', cam: 'agentview', key: 'n' };
  select(tb2, '任务', [['threading', 'Threading'], ['square', 'Square']], h.task, v => { h.task = v; drawH(); });
  select(tb2, '阶段', [['reach', 'reach'], ['align', 'align'], ['insert', 'insert'], ['all', '三阶段平均']], h.phase, v => { h.phase = v; drawH(); });
  select(tb2, '相机', Object.entries(CAM_LABEL), h.cam, v => { h.cam = v; drawH(); });
  select(tb2, '点数', [['n', '原始（未裁剪）'], ['n_crop', 'Adapt3R 裁剪后']], h.key, v => { h.key = v; drawH(); });
  let divH;
  function drawH() {
    const task = h.task;
    const parts = partsOf(task);
    const ress = [84, 128, 256];
    const z = parts.map(p => ress.map(r => avg(task, { stage: 'raw', res: r, cam: h.cam, phase: h.phase, part: p }, h.key)));
    const tr = [{ type: 'heatmap', x: ress.map(r => `${r}×${r}`), y: parts, z: z.map(r => r.map(v => v == null ? null : Math.log10(1 + v))), customdata: z,
      text: z.map(r => r.map(v => v == null ? '' : (v >= 100 ? v.toFixed(0) : v.toFixed(1)))), texttemplate: '%{text}', colorscale: 'YlGnBu', reversescale: false, showscale: false,
      hovertemplate: '%{y} @ %{x}<br>平均点数 %{customdata:.1f}<extra></extra>', xgap: 2, ygap: 2 }];
    const lay = { xaxis: { title: '渲染分辨率（颜色 = log10(1+点数)）' }, yaxis: { autorange: 'reversed' }, margin: { l: 110, r: 12, t: 12, b: 50 } };
    const hgt = 120 + parts.length * 36;
    if (!divH) divH = plot(c2, tr, lay, hgt); else { divH.style.height = hgt + 'px'; replot(divH, tr, lay); Plotly.Plots.resize(divH); }
  }
  drawH();

  // ---------- viewer ----------
  heading(root, '原始数据查看器：3D 点云对比', 'data/p2_clouds/*.npz · 同一时刻 r84 / r128 / r256 / Adapt3R 输入，四个视角联动；r84–r256 为未裁剪点云');
  const body = card(root, '选任务 × 示范 × 阶段',
    '看什么：关键点（放大）在不同分辨率下的数量，以及 Adapt3R 实际输入（右下，32×32 网格 + 裁剪）里关键点还剩多少。白球 = 末端 ee_pos。r256 点太多，非关键点随机降采样到 ≤ 24000，<b>关键点全部保留</b>。四个视图的相机联动。', { wide: true });
  note(body, '<b>已修正的标注问题：</b>细部件轮廓上有少量像素（推测是深度图有多重采样 MSAA、分割图没有）被标成“针 / 环沿”，深度却是后面桌面的深度，反投影后成了落在桌面上的“针”点。<code>audit.py</code> 现在把“比同标签邻居远 ≥ 5 cm”的物体像素改标为背景，位置不变；这里的点云和图表都是修正后的数据。详见 E02 REPORT 的“勘误”一节。', 'callout info');
  const tb = toolbar(body);
  const v = { task: 'threading', demo: 0, phase: 'align', color: 'part', focus: 'ee' };
  const keyOf = () => `${v.task}_d${v.demo}_${v.phase}`;
  const demosOf = t => [...new Set(index.clouds.filter(c => c.task === t).map(c => c.demo))].sort();
  const selDemo = el('select');
  const fillDemo = () => { selDemo.innerHTML = ''; demosOf(v.task).forEach(d => selDemo.append(el('option', { value: d }, d))); if (!demosOf(v.task).includes(v.demo)) v.demo = 0; selDemo.value = v.demo; };
  select(tb, '任务', [['threading', 'Threading'], ['square', 'Square']], v.task, x => { v.task = x; fillDemo(); show(); });
  tb.append(el('label', { class: 'ctl' }, '示范', selDemo));
  selDemo.addEventListener('change', () => { v.demo = +selDemo.value; show(); });
  fillDemo();
  select(tb, '阶段', [['reach', 'reach'], ['align', 'align'], ['insert', 'insert']], v.phase, x => { v.phase = x; show(); });
  select(tb, '着色', [['part', 'part_id（部件）'], ['cam', '相机']], v.color, x => { v.color = x; show(); });
  select(tb, '初始视角', [['ee', '聚焦末端附近'], ['all', '整个场景']], v.focus, x => { v.focus = x; show(true); });
  const sz = el('input', { type: 'range', min: 0.5, max: 3, step: 0.1, value: 1 });
  tb.append(el('label', { class: 'ctl slider' }, '点大小', sz));
  const legend = el('div', { class: 'legend' });
  body.append(legend);
  const grid = el('div', { class: 'cols2' });
  body.append(grid);
  const VNAMES = { r84: 'r84（84×84，未裁剪）', r128: 'r128（128×128，未裁剪，Adapt3R/DP3 默认渲染）', r256: 'r256（256×256，未裁剪）', adapt3r: 'Adapt3R 实际输入（32×32 网格，世界盒 + 手系裁剪）' };
  const viewers = {}, stats = {};
  for (const k of Object.keys(VNAMES)) {
    const w = el('div');
    viewers[k] = new CloudViewer(w, { height: 420, title: VNAMES[k] });
    stats[k] = el('div', { class: 'stat' });
    w.append(stats[k]);
    grid.append(w);
  }
  const ks = Object.keys(viewers);
  for (let i = 1; i < ks.length; i++) viewers[ks[0]].link(viewers[ks[i]]);
  sz.addEventListener('input', () => ks.forEach(k => viewers[k].setSizeMul(+sz.value)));
  let first = true;
  async function show(refit = false) {
    const pack = await loadPack(`data/e02/clouds/${keyOf()}.bin`);
    const h = pack.h;
    const pn = h.part_names;
    legend.innerHTML = v.color === 'part'
      ? pn.map((p, i) => `<span><i style="background:${PART_PAL[i % PART_PAL.length]}"></i>${i} ${p}</span>`).join('') + '<span><i style="background:#fff;outline:1px solid #888"></i>ee_pos</span><span>（关键点：放大并加亮）</span>'
      : h.cam_names.map((c, i) => `<span><i style="background:${['#56B4E9', '#E69F00'][i]}"></i>${c}</span>`).join('');
    for (const vh of h.variants) {
      const k = vh.v, n = vh.n;
      const xyz = dequant(pack.get(`${k}_xyz`), vh.lo, vh.hi), flags = pack.get(`${k}_flags`), cam = pack.get(`${k}_cam`);
      const rgb = new Float32Array(n * 3), size = new Float32Array(n);
      const cols = v.color === 'part' ? PART_PAL.map(hexToRgb) : ['#56B4E9', '#E69F00'].map(hexToRgb);
      const bright = c => c.map(x => Math.min(1, x * 0.4 + 0.6));
      const critPart = {}, allPart = {};
      // sparse clouds (the ~1500-point Adapt3R input) get bigger, brighter points so it is visible that they all sit on the table
      const sparse = n < 5000;
      const bgCol = hexToRgb(sparse ? '#c9ced6' : '#8d939c');
      for (let i = 0; i < n; i++) {
        const part = flags[i] & 0x7f, crit = flags[i] & 0x80;
        allPart[pn[part]] = (allPart[pn[part]] || 0) + 1;
        let c = v.color === 'part' ? (part === 0 ? bgCol : cols[part % cols.length]) : cols[cam[i] % 2];
        if (crit) { rgb.set(c, i * 3); size[i] = 9; critPart[pn[part]] = (critPart[pn[part]] || 0) + 1; }
        else { rgb.set(c, i * 3); size[i] = sparse ? (part === 0 ? 3.5 : 4.5) : (part === 0 ? 1.2 : 2.2); }
      }
      const ee = h.ee;
      const focus = v.focus === 'ee' ? { center: ee, radius: 0.18, floor: ee[2] - 0.2 }
        : { center: vh.lo.map((a, i) => (a + vh.hi[i]) / 2), radius: Math.min(1.0, Math.hypot(...vh.hi.map((a, i) => a - vh.lo[i])) / 3), floor: vh.lo[2] };
      viewers[k].setCloud({ xyz, rgb, size }, focus, !(first || refit));
      viewers[k].setMarkers([{ pos: ee, color: '#ffffff', scale: 1 }]);
      stats[k].innerHTML = `显示 ${n.toLocaleString()} / ${vh.n_full.toLocaleString()} 个点 · 关键点 <b>${vh.n_crit}</b>` + (Object.keys(critPart).length ? '（' + Object.entries(critPart).map(([a, b]) => `${a} ${b}`).join(' / ') + '）' : '') +
        (sparse ? `<br>其余：` + Object.entries(allPart).filter(([p]) => !CRIT[v.task].includes(p)).map(([a, b]) => `${a} ${b}`).join(' / ') : '');
    }
    first = false;
  }
  await show();
}
