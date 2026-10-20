// E05: Robo3R thin-structure evaluation
import { fetchJSON, loadPack, el, card, heading, select, checks, toolbar, plot, replot, PAL, fmt, note } from './lib.js';
import { DepthComparer } from './depthcmp.js';

const MODEL_COLOR = { robo3r_wq: '#0072B2', robo3r_woq: '#009E73', pi3: '#D55E00' };
const PX_NAMES = ['1–2 px', '3–4 px', '5–7 px', '8–16 px', '>16 px'];
const PX_KEYS = ['1-2', '3-4', '5-7', '8-16', '>16'];
const MM_KEYS = ['<2', '2-5', '5-10', '10-20', '>20'];
const ALL_METRICS = [['L1 (mm)', 'L1 (mm)'], ['e3 (mm)', '3D 误差 e3 均值 (mm)'], ['|dz| (mm)', '|dz| 均值 (mm)'], ['dz bias (mm)', 'dz 偏差 (mm)'],
  ['acc@5', 'acc@5 mm (%)'], ['acc@10', 'acc@10 mm (%)'], ['rec@5', 'NN 召回@5 mm (%)'], ['rec@10', 'NN 召回@10 mm (%)'], ['recPM@5', 'recPM@5 (%)'],
  ['Chamfer (mm)', 'Chamfer (mm)'], ['objmask%', '物体 mask 命中 (%)'], ['bgfill%', '背景回填 bgfill (%)']];
const SPLIT_METRICS = [['median e3 (mm)', 'e3 中位数 (mm)'], ['|dz|<5mm %', '|dz| < 5 mm (%)'], ['|dz|/z<1% %', '|dz|/z < 1% (%)'], ['rec@5 %', 'NN 召回@5 mm (%)'],
  ['rec@10 %', 'NN 召回@10 mm (%)'], ['obj-offset-removed |dz|<5mm %', '扣除物体整体偏移后 |dz| < 5 mm (%)'], ['obj-offset-removed median |dz| (mm)', '扣除偏移后 |dz| 中位数 (mm)']];
const CURVE_METRICS = [['dz5', '|dz| < 5 mm (%)'], ['dz5free', '|dz| < 5 mm（free silhouette，%）'], ['dzrel', '|dz|/z < 1% (%)'], ['rec5', 'NN 召回@5 mm (%)'], ['rec10', 'NN 召回@10 mm (%)'], ['rec5free', 'NN 召回@5 mm（free，%）']];

export async function init(root) {
  const [census, strata, bgt, curves, imgs, cases] = await Promise.all(['census', 'strata', 'bgt', 'curves', 'images', 'cases'].map(n => fetchJSON(`data/e05/${n}.json`)));
  const tags = strata.tags;
  root.append(el('div', { class: 'lead', html:
    `<b>结论（REPORT §0）</b>
     <ul><li>测试集里几乎没有 &lt; 2 mm 的结构：相机离物体约 1.1 m（fx≈382），1 px ≈ 2.9 mm；物理宽度 &lt; 2 mm 的物体像素只占 0.04%（去掉遮挡碎边后 0.009%）。论文的“1.5 mm”在这里无法定量检验。</li>
     <li>全局指标复现（6.3–6.4 mm），但被桌面主导（82% 有效像素）；物体像素 L1 16.4 mm，3D 误差中位数约 17 mm。</li>
     <li>按像素宽度分层：没有双目那种“悬崖”，而是平缓变差（|dz|&lt;5 mm：1 px 13% → &gt;16 px 28%）；背景回填只占 6–9%。细部形状误差是厘米级。</li></ul>` }));

  heading(root, '结论图', 'gt_census.csv · raw/*_strata.csv · table_*.csv · *_thinpix.npz');
  const g = el('div', { class: 'grid' });
  root.append(g);

  // ---- ① census
  const c1 = card(g, '① 测试集统计：物体像素按宽度分层的占比',
    `看什么：2000 场景 × 2 时刻 × 4 相机共 ${census.n_images} 张图的 GT 统计。按<b>像素宽度</b>看，1–4 px 的像素约占 2.6%（其中大部分是遮挡碎边，free silhouette 只有 0.75%）；按<b>物理宽度</b>看，&lt; 2 mm 只有 0.039%。`);
  const tb1 = toolbar(c1);
  let unit = 'px';
  select(tb1, '分层依据', [['px', '像素宽度'], ['mm', '物理宽度 (mm)']], unit, v => { unit = v; draw1(); });
  let div1;
  function draw1() {
    const px = unit === 'px';
    const x = px ? PX_NAMES : census.mm_bins.map(b => b + ' mm');
    const all = px ? census.px_all : census.mm_all, free = px ? census.px_free : census.mm_free;
    const tr = [{ type: 'bar', x, y: all.map(v => v * 100), name: '全部物体像素', marker: { color: '#0072B2' }, text: all.map(v => (v * 100).toFixed(v < 0.01 ? 3 : 2) + '%'), textposition: 'outside' },
      { type: 'bar', x, y: free.map(v => v * 100), name: '仅 free silhouette（无遮挡）', marker: { color: '#E69F00' }, text: free.map(v => (v * 100).toFixed(v < 0.01 ? 3 : 2) + '%'), textposition: 'outside' }];
    const lay = { barmode: 'group', yaxis: { title: '占物体像素的比例 (%)', type: 'log', range: [-2.5, 2.4] }, margin: { l: 56, r: 12, t: 12, b: 50 } };
    if (!div1) div1 = plot(c1, tr, lay, 380); else replot(div1, tr, lay);
  }
  draw1();
  const c1b = card(g, '② 物体离相机多远：为什么测不了 1.5 mm',
    `看什么：每张图物体深度的中位数分布。中位数 ${fmt(census.z_hist.median)} m（p10 ${fmt(census.z_hist.p10)}，p90 ${fmt(census.z_hist.p90)}），fx 几乎固定在 ${fmt(census.fx_hist.median, 1)} px，所以 1 px ≈ ${fmt(census.mm_per_px, 1)} mm。论文说的 1.5 mm 只有约 0.5 px，在这个测试集里看不到。`);
  const mid = e => e.slice(0, -1).map((v, i) => (v + e[i + 1]) / 2);
  const zx = mid(census.z_hist.edges), fx = census.fx_hist.median;
  plot(c1b, [{ type: 'bar', x: zx, y: census.z_hist.counts, name: '图数', marker: { color: '#0072B2' },
    customdata: zx.map(z => z * 1000 / fx), hovertemplate: '物体深度 %{x:.2f} m：%{y} 张图<br>此处 1 px ≈ %{customdata:.1f} mm<extra></extra>' }],
  { xaxis: { title: `物体深度中位数 (m)；悬停看该深度下 1 px 对应几 mm（fx = ${fmt(fx, 0)} px）` }, yaxis: { title: '图数' }, showlegend: false, margin: { l: 56, r: 12, t: 12, b: 50 },
    shapes: [{ type: 'line', x0: census.z_hist.median, x1: census.z_hist.median, yref: 'paper', y0: 0, y1: 1, line: { dash: 'dot', color: '#d62728' } }],
    annotations: [{ x: census.z_hist.median, yref: 'paper', y: 1, text: `中位数 ${fmt(census.z_hist.median)} m → 1 px ≈ ${fmt(census.mm_per_px, 1)} mm`, showarrow: false, xanchor: 'left', xshift: 6, yshift: -8, font: { size: 11, color: '#d62728' } }] }, 380);

  // ---- ③ strata
  const c2 = card(g, '③ 分层指标：模型 × 指标 × 全部/free × 桌上/桌外',
    '看什么：同一指标随细度的变化。大多数指标是平缓变差，没有悬崖。“桌上 / 桌外”来自 table_offtable_split*.csv（掉在桌外、周围没有 GT 深度的物体误差明显更大）；“全部场景”来自 table_*_px*.csv，两种来源的可选指标不同。free = 无遮挡细边。选“全部模型”时并排显示三个模型。', { wide: true });
  const tb2 = toolbar(c2);
  const s2 = { model: 'all', scope: 'all', subset: 'all', metric: 'bgfill%' };
  const metricSel = el('select');
  const fillMetric = () => {
    const list = s2.scope === 'all' ? ALL_METRICS : SPLIT_METRICS;
    metricSel.innerHTML = '';
    list.forEach(([v, l]) => metricSel.append(el('option', { value: v }, l)));
    if (!list.some(([v]) => v === s2.metric)) s2.metric = list[s2.scope === 'all' ? 11 : 1][0];
    metricSel.value = s2.metric;
  };
  select(tb2, '模型', [['all', '全部模型'], ...Object.entries(tags)], s2.model, v => { s2.model = v; draw2(); });
  select(tb2, '范围', [['all', '全部场景'], ['on-table', '桌上物体'], ['off-table', '桌外物体']], s2.scope, v => { s2.scope = v; fillMetric(); draw2(); });
  select(tb2, '细像素子集', [['all', '全部'], ['free', 'free silhouette']], s2.subset, v => { s2.subset = v; draw2(); });
  tb2.append(el('label', { class: 'ctl' }, '指标', metricSel));
  metricSel.addEventListener('change', () => { s2.metric = metricSel.value; draw2(); });
  fillMetric();
  let div2;
  function value(tag, i) {
    const d = strata.data[tag];
    if (s2.scope === 'all') {
      const t = (s2.subset === 'free' ? d.pxfree : d.px);
      const r = t.find(x => String(x.stratum) === PX_KEYS[i]);
      return r ? r[s2.metric] : null;
    }
    const r = d.offtable.find(x => x.group === s2.scope && x.stratum === PX_KEYS[i] + (s2.subset === 'free' && PX_KEYS[i] !== '>16' ? ' free' : (s2.subset === 'free' ? ' free' : '')));
    return r ? r[s2.metric] : null;
  }
  function draw2() {
    const ms = s2.model === 'all' ? Object.keys(tags) : [s2.model];
    const tr = ms.map(m => ({ type: 'bar', x: PX_NAMES, y: PX_KEYS.map((_, i) => value(m, i)), name: tags[m], marker: { color: MODEL_COLOR[m] },
      hovertemplate: `${tags[m]}<br>%{x}: %{y:.2f}<extra></extra>` }));
    const lab = (s2.scope === 'all' ? ALL_METRICS : SPLIT_METRICS).find(([v]) => v === s2.metric)[1];
    const lay = { barmode: 'group', yaxis: { title: lab }, xaxis: { title: '细像素宽度分层' }, margin: { l: 60, r: 12, t: 12, b: 50 } };
    if (!div2) div2 = plot(c2, tr, lay, 380); else replot(div2, tr, lay);
  }
  draw2();

  // ---- ③ continuous curves
  const c3 = card(g, '④ 连续曲线：指标 vs 局部宽度（1–16 px，20 = >16）',
    '看什么：REPORT §5.4 左图。Robo3R 是平缓斜线（|dz|<5 mm：1 px 13%，4 px 16%，8 px 20%，>16 px 28%），整体基线低是因为 1.1 m 处深度误差是厘米级；π3 零样本整体差很多。与双目的悬崖对比见总览页。', { wide: true });
  const tb3 = toolbar(c3);
  let cm = 'dz5';
  select(tb3, '指标', CURVE_METRICS, cm, v => { cm = v; draw3(); });
  let div3;
  function draw3() {
    const tr = Object.keys(tags).map(m => ({ x: curves.tags[m].w, y: curves.tags[m][cm], name: tags[m], mode: 'lines+markers', line: { color: MODEL_COLOR[m] }, marker: { size: 6 },
      customdata: curves.tags[m].n, hovertemplate: `${tags[m]}<br>宽度 %{x} px · %{y:.1f}%<br>n = %{customdata}<extra></extra>` }));
    const lay = { xaxis: { title: '局部宽度 (px；20 = >16 px)' }, yaxis: { title: CURVE_METRICS.find(c => c[0] === cm)[1], rangemode: 'tozero' }, margin: { l: 56, r: 12, t: 12, b: 50 } };
    if (!div3) div3 = plot(c3, tr, lay, 360); else replot(div3, tr, lay);
  }
  draw3();

  // ---- ④ bg_t
  const c4 = card(g, '⑤ 背景回填 bg_t 直方图',
    'bg_t = (z_pred − z_gt) / (z_bg − z_gt)：0 = 预测正确，1 = 被填成背景深度。看什么：Robo3R 的 ≤4 px 像素在 0 附近有一个峰（|t|&lt;0.25 占 61%），t&gt;0.5（偏背景）只有 6.2%（free 9.2%）；π3 零样本 31%。t&lt;−0.5（比 GT 近很多）主要来自遮挡碎边被填成前景遮挡物的深度。', { wide: true });
  const tb4 = toolbar(c4);
  let grp = 'thin';
  select(tb4, '像素子集', [['thin', '≤4 px 全部'], ['thin_free', '≤4 px，free silhouette'], ['wide', '>16 px（对照）']], grp, v => { grp = v; draw4(); });
  let div4;
  const statBox = el('div', { class: 'stat' });
  function draw4() {
    const ctr = bgt.edges.slice(0, -1).map((v, i) => (v + bgt.edges[i + 1]) / 2);
    const tr = Object.keys(tags).map(m => {
      const d = bgt.tags[m][grp], tot = d.counts.reduce((a, b) => a + b, 0);
      return { type: 'bar', x: ctr, y: d.counts.map(c => c / tot * 100), name: `${tags[m]} (n=${d.n.toLocaleString()})`, marker: { color: MODEL_COLOR[m] }, opacity: 0.6,
        hovertemplate: `${tags[m]}<br>t≈%{x:.2f}: %{y:.2f}%<extra></extra>` };
    });
    const lay = { barmode: 'overlay', xaxis: { title: 't = (z_pred − z_gt)/(z_bg − z_gt)；−2 和 2 处含截断的尾部' }, yaxis: { title: '占比 (%)' }, margin: { l: 56, r: 12, t: 12, b: 50 },
      shapes: [0, 1].map(v => ({ type: 'line', x0: v, x1: v, yref: 'paper', y0: 0, y1: 1, line: { dash: 'dot', color: '#666' } })),
      annotations: [{ x: 0, yref: 'paper', y: 1, text: '正确', showarrow: false, yshift: 8 }, { x: 1, yref: 'paper', y: 1, text: '= 背景', showarrow: false, yshift: 8 }] };
    if (!div4) div4 = plot(c4, tr, lay, 360); else replot(div4, tr, lay);
    statBox.innerHTML = '<table class="t"><tr><th>模型</th><th>像素数</th><th>|t| &lt; 0.25</th><th>t &gt; 0.5（偏背景）</th><th>t &lt; −0.5（偏前景）</th></tr>' +
      Object.keys(tags).map(m => { const d = bgt.tags[m][grp]; return `<tr><td>${tags[m]}</td><td>${d.n.toLocaleString()}</td><td>${(d.frac_mid * 100).toFixed(1)}%</td><td>${(d.frac_gt_p05 * 100).toFixed(1)}%</td><td>${(d.frac_lt_m05 * 100).toFixed(1)}%</td></tr>`; }).join('') + '</table>';
  }
  draw4();
  c4.append(statBox);

  // ---------- viewer ----------
  heading(root, '原始数据查看器：逐图散点 + RGB / GT / 预测 / 误差', 'Robo3R wQpos · 2400 张图；约 40 张（20 最差 + 20 随机）导出了可交互的裁剪');
  const body = card(root, '散点：每个点是一张图',
    '看什么：默认纵轴是<b>该图细像素的 NN@5 mm 漏检率</b>（桌上 free 的 ≤4 px 像素里，5 mm 内找不到预测点的比例）——“最差 20 张”（红色菱形）正是按它挑的，所以红点在图的顶部。切到“整图 point_err”可以看到：论文指标和细像素多少几乎无关。点红色或蓝色菱形（随机 20 张），下方显示 RGB / GT 深度 / 预测深度 / 误差图（以最大的细像素连通域为中心裁剪 200×150 px），黄色外圈 = 细像素（宽度 ≤ 4 px）。灰点没有导出图像，只有预测深度存过的图才在这里。', { wide: true });
  const tbv = toolbar(body);
  let xk = 'n_on', yk = 'miss';
  const XS = { n_on: '≤4 px free 且在桌上的像素数', n_thin: '≤4 px 细像素数（全部）', n_free: '≤4 px 细像素数（free）' };
  const YS = { miss: ['细像素 NN@5 mm 漏检率 (%)', v => v * 100], med_e3_mm: ['细像素 3D 误差中位数 (mm)', v => v], point_err_mm: ['整图 point_err（mm，论文指标）', v => v] };
  const col = Object.fromEntries(imgs.cols.map((c, i) => [c, i]));
  // only images whose prediction was stored have per-thin-pixel numbers
  const R = imgs.rows.filter(r => r[col.pred]);
  select(tbv, '纵轴', Object.entries(YS).map(([k, [l]]) => [k, l]), yk, v => { yk = v; drawS(); });
  select(tbv, '横轴', Object.entries(XS), xk, v => { xk = v; drawS(); });
  let divS;
  const caseNo = c => +c.split('_')[1];
  const caseRows = R.filter(r => r[col.case]).sort((a, b) => (a[col.kind] === b[col.kind] ? 0 : a[col.kind] === 'worst' ? -1 : 1) || caseNo(a[col.case]) - caseNo(b[col.case]));
  function drawS() {
    const [, yf] = YS[yk];
    const mk = (rows0, name, color, sym, size) => {
      const rows = rows0.filter(r => r[col[yk]] != null);
      return {
      type: 'scattergl', mode: 'markers', name, x: rows.map(r => r[col[xk]] + 1), y: rows.map(r => yf(r[col[yk]])),
      marker: { color, symbol: sym, size, opacity: sym === 'circle' ? 0.45 : 0.95, line: { width: sym === 'circle' ? 0 : 1, color: '#fff' } },
      customdata: rows.map(r => [r[col.case], r[col.split], r[col.scene], r[col.frame], r[col.cam], r[col.n_thin], r[col.miss]]),
      hovertemplate: '%{customdata[1]} s%{customdata[2]} f%{customdata[3]} c%{customdata[4]}<br>' + YS[yk][0] + ' %{y:.1f} · 横轴 %{x}<br>%{customdata[0]}<extra></extra>',
      };
    };
    const tr = [mk(R.filter(r => !r[col.case] && r[col.split] === 'notgrip'), 'notgrip', '#9aa1ad', 'circle', 5), mk(R.filter(r => !r[col.case] && r[col.split] === 'grip'), 'grip', '#b8c4a8', 'circle', 5),
      mk(caseRows.filter(r => r[col.kind] === 'worst'), '最差 20（可点）', '#d62728', 'diamond', 11), mk(caseRows.filter(r => r[col.kind] === 'random'), '随机 20（可点）', '#1f77b4', 'diamond', 11)];
    const lay = { xaxis: { title: XS[xk] + ' + 1（对数轴）', type: 'log' }, yaxis: { title: YS[yk][0], rangemode: 'tozero' }, margin: { l: 56, r: 12, t: 12, b: 50 }, hovermode: 'closest' };
    if (!divS) {
      divS = plot(body, tr, lay, 380);
      divS.on('plotly_click', ev => { const p = ev.points[0]; const c = p.customdata?.[0]; if (c) { selCase.value = c; goCase(c); } });
    } else replot(divS, tr, lay);
  }
  drawS();

  const tbc = toolbar(body);
  const selCase = select(tbc, '案例', caseRows.map(r => [r[col.case], `${r[col.case]} · ${r[col.split]} s${r[col.scene]} f${r[col.frame]} c${r[col.cam]} (${r[col.point_err_mm].toFixed(1)} mm)`]), caseRows[0][col.case], v => goCase(v));
  const cmp = new DepthComparer(body, {
    cols: 2, errRange: 20, maxH: 480,
    panels: [
      { id: 'rgb', title: 'RGB', type: 'rgb', layer: 'rgb' },
      { id: 'gt', title: 'GT 深度 (mm)', short: 'GT', type: 'depth', layer: 'gt' },
      { id: 'pred', title: 'Robo3R 预测深度 (mm，尺度对齐)', short: '预测', type: 'depth', layer: 'pred' },
      { id: 'err', title: '误差 = 预测 − GT（仅物体像素）', short: '误差', type: 'err', layer: 'pred', ref: 'gt', maskSeg: true },
    ],
    blend: { a: 'gt', b: 'pred', title: '混合：GT ⇄ 预测', aLabel: 'GT', bLabel: '预测' },
    segNames: ['非物体', '物体', '细像素 (≤4 px)'], segColors: [null, null, '#ffd400'], segLabel: '叠加细像素外圈', focus: [2],
  });
  const info = el('div', { class: 'stat' });
  body.append(info);
  async function goCase(c) {
    const pack = await loadPack(`data/e05/cases/${c}.bin`);
    await cmp.load(pack);
    const r = caseRows.find(x => x[col.case] === c);
    info.innerHTML = `<b>${c}</b>（${r[col.kind] === 'worst' ? '最差：按 on-table free 细像素的 NN@5mm 漏检率排序' : '随机'}）· point_err ${r[col.point_err_mm].toFixed(2)} mm · ≤4 px 像素 ${r[col.n_thin]} 个（桌上 free ${r[col.n_on]}）· NN@5mm 漏检 ${(r[col.miss] * 100).toFixed(0)}%` +
      (r[col.med_e3_mm] != null ? ` · 细像素 e3 中位数 ${r[col.med_e3_mm].toFixed(1)} mm` : '');
  }
  await goCase(caseRows[0][col.case]);
  note(body, '提示：预测深度只在“有细像素的图”上保存过（float16，REPORT §8），所以只能导出这部分图；裁剪窗口取最大的细像素连通域为中心（200×150 px）。', 'callout info');
}
