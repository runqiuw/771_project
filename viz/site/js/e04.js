// E04: stereo depth probe (SAPIEN StereoDepthSensor)
import { fetchJSON, loadPack, el, card, heading, select, toolbar, plot, PAL, fmt, note } from './lib.js';
import { DepthComparer } from './depthcmp.js';

export const CFG_LABEL = {
  D415_disp128: 'D415 有源 · max_disp 128', D415_disp256: 'D415 有源 · max_disp 256',
  D415_disp256_nonoise: 'D415 有源 · 关红外噪声', D405_active: 'D405 几何 + 借用散斑',
  D405_passive: 'D405 被动',
};

export async function init(root) {
  const [sum, index] = await Promise.all([fetchJSON('data/e04/summary.json'), fetchJSON('data/e04/index.json')]);
  const rows = sum.rows;
  root.append(el('div', { class: 'lead', html:
    `<b>结论（REPORT §0）</b>：SAPIEN 3 的 <code>StereoDepthSensor</code> 在本机 RTX 4060 上能跑（约 75–100 ms/帧）。有源（D415 散斑）双目下，
     圆柱在深度图里的<b>像素宽度</b>决定了它是否存活：≤ 4.5 px 基本全丢（0–10%），6–7 px 约 50%，≥ 7.6 px 为 76–94%。
     丢失的方式是<b>被背景填平</b>（中位误差 +87 到 +160 mm），不是留下空洞。被动双目几乎不丢，但会把物体加粗约 2 倍（强依赖我们的纹理和光照，不要当定量结论）。` }));

  heading(root, '结论图', 'summary.csv · 每个点 = 一个 (配置, 距离, 直径)，5 帧平均');
  const g = el('div', { class: 'grid' });
  root.append(g);
  const configs = [...new Set(rows.map(r => r.config))];
  // markers only: each point is an independent (config, distance, diameter) cell; joining them across distances made zig-zags
  const SYM = { 1: 'circle', 2: 'square', 5: 'diamond' };
  // the max_disp-128 / 0.3 m cell fails for a range reason, not a width reason: drawn hollow and annotated
  const outOfRange = r => r.config === 'D415_disp128' && r.dist === 0.3;
  const mk = ykey => configs.map((c, i) => {
    const rs = rows.filter(r => r.config === c).sort((a, b) => a.width_px - b.width_px);
    return {
      type: 'scatter', mode: 'markers', name: CFG_LABEL[c] || c, x: rs.map(r => r.width_px), y: rs.map(r => r[ykey]),
      marker: { color: rs.map(r => outOfRange(r) ? 'rgba(0,0,0,0)' : PAL[i]), size: 10, symbol: rs.map(r => SYM[r.diam_mm] || 'circle'),
        line: { width: 1.5, color: PAL[i] }, opacity: c.includes('passive') ? 0.75 : 0.95 },
      customdata: rs.map(r => [r.dist, r.diam_mm, r.retention, r.frac_mask_correct, r.med_err_mm]),
      hovertemplate: `<b>${CFG_LABEL[c] || c}</b><br>距离 %{customdata[0]} m · 直径 %{customdata[1]} mm · 宽度 %{x:.1f} px<br>` +
        `保留率 %{customdata[2]:.2f} · 掩码正确率 %{customdata[3]:.2f}<br>中位误差 %{customdata[4]:.0f} mm<extra></extra>`,
    };
  });
  const xax = { title: '圆柱在深度图中的宽度 (px, 对数轴)', type: 'log', tickvals: [1, 2, 3, 4.5, 6, 8, 12, 16], ticktext: ['1', '2', '3', '4.5', '6', '8', '12', '16'] };
  const shape6 = [{ type: 'rect', xref: 'x', yref: 'paper', x0: 1, x1: 6, y0: 0, y1: 1, fillcolor: 'rgba(120,120,120,.12)', line: { width: 0 }, layer: 'below' }];
  const oor = rows.find(r => r.config === 'D415_disp128' && r.dist === 0.3 && r.diam_mm === 5);
  const annOOR = key => oor ? [{ x: Math.log10(oor.width_px), y: oor[key], text: 'max_disp 128 @ 0.3 m：视差超出搜索范围<br>（整个场景失效，与宽度无关）', showarrow: true, arrowhead: 2, ax: -80, ay: -50, font: { size: 10.5 }, align: 'right' }] : [];
  const symNote = '形状 = 直径（○ 1 mm、□ 2 mm、◇ 5 mm），颜色 = 配置；悬停看距离。';
  plot(card(g, '保留率 vs 像素宽度',
    `看什么：点数保留率 = 双目反投影后落在圆柱上的点数 / 理想深度的点数。有源配置都落在同一条 S 曲线上，转折在 6–8 px（≈ 7×7 匹配窗口）；D405 被动会超过 1，说明物体被加粗。${symNote}`),
  mk('retention'), { xaxis: xax, yaxis: { title: '保留率 (stereo / ideal)', rangemode: 'tozero' }, shapes: shape6, annotations: annOOR('retention'), margin: { l: 56, r: 12, t: 12, b: 48 }, legend: { orientation: 'h', y: -0.3 } }, 400);
  plot(card(g, '掩码内深度正确率 vs 像素宽度',
    `看什么：圆柱分割掩码里，双目深度与理想深度相差 &lt; 5 mm 的像素比例。灰色区域 &lt; 6 px。有源在 4.5 px 以下几乎为 0；D405 被动在近距离 1–2 mm 仍有 0.94–1.00。${symNote}`),
  mk('frac_mask_correct'), { xaxis: xax, yaxis: { title: '掩码正确率 (|err| < 5 mm)', range: [-0.03, 1.03] }, shapes: shape6, annotations: annOOR('frac_mask_correct'), margin: { l: 56, r: 12, t: 12, b: 48 }, legend: { orientation: 'h', y: -0.3 } }, 400);

  heading(root, '原始数据查看器：深度对比器', 'runs/E04_stereo_depth_probe/frames_f0.npz · 第 0 帧，裁剪到圆柱附近');
  const body = card(root, '红外图 / 理想深度 / 双目深度 / 误差图',
    '看什么：默认是主结果 <b>D415 有源 0.45 m</b>：圆柱从左到右依次是 5、2、1 mm（外圈轮廓：黄 1 mm、青 2 mm、粉 5 mm，画在圆柱外 2 px，不盖住圆柱本身）。点 <b>“放大到 1 mm / 2 mm”</b> 看细圆柱：误差图里它们是一条<b>红线</b>（双目比理想远 ≈ 被桌面深度填平），5 mm 圆柱基本是白的（正确）。拖动<b>滑块</b>在理想和双目之间切换，细圆柱会消失。四张图同步缩放和平移，悬停读出 mm。', { wide: true });
  const tb = toolbar(body);
  const cfgs = [...new Set(index.scenes.map(s => s.config))];
  const dists = c => index.scenes.filter(s => s.config === c).map(s => s.dist).sort((a, b) => a - b);
  let cfg = cfgs.includes('D415_disp256') ? 'D415_disp256' : cfgs[0], dist = 0.45;
  const selC = select(tb, '配置', cfgs.map(c => [c, CFG_LABEL[c] || c]), cfg, v => { cfg = v; fillDist(); go(); });
  const selD = el('select');
  tb.append(el('label', { class: 'ctl' }, '距离 (m)', selD));
  const fillDist = () => {
    selD.innerHTML = '';
    for (const d of dists(cfg)) selD.append(el('option', { value: d }, d));
    if (!dists(cfg).includes(dist)) dist = dists(cfg)[0];
    selD.value = dist;
  };
  selD.addEventListener('change', () => { dist = +selD.value; go(); });
  fillDist();
  const cmp = new DepthComparer(body, {
    cols: 2,
    panels: [
      { id: 'ir', title: '左红外图', short: '红外', type: 'ir', layer: 'ir' },
      { id: 'ideal', title: '理想深度 (mm)', short: '理想', type: 'depth', layer: 'ideal' },
      { id: 'stereo', title: '双目深度 (SGM, mm)', short: '双目', type: 'depth', layer: 'stereo' },
      { id: 'err', title: '误差 = 双目 − 理想', short: '误差', type: 'err', layer: 'stereo', ref: 'ideal' },
    ],
    blend: { a: 'ideal', b: 'stereo', title: '混合：理想 ⇄ 双目', aLabel: '理想', bLabel: '双目' },
    segNames: ['背景/桌面', '1 mm 圆柱', '2 mm 圆柱', '5 mm 圆柱'],
    segColors: [null, '#ffd400', '#00e5ff', '#ff4fd8'], segLabel: '显示圆柱外圈轮廓', focus: [1, 2, 3],
  });
  const info = el('div', { class: 'stat' });
  body.append(info);
  async function go() {
    const key = `${cfg}_${dist}`;
    const pack = await loadPack(`data/e04/scenes/${key}.bin`);
    await cmp.load(pack);
    const rs = rows.filter(r => r.config === cfg && r.dist === dist).sort((a, b) => a.diam_mm - b.diam_mm);
    info.innerHTML = `<table class="t"><tr><th>直径</th><th>宽度 px</th><th>理想点数</th><th>双目点数</th><th>保留率</th><th>掩码正确率</th><th>中位误差 mm</th></tr>` +
      rs.map(r => `<tr><td>${r.diam_mm} mm</td><td>${fmt(r.width_px, 1)}</td><td>${r.n_on_ideal}</td><td>${r.n_on_stereo}</td><td>${fmt(r.retention)}</td><td>${fmt(r.frac_mask_correct)}</td><td>${fmt(r.med_err_mm, 1)}</td></tr>`).join('') + '</table>';
  }
  await go();
  note(body, '提示：<code>D415_disp128</code> 在 0.3 m 时视差超出搜索范围（&gt;128 px），整个场景失效（5 mm 圆柱误差 +437 mm），这是 REPORT §4.1 记录的现象。', 'callout info');
}
