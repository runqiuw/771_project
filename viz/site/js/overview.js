// Overview: cross-experiment "correct rate vs pixel width" and the loss funnel
import { fetchJSON, el, card, heading, select, checks, toolbar, plot, replot, PAL, fmt, mean } from './lib.js';

const EXPS = [
  ['e01', 'E01 合成采样', '均匀 FPS 给细结构多少点，加权采样器改变什么？', '1–10 mm 圆柱在 N=128 时只有约 3 个点；≤2 mm 的结构上限由传感决定。'],
  ['e02', 'E02 MimicGen 审计', 'Adapt3R/DP3 管线在采样前是否保住关键几何？', 'Threading 针/环沿在 32×32 网格 + 手系裁剪后 ≈ 0 点；瓶颈在采样之前。'],
  ['e03', 'E03 训练成本', '一次 P4 训练在本机要多少 GPU 小时？', '缩减设置约 8.7 h；完整设置约 67 GPU 小时。'],
  ['e04', 'E04 双目深度探针', '本机能否跑真实感双目深度；细结构丢多少？', '丢失由像素宽度决定（≤4.5 px 丢光，约 6 px 过半）；丢掉的像素被背景填平。'],
  ['e05', 'E05 Robo3R 细结构', 'Robo3R 能否恢复细结构？', '测试集几乎没有 <2 mm 的结构；没有悬崖，但误差是厘米级。'],
  ['e06', 'E06 深度修复', '深度修复模型能否救回双目丢掉的细结构？', '没有模型救得回 <6 px；背景填平更彻底；仅被动 + FoundationStereo 可用。'],
];
// default: one line per idea (raw stereo, best learned stereo); the rest are opt-in so the chart stays readable
const E06_DEFAULT = ['raw', 'fs_vits_full'];
const E05_LINES = { wq: ['robo3r_wq', 'E05 Robo3R wQpos', 'dz5', '#6a3d9a', 'solid'], wqfree: ['robo3r_wq', 'E05 Robo3R wQpos（free 细边）', 'dz5free', '#6a3d9a', 'dot'], pi3: ['pi3', 'E05 π3 零样本', 'dz5', '#999', 'solid'] };
const E06_LABEL = { raw: '原始 SGM 7×7', fill: 'hole filling', fs_vits_full: 'FoundationStereo ViT-S', fs_vitl_half: 'FoundationStereo ViT-L 1/2', cdm_s518: 'CDM 518', swindr_tile: 'SwinDRNet 切块', swindr_full: 'SwinDRNet 整帧', guided: 'filling + guided filter', sgm5: 'SGM 5×5', sgm3: 'SGM 3×3' };
const E06_COLOR = { raw: '#0072B2', fill: '#009E73', fs_vits_full: '#D55E00', fs_vitl_half: '#b2182b', cdm_s518: '#CC79A7', swindr_tile: '#a6761d', swindr_full: '#E69F00', guided: '#7fcdb5', sgm5: '#56B4E9', sgm3: '#9bd0f0' };

export async function init(root) {
  const [e04, e05c, e06, e01, e02] = await Promise.all([fetchJSON('data/e04/summary.json'), fetchJSON('data/e05/curves.json'), fetchJSON('data/e06/summary.json'),
    fetchJSON('data/e01/sweep.json'), fetchJSON('data/e02/counts.json')]);
  const rows06 = e06.rows.map(r => Object.fromEntries(e06.cols.map((c, i) => [c, r[i]])));

  root.append(el('div', { class: 'lead', html:
    '<b>一句话：</b>细结构（1–2 mm 级）在三个环节都会丢点——传感（双目深度，由像素宽度决定）、管线裁剪（Adapt3R 的 32×32 网格 + 手坐标系裁剪）、采样（FPS 把点按几何范围而不是点密度分配）；而且深度修复模型救不回传感丢失的部分。下面两张图把它们放在一起，点击卡片进入各实验页。' }));
  const gcards = el('div', { class: 'grid' });
  root.append(gcards);
  for (const [id, t, q, c] of EXPS) {
    gcards.append(el('section', { class: 'card', style: { cursor: 'pointer' }, onclick: () => { location.hash = id; } },
      el('h3', {}, t), el('p', { class: 'note' }, q), el('p', { style: { margin: 0 } }, c)));
  }

  heading(root, '总览图', '三个实验的“正确率 vs 像素宽度”，和“损失漏斗”');
  const g = el('div', { class: 'grid' });
  root.append(g);

  // ------- chart 1
  const c1 = card(g, '① 正确率 vs 圆柱/物体的像素宽度：E04 双目 × E05 Robo3R × E06 修复方法',
    '看什么：双目（黑色）和修复方法（彩色，默认只画 FoundationStereo，其余在勾选框里）都是 S 形“悬崖”——约 6 px 以下几乎为 0，≥ 8 px 才恢复，没有方法把悬崖往左推；Robo3R（紫色）没有悬崖，是平缓斜线但基线低（厘米级误差）。<b>注意</b>：判据略有不同——E04/E06 = 圆柱掩码内 |深度误差| &lt; 5 mm 的比例，E05 = 物体像素 |dz| &lt; 5 mm 的比例（相机距离 1.1 m，E04/E06 为 0.3–0.6 m），所以只能比较形状，不能直接比较高度。灰色区域 &lt; 6 px。', { wide: true });
  const tb1 = toolbar(c1);
  const e06groups = [...new Set(rows06.map(r => r.config))];
  const GL = { D415: 'D415 有源', D415_passive: 'D415 被动', D405_active: 'D405 有源', D405_passive: 'D405 被动' };
  const st = { e04: 'D415_disp256', e06: 'D415', sel: E06_DEFAULT.slice(), robo: ['wq'] };
  select(tb1, 'E04 配置', [...new Set(e04.rows.map(r => r.config))].map(c => [c, c]), st.e04, v => { st.e04 = v; draw1(); });
  select(tb1, 'E06 配置', e06groups.map(c => [c, GL[c] || c]), st.e06, v => { st.e06 = v; draw1(); });
  checks(c1, 'E06 方法', Object.keys(E06_LABEL).map(m => [m, E06_LABEL[m], E06_COLOR[m]]), st.sel, v => { st.sel = v; draw1(); });
  checks(c1, 'E05', Object.entries(E05_LINES).map(([k, l]) => [k, l[1].replace('E05 ', ''), l[3]]), st.robo, v => { st.robo = v; draw1(); });
  let div1;
  function draw1() {
    const tr = [];
    const r4 = e04.rows.filter(r => r.config === st.e04).sort((a, b) => a.width_px - b.width_px);
    tr.push({ x: r4.map(r => r.width_px), y: r4.map(r => r.frac_mask_correct), name: `E04 双目 ${st.e04}`, mode: 'lines+markers', line: { color: '#000', width: 3 }, marker: { size: 9, symbol: 'x', color: '#000' },
      customdata: r4.map(r => [r.dist, r.diam_mm]), hovertemplate: `<b>E04 ${st.e04}</b><br>%{customdata[0]} m · %{customdata[1]} mm · %{x:.1f} px<br>mask-correct %{y:.2f}<extra></extra>` });
    for (const m of st.sel) {
      const rs = rows06.filter(r => r.config === st.e06 && r.method === m).sort((a, b) => a.width_px - b.width_px);
      if (!rs.length) continue;
      tr.push({ x: rs.map(r => r.width_px), y: rs.map(r => r.frac_correct), name: `E06 ${E06_LABEL[m]}`, mode: 'lines+markers', line: { color: E06_COLOR[m], width: 1.4 }, marker: { size: 5 },
        customdata: rs.map(r => [r.dist, r.diam_mm]), hovertemplate: `<b>E06 ${E06_LABEL[m]}</b> (${GL[st.e06]})<br>%{customdata[0]} m · %{customdata[1]} mm · %{x:.1f} px<br>correct %{y:.2f}<extra></extra>` });
    }
    {
      for (const [tag, name, key, col, dash] of st.robo.map(k => E05_LINES[k])) {
        const c = e05c.tags[tag];
        const pts = c.w.map((w, i) => [w, c[key][i]]).filter(p => p[1] != null);
        tr.push({ x: pts.map(p => p[0]), y: pts.map(p => p[1] / 100), name, mode: 'lines+markers', line: { color: col, width: 3, dash }, marker: { size: 6, symbol: 'diamond' },
          hovertemplate: `<b>${name}</b><br>%{x} px (20 = >16)<br>|dz|<5 mm: %{y:.2f}<extra></extra>` });
      }
    }
    const lay = { xaxis: { title: '宽度 (px，对数轴；E05 的 20 = >16 px)', type: 'log', range: [Math.log10(0.7), Math.log10(30)], tickvals: [1, 2, 3, 4, 6, 8, 12, 16, 20], ticktext: ['1', '2', '3', '4', '6', '8', '12', '16', '≥16'] },
      yaxis: { title: '正确率（|误差| < 5 mm 的比例）', range: [-0.03, 1.03] }, margin: { l: 56, r: 12, t: 12, b: 50 }, legend: { orientation: 'v', x: 1.01, font: { size: 11 } },
      shapes: [{ type: 'rect', xref: 'x', yref: 'paper', x0: 0.7, x1: 6, y0: 0, y1: 1, fillcolor: 'rgba(120,120,120,.12)', line: { width: 0 }, layer: 'below' }] };
    if (!div1) div1 = plot(c1, tr, lay, 480); else replot(div1, tr, lay);
  }
  draw1();

  // ------- chart 2: three losses, each measured in its own experiment (deliberately not multiplied)
  const c2 = card(g, '② 三个环节各丢多少（各自实测，不相乘）',
    '看什么：三张小图分别来自三个实验、三种场景（SAPIEN 圆柱 / MimicGen 针和环 / 合成圆柱），每张只说明自己那一环的损失有多大。它们不是同一条管线的连续测量，所以<b>不把保留率相乘</b>。', { wide: true });
  const row = el('div', { class: 'cols3' });
  c2.append(row);
  const mini = (title, note, takeaway) => {
    const box = el('div');
    box.append(el('h3', {}, title), el('p', { class: 'note', html: note }));
    const p = el('div');
    box.append(p, el('p', { class: 'takeaway', html: takeaway }));
    row.append(box);
    return p;
  };
  const cnt = task => e02[task].rows.map(r => ({ demo: r[0], phase: r[1], t: r[2], res: r[3], cam: r[4], stage: r[5], part: r[6], n: r[7], n_crop: r[8] }));
  const mlay = extra => ({ margin: { l: 50, r: 8, t: 8, b: 44 }, legend: { orientation: 'h', y: -0.28, font: { size: 10.5 } }, ...extra });

  // (a) sensing: E04 D415 active, mask-correct by distance x diameter
  const s4 = e04.rows.filter(r => r.config === 'D415_disp256');
  const dists4 = [...new Set(s4.map(r => r.dist))].sort((a, b) => a - b);
  const pick4 = (d, dm) => s4.find(r => r.dist === d && r.diam_mm === dm);
  plot(mini('传感（E04 · D415 有源双目）', '圆柱掩码内深度误差 &lt; 5 mm 的比例；每组是一个相机距离。',
    `1 mm 圆柱在每个距离都 ≈ 0（${dists4.map(d => fmt(pick4(d, 1)?.frac_mask_correct)).join(' / ')}）；2 mm 只在 0.3 m 保住约一半。`),
  [1, 2, 5].map((dm, i) => ({ type: 'bar', name: `${dm} mm`, x: dists4.map(d => d + ' m'), y: dists4.map(d => pick4(d, dm)?.frac_mask_correct ?? null), marker: { color: ['#ffbf00', '#00a5c0', '#d6409f'][i] },
    customdata: dists4.map(d => pick4(d, dm)?.width_px), hovertemplate: `${dm} mm @ %{x}：%{y:.2f}（宽 %{customdata:.1f} px）<extra></extra>` })),
  mlay({ barmode: 'group', yaxis: { title: '正确率', range: [0, 1] } }), 280);

  // (b) pipeline: E02 Threading insert, agentview, raw 128 vs Adapt3R input (grid32 + crops)
  const t2 = cnt('threading');
  const m2 = (part, stage, key) => mean(t2.filter(r => r.phase === 'insert' && r.cam === 'agentview' && r.res === 128 && r.stage === stage && r.part === part).map(r => r[key]));
  const parts2 = [['needle', '针'], ['needle_tip', '针尖'], ['ring_rim', '环沿']];
  const raw2 = parts2.map(([p]) => m2(p, 'raw', 'n')), in2 = parts2.map(([p]) => m2(p, 'adapt3r_grid32', 'n_crop'));
  plot(mini('管线裁剪（E02 · Adapt3R 默认）', 'Threading 插入阶段、场景相机：128×128 原始点 vs Adapt3R 实际输入（32×32 网格 + 世界盒 + 手系裁剪），5 条示范平均。',
    `针 ${fmt(raw2[0], 1)} → <b>${fmt(in2[0], 1)}</b> 点，环沿 ${fmt(raw2[2], 1)} → <b>${fmt(in2[2], 1)}</b> 点：关键几何在采样之前就没了。`),
  [{ type: 'bar', name: '原始 128×128', x: parts2.map(p => p[1]), y: raw2, marker: { color: '#8d939c' }, text: raw2.map(v => fmt(v, 1)), textposition: 'outside', hovertemplate: '%{x} 原始：%{y:.1f} 点<extra></extra>' },
    { type: 'bar', name: 'Adapt3R 输入', x: parts2.map(p => p[1]), y: in2, marker: { color: '#D55E00' }, text: in2.map(v => fmt(v, 1)), textposition: 'outside', hovertemplate: '%{x} Adapt3R 输入：%{y:.2f} 点<extra></extra>' }],
  mlay({ barmode: 'group', yaxis: { title: '平均点数', range: [0, Math.max(...raw2) * 1.2] } }), 280);

  // (c) sampling: E01 1 mm cylinder, N = 512, cov_vis per sampler
  const samp3 = [['fps_xyz', '均匀 FPS'], ['camera_quota', '相机名额'], ['weighted_fps_max', '加权 max'], ['weighted_fps_hier', '分层加权'], ['oracle_critical', 'oracle']];
  const cell = s => e01.cells.find(c => c.d === 1 && c.sampler === s && c.N === 512);
  const cov3 = samp3.map(([s]) => cell(s)?.cov_vis ?? null);
  plot(mini('采样（E01 · 合成场景）', '1 mm 圆柱、N = 512：可见关键点在 5 mm 内被采到的比例 cov_vis（8 个场景平均）。',
    `均匀 FPS 只覆盖 <b>${fmt(cov3[0])}</b>；把预算往细结构倾斜（分层加权 ${fmt(cov3[3])}）就能补回来——这一环是采样器能管的。`),
  [{ type: 'bar', x: samp3.map(s => s[1]), y: cov3, marker: { color: ['#0072B2', '#009E73', '#E69F00', '#D55E00', '#000000'] }, text: cov3.map(v => fmt(v)), textposition: 'outside', hovertemplate: '%{x}：cov_vis %{y:.2f}<extra></extra>' }],
  mlay({ showlegend: false, yaxis: { title: 'cov_vis', range: [0, 1.1] } }), 280);
}
