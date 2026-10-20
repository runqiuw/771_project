// E03: training cost calibration + cost calculator
import { fetchJSON, el, card, heading, select, toolbar, plot, replot, PAL, fmt, slider } from './lib.js';

// REPORT §3.2: steady-state s/batch (batch 64), pos-FPS, 100 demos
const SPB = [[128, 0.152], [512, 0.179], [2048, 0.310]];
const SAMPLES_PER_DEMO = 223115 / 1000;   // REPORT §3.4: 1000 demos = 223,115 samples (100 demos = 22,046)
const BATCH = 64;
const SEC_PER_ROLLOUT = 50;               // REPORT §3.4 assumption (failed rollouts measured 59–67 s)
const STARTUP_MIN = 3.5, FINAL_EVAL_STARTUP_MIN = 2;
const GATE_TOTAL = 24, GATE_RUN = 8;

export function spb(N) {
  if (N <= SPB[0][0]) return SPB[0][1];
  for (let i = 0; i < SPB.length - 1; i++) {
    const [a, ya] = SPB[i], [b, yb] = SPB[i + 1];
    if (N <= b) return ya + (yb - ya) * (N - a) / (b - a);
  }
  return SPB[SPB.length - 1][1];
}

/** GPU hours of one run, following REPORT §3.4. */
export function runCost({ demos, epochs, N, evalEvery, evalRollouts, finalRollouts }) {
  const batches = Math.round(demos * SAMPLES_PER_DEMO / BATCH);
  const train = batches * spb(N) * epochs / 3600;
  const nEval = evalEvery > 0 ? Math.floor(epochs / evalEvery) : 0;
  const midEval = nEval * evalRollouts * SEC_PER_ROLLOUT / 3600;
  const finalEval = finalRollouts > 0 ? (finalRollouts * SEC_PER_ROLLOUT / 3600 + FINAL_EVAL_STARTUP_MIN / 60) : 0;
  const startup = STARTUP_MIN / 60;
  return { batches, train, midEval, finalEval, startup, total: train + midEval + finalEval + startup };
}

const PRESETS = {
  full: ['完整：1000 demo · 102 epoch · 每 10 epoch 做 10 次 rollout', { demos: 1000, epochs: 102, evalEvery: 10, evalRollouts: 10, finalRollouts: 0 }],
  A: ['缩减 A：100 demo · 102 epoch · 最后 50 次 rollout', { demos: 100, epochs: 102, evalEvery: 0, evalRollouts: 0, finalRollouts: 50 }],
  B: ['缩减 B：1000 demo · 20 epoch · 最后 50 次', { demos: 1000, epochs: 20, evalEvery: 0, evalRollouts: 0, finalRollouts: 50 }],
  C: ['缩减 C：200 demo · 50 epoch · 最后 50 次', { demos: 200, epochs: 50, evalEvery: 0, evalRollouts: 0, finalRollouts: 50 }],
};

export async function init(root) {
  const logs = await fetchJSON('data/e03/logs.json');
  root.append(el('div', { class: 'lead', html:
    `<b>结论（REPORT §0）</b>
     <ul><li>100 条示范（22,046 样本，batch 64，345 batch/epoch）：稳定后 1.13 min/epoch（0.197 s/batch），显存峰值约 2.3 GB（N=2048 约 3.1 GB），数据加载在这个规模下不是瓶颈；每次 rollout 约 62 s。</li>
     <li>P4 完整设置（1000 demo、102 epoch，N=128/512/2048 各一个 run）约 <b>67 GPU 小时</b>，超过 R6 的 24 h 门槛，N=2048 单个 run 也超过 8 h；缩减设置约 8.7–15 h。</li>
     <li>顺带观察：三个 N 在同一 seed 下前两个短 epoch 的训练 loss 五位有效数字上相同（0.36683/0.36686/0.36686 → 0.11269），说明训练早期点云 token 对损失几乎没影响。</li></ul>` }));

  calculator(root);

  heading(root, '测量数据', 'runs/E03_train_cost/logs/ · train.log、gpu.csv（WSL 内 Adapt3R 训练，RTX 4060 Laptop 8 GB）');
  const g = el('div', { class: 'grid' });
  root.append(g);

  // the logs only hold one mean loss per epoch (2 epochs), so a table says more than a 2-point line chart
  const c1 = card(g, '① 每个测量 run 一行：loss 与速度',
    '看什么：日志里只有每个 epoch 的平均 loss（共 2 个 epoch）。pos-FPS 的三个 N 在同一 seed 下 loss 五位有效数字相同（0.36683/0.36686/0.36686 → 0.11269），说明训练早期点云 token 对损失几乎没有影响；速度见 ③。');
  const fromLog0 = Object.fromEntries(logs.runs.map(r => [r.name, r.s_per_batch_from_log]));
  c1.append(el('table', { class: 't', html:
    '<tr><th>run</th><th>epoch 0 loss</th><th>epoch 1 loss</th><th>s/batch（日志斜率）</th></tr>' +
    logs.runs.map(r => `<tr><td>${r.label}</td>${[0, 1].map(e => `<td>${fmt(r.losses.find(l => l.epoch === e)?.loss, 5)}</td>`).join('')}<td>${fmt(fromLog0[r.name], 3)}</td></tr>`).join('') }));

  // ---- GPU series
  const c2 = card(g, '② GPU 利用率和显存时间序列（nvidia-smi，2 s 采样）',
    '看什么：训练时 GPU 忙时利用率约 79%，显存占用 4575 MiB（其中桌面等基线 2239 MiB，所以训练本身约 2.3 GB）；N=2048 约 5368 MiB（+3.1 GB）。评估（rollout）阶段 GPU 同样是 CPU 渲染 + 小模型，利用率起伏大。', { wide: true });
  const tb2 = toolbar(c2);
  const gpuNames = Object.keys(logs.gpu);
  const lab = n => (logs.runs.find(r => r.name === n)?.label) || (n === 'p3_eval_n100ep2' ? 'rollout 评估（5 次）' : n);
  let gsel = gpuNames[0];
  select(tb2, '运行', gpuNames.map(n => [n, lab(n)]), gsel, v => { gsel = v; draw2(); });
  let div2;
  const kp = el('div', { class: 'stat' });
  function draw2() {
    const d = logs.gpu[gsel];
    const tr = [{ x: d.t, y: d.util, name: 'GPU 利用率 (%)', mode: 'lines', line: { color: '#0072B2', width: 1.5 }, yaxis: 'y' },
      { x: d.t, y: d.mem_mib, name: '显存 (MiB)', mode: 'lines', line: { color: '#D55E00', width: 2 }, yaxis: 'y2' }];
    const lay = { xaxis: { title: '时间 (s)' }, yaxis: { title: '利用率 (%)', range: [0, 105] }, yaxis2: { title: '显存 (MiB)', overlaying: 'y', side: 'right', showgrid: false, rangemode: 'tozero' },
      margin: { l: 56, r: 60, t: 12, b: 50 }, legend: { orientation: 'h', y: -0.25 } };
    if (!div2) div2 = plot(c2, tr, lay, 340); else replot(div2, tr, lay);
    const busy = d.util.filter(u => u > 20);
    kp.textContent = `峰值显存 ${Math.max(...d.mem_mib)} MiB（空闲基线 ${Math.min(...d.mem_mib)} MiB）· 峰值利用率 ${Math.max(...d.util)}% · 利用率 > 20% 时平均 ${busy.length ? (busy.reduce((a, b) => a + b, 0) / busy.length).toFixed(0) : '–'}%`;
  }
  draw2();
  c2.append(kp);

  // ---- bar s/batch
  const c3 = card(g, '③ N 对 s/batch',
    '看什么：REPORT §3.2 的稳定 s/batch（pos-FPS，每 epoch 只跑 150 batch）。N=128 → 512 只慢 18%，N=2048 慢到 2×，显存 +0.8 GB。右侧小点 = 从 train.log 进度条反算的斜率（秒级分辨率，仅作交叉核对）。');
  const fromLog = Object.fromEntries(logs.runs.map(r => [r.name, r.s_per_batch_from_log]));
  const cats = ['N=128', 'N=512', 'N=2048', '默认（feat，N=512）'];
  const rep = [0.152, 0.179, 0.310, 0.197];
  const lg = [fromLog.p3_speed_pos_N128, fromLog.p3_speed_pos_N512, fromLog.p3_speed_pos_N2048, fromLog.p3_adapt3r_dp_n100];
  plot(c3, [{ type: 'bar', x: cats, y: rep, name: 'REPORT §3.2', marker: { color: ['#0072B2', '#0072B2', '#0072B2', '#999'] }, text: rep.map(v => v.toFixed(3) + ' s'), textposition: 'outside',
    hovertemplate: '%{x}: %{y:.3f} s/batch (%{customdata:.1f} it/s)<extra></extra>', customdata: rep.map(v => 1 / v) },
  { type: 'scatter', mode: 'markers', x: cats, y: lg, name: 'train.log 斜率', marker: { symbol: 'diamond', size: 10, color: '#E69F00' }, hovertemplate: '日志斜率 %{y:.3f} s/batch<extra></extra>' }],
  { yaxis: { title: 's / batch', rangemode: 'tozero', range: [0, 0.37] }, margin: { l: 56, r: 12, t: 12, b: 60 }, legend: { orientation: 'h', y: -0.28 } }, 380);

}

// ---------- cost calculator (first thing on the page: it is what this experiment is for) ----------
function calculator(root) {
  heading(root, '成本计算器','公式照 REPORT §3.4：GPU 小时 = batch/epoch × s/batch(N) × epoch + rollout 时间 + 启动');
  const body = card(root, '拖动参数，实时计算 GPU 小时（三个 run：N=128 / 512 / 2048）',
    `公式：<code>batch/epoch = demos × ${SAMPLES_PER_DEMO.toFixed(3)} / 64</code>；<code>训练 h = batch/epoch × s/batch(N) × epoch / 3600</code>；<code>rollout h = 次数 × ${SEC_PER_ROLLOUT} s / 3600</code>（成功的会更短，失败的实测 62 s）；另加每个 run 启动 ${STARTUP_MIN} min 和最终评估启动 ${FINAL_EVAL_STARTUP_MIN} min。s/batch 取 §3.2 三个实测点（N=128/512/2048），中间 N 线性插值（未实测）。红线 = R6 的 24 GPU 小时门槛（三个 run 合计），橙线 = 单个 run 8 h。`, { wide: true });
  const st = { demos: 1000, epochs: 102, N: 512, evalEvery: 10, evalRollouts: 10, finalRollouts: 0 };
  const tb = toolbar(body);
  const sliders = {};
  const mk = (key, label, min, max, step, f = v => v) => { sliders[key] = slider(tb, label, min, max, step, st[key], v => { st[key] = v; drawC(); }, f); };
  const presetSel = select(tb, '预设（REPORT §3.4 表）', [['', '自定义'], ...Object.entries(PRESETS).map(([k, [l]]) => [k, l])], '', k => {
    if (!k) return;
    Object.assign(st, PRESETS[k][1]);
    for (const [kk, s] of Object.entries(sliders)) { s.value = st[kk]; s.dispatchEvent(new Event('input')); }
  });
  mk('demos', 'demo 数', 50, 1000, 10);
  mk('epochs', 'epoch', 1, 200, 1);
  mk('N', 'N（点数，仅用于“单个 run”卡片）', 128, 2048, 64);
  mk('evalEvery', '训练中每 k epoch 评估（0 = 不评估）', 0, 50, 1);
  mk('evalRollouts', '每次评估 rollout 数', 0, 50, 1);
  mk('finalRollouts', '最终评估 rollout 数', 0, 200, 5);
  const kpis = el('div', { class: 'kpis' });
  body.append(kpis);
  let divC;
  function drawC() {
    const Ns = [128, 512, 2048];
    const costs = Ns.map(N => runCost({ ...st, N }));
    const total = costs.reduce((a, c) => a + c.total, 0);
    const one = runCost(st);
    const names = ['N=128', 'N=512', 'N=2048', '三个 run 合计'];
    const parts = [['训练', 'train', '#0072B2'], ['训练中 rollout', 'midEval', '#009E73'], ['最终 rollout', 'finalEval', '#E69F00'], ['启动', 'startup', '#999999']];
    const tr = parts.map(([name, key, color]) => ({ type: 'bar', name, marker: { color }, x: names, y: [...costs.map(c => c[key]), costs.reduce((a, c) => a + c[key], 0)],
      hovertemplate: `${name}: %{y:.2f} h<extra></extra>` }));
    const maxY = Math.max(total, 30) * 1.12;
    const lay = { barmode: 'stack', yaxis: { title: 'GPU 小时', range: [0, maxY] }, margin: { l: 56, r: 12, t: 12, b: 50 },
      shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: GATE_TOTAL, y1: GATE_TOTAL, line: { color: '#d62728', width: 2, dash: 'dash' } },
        { type: 'line', xref: 'paper', x0: 0, x1: 0.74, y0: GATE_RUN, y1: GATE_RUN, line: { color: '#E69F00', width: 2, dash: 'dot' } }],
      annotations: [{ xref: 'paper', x: 1, y: GATE_TOTAL, text: '24 h 门槛（R6，合计）', showarrow: false, yshift: 10, xanchor: 'right', font: { color: '#d62728' } },
        { xref: 'paper', x: 0.01, y: GATE_RUN, text: '8 h（单个 run）', showarrow: false, yshift: 10, xanchor: 'left', font: { color: '#b57400' } }] };
    if (!divC) divC = plot(body, tr, lay, 420); else replot(divC, tr, lay);
    const ok = total <= GATE_TOTAL;
    kpis.innerHTML = '';
    kpis.append(
      kpi(`${costs[0].batches.toLocaleString()}`, 'batch / epoch'),
      kpi(`${one.total.toFixed(1)} h`, `单个 run（N=${st.N}，s/batch ${spb(st.N).toFixed(3)}）`, one.total > GATE_RUN ? 'over' : 'ok'),
      kpi(`${total.toFixed(1)} h`, '三个 run 合计', ok ? 'ok' : 'over'),
      kpi(ok ? '门槛内' : `超出 ${(total - GATE_TOTAL).toFixed(1)} h`, '相对 24 h 门槛', ok ? 'ok' : 'over'),
      kpi(`${(total / 24).toFixed(1)} 天`, '连续占满 GPU 的天数'));
  }
  const kpi = (v, l, cls = '') => el('div', { class: 'kpi ' + cls }, el('b', {}, v), el('span', {}, l));
  drawC();
}
