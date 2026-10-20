// Shared helpers: data loading, DOM builders, Plotly defaults, colour tables.

const jsonCache = new Map();
export function fetchJSON(url) {
  if (!jsonCache.has(url)) {
    jsonCache.set(url, fetch(url).then(r => {
      if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
      return r.json();
    }));
  }
  return jsonCache.get(url);
}

const TYPED = {
  u1: Uint8Array, i1: Int8Array, u2: Uint16Array, i2: Int16Array,
  u4: Uint32Array, i4: Int32Array, f4: Float32Array, f8: Float64Array,
};

async function inflate(resp) {
  const ds = new DecompressionStream('deflate');
  const buf = await new Response(resp.body.pipeThrough(ds)).arrayBuffer();
  return buf;
}

const packCache = new Map();
/** Load a zlib-compressed pack written by viz/build/common.py write_pack. Returns {h, get(name)}. */
export function loadPack(url) {
  if (!packCache.has(url)) {
    packCache.set(url, (async () => {
      const r = await fetch(url);
      if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
      const buf = await inflate(r);
      const hl = new DataView(buf).getUint32(0, true);
      const h = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl)));
      const base = 4 + hl;
      const idx = {};
      for (const a of h.arrays) idx[a.name] = a;
      const get = name => {
        const a = idx[name];
        if (!a) throw new Error(`pack ${url} has no array ${name}`);
        const T = TYPED[a.dtype];
        return new T(buf, base + a.offset, a.length);
      };
      return { h, get, has: n => n in idx };
    })());
  }
  return packCache.get(url);
}

/** Tiny DOM builder: el('div', {class:'x', onclick: fn}, child, 'text', ...) */
export function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'html') e.innerHTML = v;
    else if (k.startsWith('on') && typeof v === 'function') e.addEventListener(k.slice(2), v);
    else if (k === 'style' && typeof v === 'object') Object.assign(e.style, v);
    else e.setAttribute(k, v === true ? '' : v);
  }
  for (const k of kids.flat()) {
    if (k == null || k === false) continue;
    e.append(k.nodeType ? k : document.createTextNode(String(k)));
  }
  return e;
}

/** Section card with a title, a one/two sentence note and a body. */
export function card(parent, title, note, opts = {}) {
  const body = el('div', { class: 'card-body' });
  const c = el('section', { class: 'card' + (opts.wide ? ' wide' : '') },
    el('h3', {}, title), note ? el('p', { class: 'note', html: note }) : null, body);
  parent.append(c);
  return body;
}

export function heading(parent, text, sub) {
  parent.append(el('h2', { class: 'part' }, text, sub ? el('span', {}, sub) : null));
}

/** Labelled <select>. options: [[value,label],...] or [value,...]. */
export function select(parent, label, options, value, onchange) {
  const s = el('select');
  for (const o of options) {
    const [v, l] = Array.isArray(o) ? o : [o, o];
    s.append(el('option', { value: v }, l));
  }
  if (value !== undefined) s.value = value;
  s.addEventListener('change', () => onchange(s.value));
  parent.append(el('label', { class: 'ctl' }, label, s));
  return s;
}

/** Group of checkboxes (multi select). Returns {get()}. */
export function checks(parent, label, options, selected, onchange) {
  const box = el('div', { class: 'ctl checks' }, el('span', { class: 'lbl' }, label));
  const inputs = [];
  for (const o of options) {
    const [v, l, color] = Array.isArray(o) ? o : [o, o];
    const cb = el('input', { type: 'checkbox', value: v });
    cb.checked = selected.includes(v);
    cb.addEventListener('change', () => onchange(inputs.filter(i => i.checked).map(i => i.value)));
    inputs.push(cb);
    box.append(el('label', {}, cb, color ? el('i', { class: 'sw', style: { background: color } }) : null, l));
  }
  parent.append(box);
  return { get: () => inputs.filter(i => i.checked).map(i => i.value), inputs };
}

export function slider(parent, label, min, max, step, value, oninput, fmt = v => v) {
  const out = el('output', {}, fmt(value));
  const r = el('input', { type: 'range', min, max, step, value });
  r.addEventListener('input', () => { out.textContent = fmt(+r.value); oninput(+r.value); });
  parent.append(el('label', { class: 'ctl slider' }, label, r, out));
  return r;
}

export function toolbar(parent) {
  const t = el('div', { class: 'toolbar' });
  parent.append(t);
  return t;
}

export const FONT = 'system-ui, -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif';

export function plotLayout(extra = {}) {
  const dark = matchMedia('(prefers-color-scheme: dark)').matches;
  const fg = dark ? '#d8dbe0' : '#2b2f36';
  const grid = dark ? '#3a3f48' : '#e3e6ea';
  const base = {
    font: { family: FONT, size: 12, color: fg },
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    margin: { l: 56, r: 16, t: 28, b: 48 },
    xaxis: { gridcolor: grid, zerolinecolor: grid, linecolor: grid },
    yaxis: { gridcolor: grid, zerolinecolor: grid, linecolor: grid },
    legend: { orientation: 'h', y: -0.22, font: { size: 11 } },
    hoverlabel: { font: { family: FONT } },
  };
  const out = { ...base, ...extra };
  for (const ax of ['xaxis', 'yaxis', 'xaxis2', 'yaxis2', 'yaxis3']) {
    if (extra[ax]) out[ax] = { ...base.xaxis, ...extra[ax] };
  }
  return out;
}

/** New plot into a fresh div that gets appended to `parent`. Returns the div. */
export function plot(parent, traces, layout = {}, height = 380, cfg = {}) {
  const div = el('div', { class: 'plot', style: { height: height + 'px' } });
  parent.append(div);
  Plotly.newPlot(div, traces, plotLayout(layout), { responsive: true, displaylogo: false, ...cfg });
  return div;
}

export function replot(div, traces, layout = {}) {
  Plotly.react(div, traces, plotLayout(layout), { responsive: true, displaylogo: false });
}

// colour-blind friendly categorical palette (Okabe-Ito based)
export const PAL = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#8c564b', '#7f7f7f',
  '#b2182b', '#1b7837', '#762a83', '#a6761d', '#17becf', '#bcbd22'];

export const mean = a => a.reduce((s, x) => s + x, 0) / (a.length || 1);

export function fmt(v, d = 2) {
  return v == null || Number.isNaN(v) ? '–' : (+v).toFixed(d);
}

/** Resolve after layout so Plotly widths are right when a tab becomes visible. */
export const nextFrame = () => new Promise(r => requestAnimationFrame(() => r()));

export function note(parent, html, cls = 'callout') {
  parent.append(el('div', { class: cls, html }));
}
