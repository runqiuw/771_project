// Reusable multi-panel image/depth comparer (E04, E05, E06).
// Panels share one pan/zoom state; hovering reads every layer at the pixel; an A/B slider blends two depth layers.
//
//   const cmp = new DepthComparer(parent, {
//     panels: [{id, title, type: 'ir'|'rgb'|'depth'|'err', layer, ref}],   // err = layer - ref (mm)
//     blend: {a: 'ideal', b: 'stereo', title},                              // optional extra panel + slider
//     cols: 2, segNames: ['背景', ...], segColors: [null, '#ffd400', ...], depthLabel: '深度 (mm)'
//   });
//   cmp.load(pack)   // pack from loadPack(): arrays named after layers; 'seg' is optional (uint8 labels)
import { el } from './lib.js';

const VIRIDIS = [[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137],
  [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37]];

function lut(stops) {
  const out = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255 * (stops.length - 1);
    const k = Math.min(Math.floor(t), stops.length - 2), f = t - k;
    for (let c = 0; c < 3; c++) out[i * 3 + c] = stops[k][c] * (1 - f) + stops[k + 1][c] * f;
  }
  return out;
}
const VIR = lut(VIRIDIS);

export class DepthComparer {
  constructor(parent, opt) {
    // focus: seg labels that get a "放大到" button, e.g. [1, 2, 3]
    this.opt = { cols: 2, segNames: [], segColors: [], errRange: 50, maxH: 460, focus: null, ...opt };
    this.pack = null;
    this.view = { zoom: 1, cx: 0, cy: 0 };
    this.hover = null;
    this.errRange = this.opt.errRange;
    // outline drawn as a ring 2 px outside the mask, so the object's own pixels stay visible
    this.showSeg = true;
    this.blendT = 0;
    this.panels = [...this.opt.panels];
    if (this.opt.blend) this.panels.push({ id: '_blend', title: this.opt.blend.title || '理想 ⇄ 双目 混合', type: 'blend' });
    this.root = el('div', { class: 'dcmp' });
    parent.append(this.root);
    this._toolbar();
    this.grid = el('div', { class: 'dcmp-grid', style: { gridTemplateColumns: `repeat(${this.opt.cols}, minmax(0,1fr))` } });
    this.root.append(this.grid);
    this.readout = el('div', { class: 'dcmp-read' }, '把鼠标移到图上读数；Ctrl + 滚轮缩放（或用上面的“放大到”按钮），拖动平移，双击复位。');
    this.root.append(this.readout);
    for (const p of this.panels) {
      p.canvas = el('canvas', { class: 'dcmp-canvas' });
      p.cap = el('figcaption', {}, p.title);
      this.grid.append(el('figure', {}, p.canvas, p.cap));
      this._bind(p);
    }
    // resizing the canvases changes the grid's own size; deferring a frame avoids a ResizeObserver loop warning
    this.ro = new ResizeObserver(() => requestAnimationFrame(() => { this._size(); this.draw(); }));
    this.ro.observe(this.grid);
  }

  _toolbar() {
    const o = this.opt;
    const tb = el('div', { class: 'toolbar' });
    this.errSel = el('select');
    for (const v of [5, 10, 20, 50, 100, 300]) this.errSel.append(el('option', { value: v }, `±${v} mm`));
    this.errSel.value = String(this.errRange);
    this.errSel.addEventListener('change', () => { this.errRange = +this.errSel.value; this._rebuild(); this._captions(); this.draw(); });
    if (this.panels.some(p => p.type === 'err')) tb.append(el('label', { class: 'ctl' }, '误差色标', this.errSel));
    this.dmin = el('input', { type: 'number', step: 10, class: 'num' });
    this.dmax = el('input', { type: 'number', step: 10, class: 'num' });
    const rng = () => { this._rebuild(); this.draw(); };
    this.dmin.addEventListener('change', rng);
    this.dmax.addEventListener('change', rng);
    if (this.panels.some(p => p.type === 'depth' || p.type === 'blend')) {
      tb.append(el('label', { class: 'ctl' }, '深度色标 (mm)', this.dmin, '–', this.dmax));
    }
    const cb = el('input', { type: 'checkbox' });
    cb.checked = true;
    cb.addEventListener('change', () => { this.showSeg = cb.checked; this.draw(); });
    tb.append(el('label', { class: 'ctl', title: '轮廓画在掩码外 2 px，不盖住物体本身的像素' }, cb, o.segLabel || '勾出分割轮廓（外圈）'));
    this.focusBox = el('span', { class: 'ctl' }, '放大到');
    this.focusBox.append(el('button', { class: 'btn', onclick: () => { this._resetView(); this.draw(); } }, '全图'));
    if (o.focus) {
      for (const k of o.focus) {
        const b = el('button', { class: 'btn', onclick: () => { this.zoomTo(k); } }, o.segNames[k] || `标签 ${k}`);
        if (o.segColors[k]) b.style.borderColor = o.segColors[k];
        this.focusBox.append(b);
      }
    }
    tb.append(this.focusBox);
    if (o.blend) {
      this.blendOut = el('output', {}, '0%');
      const r = el('input', { type: 'range', min: 0, max: 100, step: 1, value: 0 });
      r.addEventListener('input', () => {
        this.blendT = +r.value / 100;
        this.blendOut.textContent = Math.round(this.blendT * 100) + '%';
        this._blend();
        this.draw();
      });
      this.blendRange = r;
      tb.append(el('label', { class: 'ctl slider' }, o.blend.aLabel || 'A', r, o.blend.bLabel || 'B', this.blendOut));
    }
    this.root.append(tb);
  }

  _bind(p) {
    const c = p.canvas;
    c.addEventListener('wheel', e => {
      // plain wheel scrolls the page; Ctrl/⌘ + wheel (also trackpad pinch) zooms
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      const g = this._geom(p);
      const rect = c.getBoundingClientRect();
      const mx = (e.clientX - rect.left) * g.dpr, my = (e.clientY - rect.top) * g.dpr;
      const ix = (mx - g.cw / 2) / g.s + this.view.cx, iy = (my - g.ch / 2) / g.s + this.view.cy;
      const z = Math.min(60, Math.max(1, this.view.zoom * Math.pow(1.002, -e.deltaY)));
      const s2 = g.fit * z;
      this.view.zoom = z;
      this.view.cx = ix - (mx - g.cw / 2) / s2;
      this.view.cy = iy - (my - g.ch / 2) / s2;
      this._clamp();
      this.draw();
    }, { passive: false });
    let drag = null;
    c.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY }; c.setPointerCapture(e.pointerId); c.classList.add('drag'); });
    c.addEventListener('pointerup', () => { drag = null; c.classList.remove('drag'); });
    c.addEventListener('pointermove', e => {
      const g = this._geom(p);
      const rect = c.getBoundingClientRect();
      if (drag) {
        this.view.cx -= (e.clientX - drag.x) * g.dpr / g.s;
        this.view.cy -= (e.clientY - drag.y) * g.dpr / g.s;
        drag = { x: e.clientX, y: e.clientY };
        this._clamp();
      }
      const mx = (e.clientX - rect.left) * g.dpr, my = (e.clientY - rect.top) * g.dpr;
      const ix = Math.floor((mx - g.cw / 2) / g.s + this.view.cx), iy = Math.floor((my - g.ch / 2) / g.s + this.view.cy);
      this.hover = ix >= 0 && iy >= 0 && ix < this.W && iy < this.H ? { x: ix, y: iy } : null;
      this._read();
      this.draw();
    });
    c.addEventListener('pointerleave', () => { this.hover = null; this.draw(); });
    c.addEventListener('dblclick', () => { this._resetView(); this.draw(); });
  }

  _geom(p) {
    const dpr = window.devicePixelRatio || 1;
    const cw = p.canvas.width, ch = p.canvas.height;
    const fit = Math.min(cw / this.W, ch / this.H);
    return { dpr, cw, ch, fit, s: fit * this.view.zoom };
  }

  _clamp() {
    this.view.cx = Math.min(this.W, Math.max(0, this.view.cx));
    this.view.cy = Math.min(this.H, Math.max(0, this.view.cy));
  }

  _resetView() { this.view = { zoom: 1, cx: this.W / 2, cy: this.H / 2 }; }

  /** Zoom so that the object with seg label k fills ~1/10 of the view width, centred on its centroid. */
  zoomTo(k) {
    const st = this.segStats?.[k];
    if (!st) return;
    const win = Math.min(this.W, Math.max(48, st.width * 10));
    this.view = { zoom: Math.min(60, Math.max(1, this.W / win)), cx: st.cx, cy: st.cy };
    this._clamp();
    this.draw();
  }

  _segStats() {
    this.segStats = {};
    if (!this.seg) return;
    const W = this.W, s = this.seg, acc = {};
    for (let i = 0; i < s.length; i++) {
      const k = s[i];
      if (!k) continue;
      const a = acc[k] ||= { n: 0, sx: 0, sy: 0, y0: 1e9, y1: -1 };
      const y = (i / W) | 0;
      a.n++; a.sx += i % W; a.sy += y;
      if (y < a.y0) a.y0 = y;
      if (y > a.y1) a.y1 = y;
    }
    // width ≈ area / vertical extent (objects here are long and roughly vertical)
    for (const [k, a] of Object.entries(acc)) {
      this.segStats[k] = { cx: a.sx / a.n, cy: a.sy / a.n, width: a.n / Math.max(1, a.y1 - a.y0 + 1) };
    }
  }

  _size() {
    if (!this.pack) return;
    const dpr = window.devicePixelRatio || 1;
    const colW = this.grid.clientWidth / this.opt.cols - 8;
    const ch = Math.min(colW * this.H / this.W, this.opt.maxH);
    for (const p of this.panels) {
      p.canvas.style.height = ch + 'px';
      p.canvas.width = Math.max(10, Math.round(p.canvas.clientWidth * dpr));
      p.canvas.height = Math.max(10, Math.round(ch * dpr));
    }
  }

  async load(pack, meta = {}) {
    this.pack = pack;
    this.meta = meta;
    this.W = pack.h.w;
    this.H = pack.h.h;
    this.layers = {};
    for (const a of pack.h.arrays) this.layers[a.name] = pack.get(a.name);
    this.seg = this.layers.seg || null;
    // default depth colour range from the first depth-like layer (ideal if present): 1st..99th percentile
    const ref = this.layers.ideal || this.layers.gt || this.layers[this.panels.find(p => p.type === 'depth')?.layer];
    if (ref) {
      const v = [];
      for (let i = 0; i < ref.length; i += 7) if (ref[i] > 0) v.push(ref[i]);
      v.sort((a, b) => a - b);
      if (v.length) {
        this.dmin.value = Math.floor(v[Math.floor(v.length * 0.01)] / 10) * 10;
        this.dmax.value = Math.ceil(v[Math.floor(v.length * 0.99)] / 10) * 10;
      }
    }
    this._resetView();
    this._size();
    this._rebuild();
    this._segStats();
    this._outline();
    this._captions();
    this.draw();
  }

  _captions() {
    for (const p of this.panels) {
      if (!p.cap) continue;
      p.cap.textContent = p.type === 'err' ? `${p.title}（蓝 −${this.errRange} … 白 0 … 红 +${this.errRange} mm；深灰 = 无效）` : p.title;
    }
  }

  _imgFor(p) {
    const W = this.W, H = this.H, n = W * H;
    const id = new ImageData(W, H);
    const d = id.data;
    const L = this.layers;
    if (p.type === 'ir') {
      const a = L[p.layer];
      const smp = [];
      for (let i = 0; i < n; i += 5) smp.push(a[i]);
      smp.sort((x, y) => x - y);
      const lo = smp[Math.floor(smp.length * 0.01)], hi = Math.max(lo + 1, smp[Math.floor(smp.length * 0.995)]);
      for (let i = 0, j = 0; i < n; i++, j += 4) {
        d[j] = d[j + 1] = d[j + 2] = Math.max(0, Math.min(255, (a[i] - lo) * 255 / (hi - lo)));
        d[j + 3] = 255;
      }
    } else if (p.type === 'rgb') {
      const a = L[p.layer];
      for (let i = 0, j = 0; i < n; i++, j += 4) { d[j] = a[i * 3]; d[j + 1] = a[i * 3 + 1]; d[j + 2] = a[i * 3 + 2]; d[j + 3] = 255; }
    } else if (p.type === 'depth') {
      const a = L[p.layer], lo = +this.dmin.value, hi = +this.dmax.value, sc = 255 / Math.max(1, hi - lo);
      for (let i = 0, j = 0; i < n; i++, j += 4) {
        const v = a[i];
        if (v === 0) { d[j] = d[j + 1] = d[j + 2] = 0; } else {
          const k = Math.min(255, Math.max(0, Math.round((v - lo) * sc))) * 3;
          d[j] = VIR[k]; d[j + 1] = VIR[k + 1]; d[j + 2] = VIR[k + 2];
        }
        d[j + 3] = 255;
      }
    } else if (p.type === 'err') {
      const a = L[p.layer], b = L[p.ref], R = this.errRange, sg = p.maskSeg ? this.seg : null;
      for (let i = 0, j = 0; i < n; i++, j += 4) {
        d[j + 3] = 255;
        if (a[i] === 0 || b[i] === 0 || (sg && !sg[i])) { d[j] = d[j + 1] = d[j + 2] = 28; continue; }
        const t = Math.max(-1, Math.min(1, (a[i] - b[i]) / R));
        if (t < 0) { const f = -t; d[j] = 255 - f * (255 - 33); d[j + 1] = 255 - f * (255 - 102); d[j + 2] = 255 - f * (255 - 172); }
        else { d[j] = 255 - t * (255 - 178); d[j + 1] = 255 - t * (255 - 24); d[j + 2] = 255 - t * (255 - 43); }
      }
    }
    return id;
  }

  _rebuild() {
    if (!this.pack) return;
    this.imgs = {};
    for (const p of this.panels) {
      if (p.type === 'blend') continue;
      this.imgs[p.id] = this._imgFor(p);
      const cv = document.createElement('canvas');
      cv.width = this.W; cv.height = this.H;
      cv.getContext('2d').putImageData(this.imgs[p.id], 0, 0);
      p.off = cv;
    }
    if (this.opt.blend) {
      const b = this.opt.blend;
      this.blendA = this._imgFor({ type: 'depth', layer: b.a });
      this.blendB = this._imgFor({ type: 'depth', layer: b.b });
      const bp = this.panels.find(p => p.type === 'blend');
      bp.off = document.createElement('canvas');
      bp.off.width = this.W; bp.off.height = this.H;
      this._blend();
    }
  }

  _blend() {
    if (!this.opt.blend) return;
    const bp = this.panels.find(p => p.type === 'blend');
    const out = new ImageData(this.W, this.H), a = this.blendA.data, b = this.blendB.data, t = this.blendT;
    for (let i = 0; i < out.data.length; i++) out.data[i] = a[i] * (1 - t) + b[i] * t;
    bp.off.getContext('2d').putImageData(out, 0, 0);
  }

  _outline() {
    this.segCanvas = null;
    if (!this.seg) return;
    const W = this.W, H = this.H, s = this.seg, cols = this.opt.segColors;
    const id = new ImageData(W, H);
    const rgb = cols.map(c => {
      if (!c) return null;
      const t = document.createElement('canvas').getContext('2d');
      t.fillStyle = c; t.fillRect(0, 0, 1, 1);
      return t.getImageData(0, 0, 1, 1).data;
    });
    // ring = pixels at Chebyshev distance exactly 2 from label k: leaves a 1 px gap and never covers the object
    const dilate = (m, r) => {
      const t = new Uint8Array(W * H), o = new Uint8Array(W * H);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        let v = 0;
        for (let d = -r; d <= r && !v; d++) { const xx = x + d; if (xx >= 0 && xx < W) v = m[y * W + xx]; }
        t[y * W + x] = v;
      }
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        let v = 0;
        for (let d = -r; d <= r && !v; d++) { const yy = y + d; if (yy >= 0 && yy < H) v = t[yy * W + x]; }
        o[y * W + x] = v;
      }
      return o;
    };
    for (let k = 1; k < rgb.length; k++) {
      if (!rgb[k]) continue;
      const m = new Uint8Array(W * H);
      let any = false;
      for (let i = 0; i < m.length; i++) if (s[i] === k) { m[i] = 1; any = true; }
      if (!any) continue;
      const d1 = dilate(m, 1), d2 = dilate(m, 2);
      for (let i = 0; i < m.length; i++) {
        if (d2[i] && !d1[i]) { const j = i * 4; id.data[j] = rgb[k][0]; id.data[j + 1] = rgb[k][1]; id.data[j + 2] = rgb[k][2]; id.data[j + 3] = 230; }
      }
    }
    this.segCanvas = document.createElement('canvas');
    this.segCanvas.width = W; this.segCanvas.height = H;
    this.segCanvas.getContext('2d').putImageData(id, 0, 0);
  }

  draw() {
    if (!this.pack) return;
    for (const p of this.panels) {
      if (!p.off) continue;
      const c = p.canvas, ctx = c.getContext('2d'), g = this._geom(p);
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.fillStyle = '#111';
      ctx.fillRect(0, 0, c.width, c.height);
      ctx.imageSmoothingEnabled = false;
      ctx.setTransform(g.s, 0, 0, g.s, g.cw / 2 - this.view.cx * g.s, g.ch / 2 - this.view.cy * g.s);
      ctx.drawImage(p.off, 0, 0);
      if (this.showSeg && this.segCanvas) ctx.drawImage(this.segCanvas, 0, 0);
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      if (this.hover) {
        const sx = g.cw / 2 + (this.hover.x + 0.5 - this.view.cx) * g.s, sy = g.ch / 2 + (this.hover.y + 0.5 - this.view.cy) * g.s;
        ctx.strokeStyle = 'rgba(255,60,60,.9)';
        ctx.lineWidth = Math.max(1, g.dpr);
        ctx.beginPath();
        ctx.moveTo(sx - 9 * g.dpr, sy); ctx.lineTo(sx + 9 * g.dpr, sy);
        ctx.moveTo(sx, sy - 9 * g.dpr); ctx.lineTo(sx, sy + 9 * g.dpr);
        ctx.stroke();
      }
    }
  }

  _read() {
    const h = this.hover;
    if (!h) return;
    const i = h.y * this.W + h.x, L = this.layers, parts = [];
    const hdr = this.pack.h;
    parts.push(`像素 (${h.x}, ${h.y})` + (hdr.x0 != null ? ` · 全图 (${h.x + hdr.x0}, ${h.y + hdr.y0})` : ''));
    for (const p of this.panels) {
      if (p.type === 'depth') {
        const v = L[p.layer][i];
        parts.push(`${p.short || p.title}: ${v ? v + ' mm' : '无效'}`);
      } else if (p.type === 'err') {
        const a = L[p.layer][i], b = L[p.ref][i];
        parts.push(`${p.short || p.title}: ${a && b ? (a - b > 0 ? '+' : '') + (a - b) + ' mm' : '–'}`);
      } else if (p.type === 'ir') parts.push(`${p.short || p.title}: ${L[p.layer][i]}`);
      else if (p.type === 'rgb') parts.push(`RGB (${L[p.layer][i * 3]},${L[p.layer][i * 3 + 1]},${L[p.layer][i * 3 + 2]})`);
    }
    if (this.seg) {
      const k = this.seg[i];
      parts.push('掩码: ' + (this.opt.segNames[k] ?? k));
    }
    this.readout.textContent = parts.join('  ·  ');
  }

  destroy() { this.ro.disconnect(); this.root.remove(); }
}
