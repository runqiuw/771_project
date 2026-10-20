// three.js point-cloud viewer with per-point colour and size (used by E01 and E02).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { el } from './lib.js';

const VS = `
attribute float size; attribute vec3 color; varying vec3 vColor; uniform float uScale;
void main(){ vColor = color; vec4 mv = modelViewMatrix * vec4(position,1.0);
  gl_PointSize = size * uScale; gl_Position = projectionMatrix * mv; }`;
const FS = `
varying vec3 vColor;
void main(){ vec2 c = gl_PointCoord - 0.5; if (dot(c,c) > 0.25) discard; gl_FragColor = vec4(vColor,1.0); }`;

export class CloudViewer {
  constructor(parent, { height = 520, title = '' } = {}) {
    this.root = el('div', { class: 'cloud', style: { height: height + 'px' } });
    this.label = el('div', { class: 'cloud-label' }, title);
    this.root.append(this.label);
    parent.append(this.root);
    this.scene = new THREE.Scene();
    this.scene.background = null;
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.001, 50);
    this.camera.up.set(0, 0, 1);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(window.devicePixelRatio || 1);
    this.root.append(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = false;
    // plain wheel scrolls the page; zoom only with Ctrl/⌘ held (capture phase runs before OrbitControls' own listener)
    this.root.addEventListener('wheel', e => { this.controls.enableZoom = e.ctrlKey || e.metaKey; }, { capture: true, passive: true });
    this.root.append(el('div', { class: 'cloud-hint' }, '拖动旋转 · 右键平移 · Ctrl + 滚轮缩放'));
    this.mat = new THREE.ShaderMaterial({ vertexShader: VS, fragmentShader: FS, uniforms: { uScale: { value: window.devicePixelRatio || 1 } } });
    this.points = null;
    this.markers = new THREE.Group();
    this.helpers = new THREE.Group();
    this.scene.add(this.markers, this.helpers);
    this.sizeMul = 1;
    this.peers = [];
    this._syncing = false;
    this.controls.addEventListener('change', () => { this.render(); this._syncPeers(); });
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(this.root);
    this.resize();
  }

  resize() {
    const w = this.root.clientWidth, h = this.root.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.render();
  }

  /** cloud: {xyz: Float32Array(3n), rgb: Float32Array(3n) 0..1, size: Float32Array(n)}; focus: {center:[x,y,z], radius} */
  setCloud(cloud, focus, keepView = false) {
    if (this.points) { this.scene.remove(this.points); this.points.geometry.dispose(); }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(cloud.xyz, 3));
    g.setAttribute('color', new THREE.BufferAttribute(cloud.rgb, 3));
    this.baseSize = cloud.size;
    this.sizeAttr = new THREE.BufferAttribute(new Float32Array(cloud.size), 1);
    g.setAttribute('size', this.sizeAttr);
    this._applySize();
    this.points = new THREE.Points(g, this.mat);
    this.points.frustumCulled = false;
    this.scene.add(this.points);
    this.focus = focus;
    this._helpers(focus);
    if (!keepView) this.fit();
    this.render();
  }

  _helpers(f) {
    this.helpers.clear();
    const c = f.center, r = f.radius;
    const grid = new THREE.GridHelper(r * 4, 16, 0x888888, 0xbbbbbb);
    grid.rotation.x = Math.PI / 2;
    grid.position.set(c[0], c[1], f.floor ?? c[2] - r);
    grid.material.transparent = true;
    grid.material.opacity = 0.35;
    const axes = new THREE.AxesHelper(r * 0.35);
    axes.position.set(c[0] - r, c[1] - r, f.floor ?? c[2] - r);
    this.helpers.add(grid, axes);
  }

  setMarkers(list) {
    this.markers.clear();
    const r = (this.focus?.radius ?? 0.2) * 0.04;
    for (const m of list) {
      const s = new THREE.Mesh(new THREE.SphereGeometry(r * (m.scale || 1), 16, 12), new THREE.MeshBasicMaterial({ color: m.color || '#e00' }));
      s.position.set(...m.pos);
      this.markers.add(s);
    }
    this.render();
  }

  setSizeMul(v) { this.sizeMul = v; this._applySize(); this.render(); }

  _applySize() {
    if (!this.sizeAttr) return;
    const a = this.sizeAttr.array;
    for (let i = 0; i < a.length; i++) a[i] = this.baseSize[i] * this.sizeMul;
    this.sizeAttr.needsUpdate = true;
  }

  fit() {
    const f = this.focus;
    if (!f) return;
    const c = new THREE.Vector3(...f.center);
    const d = f.radius * 3.2;
    this.camera.position.set(c.x + d * 0.55, c.y - d * 0.8, c.z + d * 0.55);
    this.controls.target.copy(c);
    this.camera.near = d * 0.01;
    this.camera.far = d * 40;
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this.render();
    this._syncPeers();
  }

  link(other) {
    this.peers.push(other);
    other.peers.push(this);
  }

  _syncPeers() {
    if (this._syncing) return;
    for (const p of this.peers) {
      p._syncing = true;
      p.camera.position.copy(this.camera.position);
      p.camera.up.copy(this.camera.up);
      p.controls.target.copy(this.controls.target);
      p.camera.near = this.camera.near; p.camera.far = this.camera.far;
      p.camera.updateProjectionMatrix();
      p.controls.update();
      p.render();
      p._syncing = false;
    }
  }

  render() { this.renderer.render(this.scene, this.camera); }
  destroy() { this.ro.disconnect(); this.renderer.dispose(); this.root.remove(); }
}

export function dequant(q, lo, hi) {
  const n = q.length / 3, out = new Float32Array(q.length);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 3; k++) out[i * 3 + k] = lo[k] + (q[i * 3 + k] / 65535) * (hi[k] - lo[k]);
  }
  return out;
}

export function hexToRgb(hex) {
  const c = new THREE.Color(hex);
  return [c.r, c.g, c.b];
}
