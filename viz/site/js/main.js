// Tab router: each page module exports init(container) and is loaded on first activation.
import { el } from './lib.js';

const TABS = [
  ['overview', '总览'],
  ['e01', 'E01 合成采样'],
  ['e02', 'E02 MimicGen 审计'],
  ['e03', 'E03 训练成本'],
  ['e04', 'E04 双目深度探针'],
  ['e05', 'E05 Robo3R 细结构'],
  ['e06', 'E06 深度修复'],
];

const nav = document.getElementById('tabs');
const main = document.getElementById('main');
const pages = {};
const inited = {};

for (const [id, label] of TABS) {
  const b = el('button', { 'data-id': id, onclick: () => { location.hash = id; } }, label);
  nav.append(b);
  pages[id] = el('div', { class: 'page', id: 'page-' + id });
  main.append(pages[id]);
}

async function show(id) {
  if (!pages[id]) id = 'overview';
  for (const [k, p] of Object.entries(pages)) p.classList.toggle('on', k === id);
  for (const b of nav.children) b.classList.toggle('on', b.dataset.id === id);
  if (!inited[id]) {
    inited[id] = true;
    pages[id].append(el('p', { class: 'note' }, '加载中…'));
    try {
      const m = await import(`./${id}.js`);
      pages[id].innerHTML = '';
      await m.init(pages[id]);
    } catch (e) {
      console.error(e);
      pages[id].innerHTML = '';
      pages[id].append(el('div', { class: 'err' }, `页面 ${id} 加载失败：${e.message}`));
    }
  }
  window.dispatchEvent(new Event('resize'));
}

window.addEventListener('hashchange', () => show(location.hash.slice(1)));
show(location.hash.slice(1) || 'overview');
