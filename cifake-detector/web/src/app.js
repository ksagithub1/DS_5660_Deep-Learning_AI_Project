(() => {
'use strict';
const D = JSON.parse(document.getElementById('data').textContent);
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'];
const pct = (v, d = 1) => (v * 100).toFixed(d) + '%';
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const sleep = ms => new Promise(r => setTimeout(r, ms));
const frame = () => new Promise(r => requestAnimationFrame(() => setTimeout(r, 0)));
function toast(msg, ms = 3200) { const t = $('#toast'); t.textContent = msg; t.hidden = false; clearTimeout(toast.h); toast.h = setTimeout(() => t.hidden = true, ms); }

// ------------------------------------------------------------------ samples
const SB = Uint8Array.from(atob(D.samples.b64), c => c.charCodeAt(0));
const NS = D.samples.y.length;
const sampleU8 = i => SB.subarray(i * 3072, (i + 1) * 3072);

// ------------------------------------------------------------------ colour maps
const INF = [[0,0,4],[22,11,57],[66,10,104],[106,23,110],[147,38,103],[188,55,84],[221,81,58],[243,118,27],[252,165,10],[246,215,70],[252,255,164]];
const LUT = (() => { const l = new Uint8ClampedArray(256 * 3); for (let i = 0; i < 256; i++) { const v = i / 255 * (INF.length - 1), k = Math.min(INF.length - 2, Math.floor(v)), f = v - k; for (let c = 0; c < 3; c++) l[i * 3 + c] = INF[k][c] * (1 - f) + INF[k + 1][c] * f; } return l; })();
function divColor(v) { // -1..1  blue..neutral..orange, readable on both themes
  const a = Math.min(1, Math.abs(v)); const n = [128, 128, 128];
  const t = v < 0 ? [70, 140, 255] : [255, 110, 60];
  return n.map((c, i) => c + (t[i] - c) * a);
}

// ------------------------------------------------------------------ canvas helpers
function drawU8(cv, u8, size = 32) {
  const ctx = cv.getContext('2d'); const im = ctx.createImageData(size, size);
  for (let i = 0; i < size * size; i++) { im.data[i * 4] = u8[i * 3]; im.data[i * 4 + 1] = u8[i * 3 + 1]; im.data[i * 4 + 2] = u8[i * 3 + 2]; im.data[i * 4 + 3] = 255; }
  ctx.putImageData(im, 0, 0);
}
function sampleBilinear(map, h, w, y, x) { // y,x in [0,1] pixel-centre coords
  const fy = Math.max(0, Math.min(h - 1, y * h - 0.5)), fx = Math.max(0, Math.min(w - 1, x * w - 0.5));
  const y0 = Math.floor(fy), x0 = Math.floor(fx), y1 = Math.min(h - 1, y0 + 1), x1 = Math.min(w - 1, x0 + 1), dy = fy - y0, dx = fx - x0;
  return map[y0 * w + x0] * (1 - dy) * (1 - dx) + map[y0 * w + x1] * (1 - dy) * dx + map[y1 * w + x0] * dy * (1 - dx) + map[y1 * w + x1] * dy * dx;
}
function drawOverlay(cv, u8, map, h, w, opacity) {
  const S = cv.width, ctx = cv.getContext('2d'), im = ctx.createImageData(S, S);
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const sy = Math.floor(y * 32 / S), sx = Math.floor(x * 32 / S), si = (sy * 32 + sx) * 3;
    const v = Math.max(0, Math.min(1, sampleBilinear(map, h, w, (y + .5) / S, (x + .5) / S)));
    const a = opacity * Math.pow(v, 0.7), k = Math.round(v * 255) * 3, o = (y * S + x) * 4;
    const g = (u8[si] + u8[si + 1] + u8[si + 2]) / 3; // desaturate base so the heatmap reads
    for (let c = 0; c < 3; c++) { const base = u8[si + c] * 0.55 + g * 0.45; im.data[o + c] = base * (1 - a) + LUT[k + c] * a; }
    im.data[o + 3] = 255;
  }
  ctx.putImageData(im, 0, 0);
}
function drawMap(cv, map, h, w, diverging = false) {
  cv.width = w; cv.height = h; const ctx = cv.getContext('2d'), im = ctx.createImageData(w, h);
  for (let i = 0; i < h * w; i++) {
    const c = diverging ? divColor(map[i]) : [LUT[Math.round(Math.max(0, Math.min(1, map[i])) * 255) * 3], LUT[Math.round(Math.max(0, Math.min(1, map[i])) * 255) * 3 + 1], LUT[Math.round(Math.max(0, Math.min(1, map[i])) * 255) * 3 + 2]];
    im.data.set([c[0], c[1], c[2], 255], i * 4);
  }
  ctx.putImageData(im, 0, 0);
}
function thumb(u8, cls = '', color = '') {
  const b = document.createElement('button'); b.className = 'thumb ' + cls; b.type = 'button';
  if (color) b.style.setProperty('--c', color);
  const c = document.createElement('canvas'); c.width = c.height = 32; drawU8(c, u8); b.append(c); return b;
}

// ------------------------------------------------------------------ image ops (in-browser corruptions & preprocessing)
function u8ToCanvas(u8, size = 32) { const c = document.createElement('canvas'); c.width = c.height = size; drawU8(c, u8, size); return c; }
function canvasToU8(c) { const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data, o = new Uint8Array(c.width * c.height * 3); for (let i = 0; i < c.width * c.height; i++) { o[i * 3] = d[i * 4]; o[i * 3 + 1] = d[i * 4 + 1]; o[i * 3 + 2] = d[i * 4 + 2]; } return o; }
async function jpegU8(u8, q) {
  const c = u8ToCanvas(u8);
  const blob = await new Promise(r => c.toBlob(r, 'image/jpeg', q / 100));
  const bmp = await createImageBitmap(blob); const o = document.createElement('canvas'); o.width = o.height = 32;
  o.getContext('2d').drawImage(bmp, 0, 0); return canvasToU8(o);
}
function blurU8(u8, sigma) {
  if (sigma <= 0) return u8;
  const r = Math.max(1, Math.ceil(sigma * 3)), k = []; let s = 0;
  for (let i = -r; i <= r; i++) { const v = Math.exp(-(i * i) / (2 * sigma * sigma)); k.push(v); s += v; }
  for (let i = 0; i < k.length; i++) k[i] /= s;
  const tmp = new Float32Array(3072), out = new Uint8Array(3072), cl = v => Math.max(0, Math.min(31, v));
  for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) for (let c = 0; c < 3; c++) { let a = 0; for (let i = -r; i <= r; i++) a += k[i + r] * u8[(y * 32 + cl(x + i)) * 3 + c]; tmp[(y * 32 + x) * 3 + c] = a; }
  for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) for (let c = 0; c < 3; c++) { let a = 0; for (let i = -r; i <= r; i++) a += k[i + r] * tmp[(cl(y + i) * 32 + x) * 3 + c]; out[(y * 32 + x) * 3 + c] = Math.round(a); }
  return out;
}
function noiseU8(u8, std, seed = 7) {
  if (std <= 0) return u8; let s = seed >>> 0; const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) + 0.5) / 4294967296;
  const o = new Uint8Array(3072); for (let i = 0; i < 3072; i++) { const g = Math.sqrt(-2 * Math.log(rnd())) * Math.cos(2 * Math.PI * rnd()); o[i] = Math.max(0, Math.min(255, Math.round(u8[i] + g * std))); } return o;
}
function resampleU8(u8, sx, sy, sw, sh, outSize) { // bicubic-ish via canvas high-quality smoothing
  const src = u8ToCanvas(u8), c = document.createElement('canvas'); c.width = c.height = outSize;
  const ctx = c.getContext('2d'); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high'; ctx.drawImage(src, sx, sy, sw, sh, 0, 0, outSize, outSize);
  return c;
}
function scaleU8(u8, f) {
  if (f >= 1) return u8; const s = Math.max(4, Math.round(32 * f)); const small = resampleU8(u8, 0, 0, 32, 32, s);
  const c = document.createElement('canvas'); c.width = c.height = 32; const ctx = c.getContext('2d'); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high'; ctx.drawImage(small, 0, 0, 32, 32); return canvasToU8(c);
}
function cropU8(u8, keep) { if (keep >= 1) return u8; const s = Math.max(8, Math.round(32 * keep)), o = (32 - s) / 2; return canvasToU8(resampleU8(u8, o, o, s, s, 32)); }

async function fileToU8(file) {
  const bmp = await createImageBitmap(file);
  const s = Math.min(bmp.width, bmp.height), ox = (bmp.width - s) / 2, oy = (bmp.height - s) / 2;
  // step 1: high-quality reduce to <=512 px; step 2: exact area-average (box) to 32x32
  const m = Math.max(32, Math.min(512, s - (s % 32) || 32)), c = document.createElement('canvas'); c.width = c.height = m;
  const ctx = c.getContext('2d'); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high'; ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, m, m);
  ctx.drawImage(bmp, ox, oy, s, s, 0, 0, m, m);
  const d = ctx.getImageData(0, 0, m, m).data, out = new Uint8Array(3072), b = m / 32;
  for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) for (let ch = 0; ch < 3; ch++) {
    let a = 0, n = 0; for (let yy = Math.floor(y * b); yy < Math.floor((y + 1) * b); yy++) for (let xx = Math.floor(x * b); xx < Math.floor((x + 1) * b); xx++) { a += d[(yy * m + xx) * 4 + ch]; n++; }
    out[(y * 32 + x) * 3 + ch] = Math.round(a / n);
  }
  return { u8: out, w: bmp.width, h: bmp.height };
}

// 2D DFT log-magnitude of luminance (fft-shifted), normalised to [0,1]
function spectrum(u8) {
  const N = 32, L = new Float32Array(N * N); let m = 0;
  for (let i = 0; i < N * N; i++) { L[i] = 0.299 * u8[i * 3] + 0.587 * u8[i * 3 + 1] + 0.114 * u8[i * 3 + 2]; m += L[i]; }
  m /= N * N; for (let i = 0; i < N * N; i++) L[i] -= m;
  const cs = [], sn = []; for (let k = 0; k < N; k++) { cs.push([]); sn.push([]); for (let n = 0; n < N; n++) { cs[k].push(Math.cos(2 * Math.PI * k * n / N)); sn[k].push(-Math.sin(2 * Math.PI * k * n / N)); } }
  const Rr = new Float32Array(N * N), Ri = new Float32Array(N * N);
  for (let y = 0; y < N; y++) for (let k = 0; k < N; k++) { let a = 0, b = 0; for (let n = 0; n < N; n++) { a += L[y * N + n] * cs[k][n]; b += L[y * N + n] * sn[k][n]; } Rr[y * N + k] = a; Ri[y * N + k] = b; }
  const M = new Float32Array(N * N); let mx = 0, mn = 1e9;
  for (let k = 0; k < N; k++) for (let l = 0; l < N; l++) { let a = 0, b = 0; for (let n = 0; n < N; n++) { const c = cs[k][n], s = sn[k][n], xr = Rr[n * N + l], xi = Ri[n * N + l]; a += xr * c - xi * s; b += xr * s + xi * c; }
    const v = Math.log1p(Math.hypot(a, b)), yy = (k + N / 2) % N, xx = (l + N / 2) % N; M[yy * N + xx] = v; }
  const srt = Float32Array.from(M).sort(); mn = srt[Math.floor(srt.length * 0.03)]; mx = srt[Math.floor(srt.length * 0.995)];
  return M.map(v => Math.max(0, Math.min(1, (v - mn) / (mx - mn + 1e-8))));
}

// ------------------------------------------------------------------ SVG charts
function chart(el, o) {
  const W = o.w || 520, H = o.h || 260, m = { l: 46, r: 14, t: 12, b: 38, ...(o.m || {}) };
  const X = v => m.l + (v - o.x.min) / (o.x.max - o.x.min) * (W - m.l - m.r);
  const Y = v => H - m.b - (v - o.y.min) / (o.y.max - o.y.min) * (H - m.t - m.b);
  let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(o.label || 'chart')}"><g class="grid">`;
  for (const t of o.y.ticks) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}"/>`;
  s += '</g>';
  for (const t of o.y.ticks) s += `<text x="${m.l - 6}" y="${Y(t) + 4}" text-anchor="end">${o.y.fmt ? o.y.fmt(t) : t}</text>`;
  for (const t of o.x.ticks) s += `<text x="${X(t)}" y="${H - m.b + 16}" text-anchor="middle">${o.x.fmt ? o.x.fmt(t) : t}</text>`;
  s += `<line class="axis" x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/>`;
  if (o.x.label) s += `<text x="${(m.l + W - m.r) / 2}" y="${H - 4}" text-anchor="middle">${esc(o.x.label)}</text>`;
  if (o.y.label) s += `<text transform="translate(11 ${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle">${esc(o.y.label)}</text>`;
  for (const r of o.refs || []) s += `<line x1="${X(r.x1)}" x2="${X(r.x2)}" y1="${Y(r.y1)}" y2="${Y(r.y2)}" style="stroke:${r.color || 'var(--line)'};stroke-width:1.5;stroke-dasharray:${r.dash || '4 4'}"/>` + (r.text ? `<text x="${X(r.x2) - 4}" y="${Y(r.y2) - 5}" text-anchor="end" style="fill:${r.color || 'var(--muted)'}">${esc(r.text)}</text>` : '');
  for (const b of o.bars || []) s += `<rect x="${X(b.x0)}" y="${Y(Math.max(b.y, o.y.min))}" width="${Math.max(0.5, X(b.x1) - X(b.x0))}" height="${Math.max(0, Y(o.y.min) - Y(Math.max(b.y, o.y.min)))}" style="fill:${b.color};opacity:${b.op ?? 0.85}" rx="1.5"><title>${esc(b.title || '')}</title></rect>`;
  for (const se of o.series || []) {
    const d = se.pts.filter(p => p[1] != null).map((p, i) => (i ? 'L' : 'M') + X(p[0]).toFixed(1) + ' ' + Y(p[1]).toFixed(1)).join('');
    if (se.area) s += `<path d="${d}L${X(se.pts[se.pts.length - 1][0])} ${Y(o.y.min)}L${X(se.pts[0][0])} ${Y(o.y.min)}Z" style="fill:${se.color};opacity:.12;stroke:none"/>`;
    s += `<path d="${d}" style="fill:none;stroke:${se.color};stroke-width:${se.width || 2};stroke-dasharray:${se.dash || 'none'};stroke-linejoin:round;stroke-linecap:round"/>`;
    if (se.dots) for (const p of se.pts) if (p[1] != null) s += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="${se.r || 3}" style="fill:${se.color};stroke:var(--panel);stroke-width:1.5"><title>${esc(se.name || '')}: ${p[1].toFixed(3)}</title></circle>`;
  }
  el.innerHTML = s + '</svg>';
}
const legend = (el, items) => el.innerHTML = items.map(([c, t]) => `<span><i style="background:${c}"></i>${esc(t)}</span>`).join('');

// ------------------------------------------------------------------ state
const S = { models: {}, cur: null, truth: null, cls: null, src: '', sel: 'resnet', camT: 'pred', opacity: 0.6, lastCam: null, lastOcc: null, lastSal: null, busy: false, sampleIdx: null };
const MODEL_INFO = D.web_models;
const MCOL = D.model_colors;

// ------------------------------------------------------------------ routing
const VIEWS = ['analyze', 'stress', 'attack', 'explore', 'results', 'method'];
function route() {
  const v = VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'analyze';
  $$('section.view').forEach(s => s.hidden = s.dataset.view !== v);
  $$('nav.tabs a').forEach(a => a.setAttribute('aria-current', a.getAttribute('href') === '#' + v ? 'page' : 'false'));
  if (v === 'results') renderResults();
  if (v === 'stress') stressInit();
  if (v === 'attack') attackInit();
  if (v === 'explore') renderGallery();
  if (v === 'method') renderMethod();
}
window.addEventListener('hashchange', route);

// ------------------------------------------------------------------ model loading
async function loadModels() {
  const pill = $('#enginePill'), txt = pill.querySelector('span');
  if (typeof tf === 'undefined') { pill.className = 'engine-pill err'; txt.textContent = 'TensorFlow.js failed to load'; return; }
  try { tf.env().set('WEBGL_USE_SHAPES_UNIFORMS', true); } catch (e) { /* older tfjs */ }
  try { await tf.setBackend('webgl'); } catch (e) { await tf.setBackend('cpu'); }
  await tf.ready();
  const order = ['baseline', 'resnet', 'probe'];
  for (const k of order) {
    const info = MODEL_INFO[k];
    txt.textContent = `Loading ${info.short}…`;
    try {
      S.models[k] = await Engine.load('models/', info.file, p => txt.textContent = `Loading ${info.short} ${Math.round(p * 100)}%`);
    } catch (e) { console.error(e); pill.className = 'engine-pill err'; txt.textContent = `${info.short} failed to load`; toast(e.message, 6000); continue; }
    if (S.cur) analyze();
  }
  pill.className = 'engine-pill ok'; txt.textContent = `Ready · ${tf.getBackend() === 'webgl' ? 'WebGL GPU' : 'CPU'}`;
}
const activeModel = () => S.models[S.sel] || S.models.baseline || null;

// ------------------------------------------------------------------ analyze
function setImage(u8, { truth = null, cls = null, src = '', sampleIdx = null } = {}) {
  S.cur = u8; S.truth = truth; S.cls = cls; S.src = src; S.sampleIdx = sampleIdx;
  drawU8($('#inCanvas'), u8); $('#srcInfo').textContent = src;
  $$('#sampleStrip .thumb').forEach(t => t.classList.toggle('sel', +t.dataset.i === sampleIdx));
  S.stressDirty = true; S.attackDirty = true;
  analyze();
}

let analyzeToken = 0;
async function analyze() {
  const tok = ++analyzeToken, u8 = S.cur; if (!u8) return;
  const m = activeModel();
  const t = S.truth;
  $('#vTruth').innerHTML = t == null ? '<span class="badge">ground truth unknown</span>' : `<span class="badge ${t ? 'fake' : 'real'}">truth: ${t ? 'AI-generated' : 'real'}${S.cls != null && S.cls >= 0 ? ' · ' + CLASSES[S.cls] : ''}</span>`;
  drawSpectrum(u8);
  if (!m) { $('#vCall').textContent = 'Loading model…'; return; }
  $('#vModel').textContent = MODEL_INFO[Object.keys(S.models).find(k => S.models[k] === m) || 'baseline'].long;
  const t0 = performance.now();
  const p = await Engine.predict(m, u8); if (tok !== analyzeToken) return;
  S.slow = m.kind === 'resnet50' && performance.now() - t0 > 700;
  const fake = p.pFake >= 0.5;
  $('#vCall').textContent = fake ? 'AI-generated' : 'Real photo'; $('#vCall').className = fake ? 'fake' : 'real';
  $('#vConf').textContent = `${pct(fake ? p.pFake : p.pReal)} confidence`;
  $('#mFake').style.width = pct(p.pFake); $('#mReal').style.width = pct(p.pReal);
  $('#pFake').textContent = pct(p.pFake); $('#pReal').textContent = pct(p.pReal);
  for (const [k, id] of [['resnet', '#cmpR'], ['probe', '#cmpP'], ['baseline', '#cmpB']]) {
    const mm = S.models[k]; if (!mm) { $(id).textContent = 'loading…'; continue; }
    const q = mm === m ? p : await Engine.predict(mm, u8); if (tok !== analyzeToken) return;
    const f = q.pFake >= .5, ok = t == null ? '' : (f === !!t ? ' <span class="badge ok">✓</span>' : ' <span class="badge no">✗</span>');
    $(id).innerHTML = `<span class="${f ? 'fake' : 'real'}">${f ? 'AI' : 'Real'} ${pct(f ? q.pFake : q.pReal)}</span>${ok}`;
  }
  await frame(); if (tok !== analyzeToken) return;
  const target = S.camT === 'pred' ? null : +S.camT;
  const g = await Engine.gradcam(m, u8, target); if (tok !== analyzeToken) return; S.lastCam = g;
  $('#camCap').textContent = `${m.camLayer} · ${g.h}×${g.w} map · explains "${g.target ? 'AI-generated' : 'Real'}"`;
  drawOverlay($('#cCam'), u8, g.cam, g.h, g.w, S.opacity);
  const up = await Engine.upsampled(m, u8); if (tok !== analyzeToken) return; const cu = $('#cUp'); cu.width = cu.height = up.size;
  { const ctx = cu.getContext('2d'), im = ctx.createImageData(up.size, up.size); for (let i = 0; i < up.size * up.size; i++) { im.data[i * 4] = up.data[i * 3] * 255; im.data[i * 4 + 1] = up.data[i * 3 + 1] * 255; im.data[i * 4 + 2] = up.data[i * 3 + 2] * 255; im.data[i * 4 + 3] = 255; } ctx.putImageData(im, 0, 0); }
  $('#upCap').textContent = m.kind === 'resnet50' ? `bilinear 32→${up.size}, then ImageNet normalisation` : 'native 32×32, scaled to [−1, 1]';
  await frame(); if (tok !== analyzeToken) return;
  S.lastOcc = S.lastSal = null;
  if (S.slow) { // no GPU: these need 8-50 extra passes; compute on request
    await renderTrace(tok, m, u8, p, g);
    placeholder($('#cOcc'), 'Tap to compute', () => slowExplain(tok, m, u8, g.target, 'occ'));
    placeholder($('#cSal'), 'Tap to compute', () => slowExplain(tok, m, u8, g.target, 'sal'));
    return;
  }
  await slowExplain(tok, m, u8, g.target, 'occ'); if (tok !== analyzeToken) return;
  await slowExplain(tok, m, u8, g.target, 'sal'); if (tok !== analyzeToken) return;
  await renderTrace(tok, m, u8, p, g);
}
async function slowExplain(tok, m, u8, tgt, which) {
  const cv = which === 'occ' ? $('#cOcc') : $('#cSal'); cv.onclick = null; cv.style.cursor = '';
  if (S.slow) { placeholder(cv, 'Computing…'); await frame(); }
  if (tok !== analyzeToken) return;
  if (which === 'occ') { const occ = await Engine.occlusion(m, u8, tgt); if (tok !== analyzeToken) return; S.lastOcc = occ; drawOverlay(cv, u8, occ.map, 32, 32, S.opacity); }
  else { const sal = await Engine.smoothgrad(m, u8, tgt, S.slow ? 6 : 12); if (tok !== analyzeToken) return; S.lastSal = sal; drawOverlay(cv, u8, sal, 32, 32, Math.min(1, S.opacity + .2)); }
  await frame();
}
function placeholder(cv, text, onclick) {
  const ctx = cv.getContext('2d'), cs = getComputedStyle(document.documentElement);
  ctx.fillStyle = cs.getPropertyValue('--panel-2').trim() || '#888'; ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.fillStyle = cs.getPropertyValue('--muted').trim() || '#888'; ctx.font = `600 ${Math.round(cv.width / 13)}px system-ui, sans-serif`; ctx.textAlign = 'center';
  ctx.fillText(text, cv.width / 2, cv.height / 2);
  cv.onclick = onclick || null; cv.style.cursor = onclick ? 'pointer' : '';
}
function redrawOverlays() {
  const u8 = S.cur; if (!u8) return;
  if (S.lastCam) drawOverlay($('#cCam'), u8, S.lastCam.cam, S.lastCam.h, S.lastCam.w, S.opacity);
  if (S.lastOcc) drawOverlay($('#cOcc'), u8, S.lastOcc.map, 32, 32, S.opacity);
  if (S.lastSal) drawOverlay($('#cSal'), u8, S.lastSal, 32, 32, Math.min(1, S.opacity + .2));
}
function drawSpectrum(u8) { const sp = spectrum(u8); drawMap($('#cSpec'), sp, 32, 32); }

async function renderTrace(tok, m, u8, p, g) {
  const all = await Engine.featureMaps(m, u8, m.kind === 'resnet50' ? ['stem', 'layer1', 'layer2', 'layer3', 'layer4'] : ['conv2'], 6);
  if (tok !== analyzeToken) return;
  const el = $('#trace'); el.innerHTML = '';
  const add = (title, sub, canvases, mini = false) => {
    const d = document.createElement('div'); d.className = 'stage';
    const holder = document.createElement('div'); if (mini) holder.className = 'mini';
    canvases.forEach(c => holder.append(c)); d.append(holder);
    d.insertAdjacentHTML('beforeend', `<b>${esc(title)}</b><span>${esc(sub)}</span>`);
    if (el.children.length) el.insertAdjacentHTML('beforeend', '<span class="arrow" aria-hidden="true">→</span>');
    el.append(d);
  };
  const c0 = u8ToCanvas(u8); add('Input', '32×32×3 uint8', [c0]);
  if (m.kind === 'resnet50') {
    const up = $('#cUp'), cc = document.createElement('canvas'); cc.width = up.width; cc.height = up.height; cc.getContext('2d').drawImage(up, 0, 0); cc.style.imageRendering = 'auto';
    add('Upsample', `bilinear → ${up.width}×${up.width}`, [cc]);
    for (const [st, nm] of [['stem', 'Stem'], ['layer1', 'layer1'], ['layer2', 'layer2'], ['layer3', 'layer3 · CAM'], ['layer4', 'layer4']]) {
      const fm = all[st]; if (!fm) continue;
      add(nm, `${fm.h}×${fm.w}×${fm.c}`, fm.maps.map(x => { const c = document.createElement('canvas'); drawMap(c, x.map, fm.h, fm.w); c.title = 'channel ' + x.ch; return c; }), true);
    }
  } else {
    const fm = all.conv2;
    add('conv1 → pool → conv2', `${fm.h}×${fm.w}×${fm.c}`, fm.maps.map(x => { const c = document.createElement('canvas'); drawMap(c, x.map, fm.h, fm.w); return c; }), true);
  }
  const gc = document.createElement('canvas'); drawMap(gc, g.cam, g.h, g.w); add('Grad-CAM', `${g.h}×${g.w}, ReLU(Σ αₖAₖ)`, [gc]);
  const lg = document.createElement('div'); lg.className = 'stage';
  lg.innerHTML = `<b>2-class head</b><span>logits</span><span class="mono" style="font-size:.85rem;color:var(--real)">z_real ${p.logits[0].toFixed(2)}</span><span class="mono" style="font-size:.85rem;color:var(--fake)">z_ai ${p.logits[1].toFixed(2)}</span><span>softmax(z / T), T=${m.T.toFixed(2)}</span><span class="mono" style="font-size:.95rem;color:var(--fg)">P(AI) = ${p.pFake.toFixed(3)}</span>`;
  el.insertAdjacentHTML('beforeend', '<span class="arrow" aria-hidden="true">→</span>'); el.append(lg);
}

// samples strip
function shuffleStrip() {
  const el = $('#sampleStrip'); el.innerHTML = '';
  const idx = [...Array(NS).keys()].sort(() => Math.random() - .5).slice(0, 24);
  for (const i of idx) {
    const t = thumb(sampleU8(i), '', D.samples.y[i] ? 'var(--fake)' : 'var(--real)'); t.dataset.i = i;
    t.title = `${D.samples.y[i] ? 'AI-generated' : 'Real'}${D.samples.c[i] >= 0 ? ' · ' + CLASSES[D.samples.c[i]] : ''}`;
    t.onclick = () => useSample(i); el.append(t);
  }
}
function useSample(i) { setImage(Uint8Array.from(sampleU8(i)), { truth: D.samples.y[i], cls: D.samples.c[i], src: `CIFAKE test image #${D.samples.idx[i]} · ${D.samples.y[i] ? 'FAKE' : 'REAL'}${D.samples.c[i] >= 0 ? ' · ' + CLASSES[D.samples.c[i]] : ''}`, sampleIdx: i }); }

async function handleFile(file) {
  if (!file || !file.type.startsWith('image/')) { toast('That file is not an image. Try a JPG, PNG or WebP.'); return; }
  try {
    const r = await fileToU8(file); let u8 = r.u8;
    if ($('#optJpeg').checked) u8 = await jpegU8(u8, D.jpeg_q);
    setImage(u8, { src: `${file.name || 'pasted image'} · ${r.w}×${r.h} → 32×32${$('#optJpeg').checked ? ' · JPEG q' + D.jpeg_q : ''}` });
    S.rawUpload = r.u8; S.rawName = file.name; S.rawDims = [r.w, r.h];
  } catch (e) { console.error(e); toast('Could not read that image. Try saving it as PNG or JPG first.'); }
}

// ------------------------------------------------------------------ stress lab
function stressParams() { return { q: +$('#kJ').value, b: +$('#kB').value / 10, n: +$('#kN').value, s: +$('#kS').value / 100, c: +$('#kC').value / 100 }; }
async function corrupt(u8, p) {
  let x = cropU8(u8, p.c); x = scaleU8(x, p.s); x = blurU8(x, p.b); x = noiseU8(x, p.n); if (p.q < 100) x = await jpegU8(x, p.q); return x;
}
let stressTok = 0, stressBusy = false, stressAgain = false;
async function stressUpdate() { // at most one update in flight; slider moves during it collapse into one re-run
  if (stressBusy) { stressAgain = true; return; }
  stressBusy = true;
  try { do { stressAgain = false; await stressOnce(); } while (stressAgain); } finally { stressBusy = false; }
}
async function stressOnce() {
  if (!S.cur) return; const tok = ++stressTok, p = stressParams();
  $('#vJ').textContent = p.q >= 100 ? '100 (off)' : p.q; $('#vB').textContent = p.b.toFixed(1) + ' px'; $('#vN').textContent = p.n;
  $('#vS').textContent = p.s.toFixed(2) + '×'; $('#vC').textContent = Math.round(p.c * 100) + '%';
  const x = await corrupt(S.cur, p); if (tok !== stressTok) return; S.stressImg = x;
  drawU8($('#sCorr'), x);
  for (const [k, mid, pid] of [['resnet', '#sMR', '#sPR'], ['baseline', '#sMB', '#sPB']]) {
    const m = S.models[k]; if (!m) continue; const q = (await Engine.predict(m, x)).pFake; if (tok !== stressTok) return;
    $(mid).style.width = pct(q); $(mid).style.background = q >= .5 ? 'var(--fake)' : 'var(--real)';
    $(pid).textContent = pct(q); $(pid).className = 'v ' + (q >= .5 ? 'fake' : 'real');
  }
}
const SWEEPS = {
  jpeg: { levels: [100, 95, 90, 80, 70, 60, 50, 40, 30, 20, 10], f: (u, v) => v >= 100 ? u : jpegU8(u, v), label: 'JPEG quality', rev: true },
  blur: { levels: [0, .25, .5, .75, 1, 1.25, 1.5, 2], f: (u, v) => blurU8(u, v), label: 'blur σ (px)' },
  noise: { levels: [0, 2, 4, 8, 12, 16, 20, 25, 30], f: (u, v) => noiseU8(u, v), label: 'noise σ (0–255)' },
  rescale: { levels: [1, .875, .75, .625, .5, .375, .25], f: (u, v) => scaleU8(u, v), label: 'scale factor', rev: true },
};
let sweepKey = 'jpeg', sweepTok = 0;
async function sweep() {
  if (!S.cur) return; const tok = ++sweepTok, sp = SWEEPS[sweepKey];
  const imgs = []; for (const v of sp.levels) imgs.push(await sp.f(S.cur, v)); if (tok !== sweepTok) return;
  const series = [];
  for (const [k, col] of [['resnet', 'var(--fg)'], ['baseline', 'var(--muted)']]) { const m = S.models[k]; if (!m) continue;
    const ps = await Engine.predictBatch(m, imgs); if (tok !== sweepTok) return; series.push({ name: k, color: col, pts: sp.levels.map((v, i) => [v, ps[i]]), dots: true }); }
  const lo = Math.min(...sp.levels), hi = Math.max(...sp.levels);
  chart($('#sweepChart'), { h: 230, label: 'P(AI) vs corruption', x: { min: sp.rev ? hi : lo, max: sp.rev ? lo : hi, ticks: sp.levels.filter((_, i) => i % 2 === 0), label: sp.label },
    y: { min: 0, max: 1, ticks: [0, .25, .5, .75, 1], fmt: v => v.toFixed(2) }, refs: [{ x1: sp.rev ? hi : lo, x2: sp.rev ? lo : hi, y1: .5, y2: .5 }], series });
}
function stressInit() {
  if (!S.cur) return;
  drawU8($('#sOrig'), S.cur); $('#sTruth').innerHTML = S.truth == null ? 'unknown (uploaded image)' : `<span class="${S.truth ? 'fake' : 'real'}">${S.truth ? 'AI-generated' : 'real'}</span>`;
  if (S.stressDirty) { S.stressDirty = false; stressUpdate(); sweep(); }
  renderRobustGrid();
}

// ------------------------------------------------------------------ attack
function attackInit() {
  if (!S.cur) return; drawU8($('#aOrig'), S.cur);
  $('#atkModel').textContent = MODEL_INFO[S.models[S.sel] ? S.sel : 'baseline'].short;
  const m = activeModel(); if (m) { const cur = S.cur; Engine.predict(m, cur).then(r => { if (S.cur !== cur) return; const p = r.pFake; $('#aP0').innerHTML = `P(AI) <span class="${p >= .5 ? 'fake' : 'real'}">${pct(p)}</span>`; }); }
  if (S.attackDirty) { S.attackDirty = false; $('#aAdv').getContext('2d').clearRect(0, 0, 32, 32); $('#aDelta').getContext('2d').clearRect(0, 0, 32, 32); $('#aP1').textContent = '–'; $('#atkChart').innerHTML = ''; }
}
async function runAttack() {
  const m = activeModel(); if (!m || !S.cur) { toast('Load an image and wait for the model first.'); return; }
  const btn = $('#runAttack'); btn.disabled = true; btn.textContent = 'Attacking…'; await frame();
  const eps = +$('#kEps').value, steps = +$('#kSteps').value;
  const p0 = (await Engine.predict(m, S.cur)).pFake, to = p0 >= .5 ? 0 : 1;
  const r = await Engine.attack(m, S.cur, to, eps / 255, steps, (i, n) => btn.textContent = `Attacking… step ${i + 1}/${n}`);
  drawU8($('#aAdv'), r.u8);
  const amp = Math.max(1, Math.floor(100 / eps)); $('#aAmp').textContent = amp;
  const d = new Uint8Array(3072); let linf = 0; for (let i = 0; i < 3072; i++) { const v = r.u8[i] - S.cur[i]; linf = Math.max(linf, Math.abs(v)); d[i] = Math.max(0, Math.min(255, 128 + v * amp)); }
  drawU8($('#aDelta'), d);
  const p1 = (await Engine.predict(m, r.u8)).pFake;
  $('#aP1').innerHTML = `P(AI) <span class="${p1 >= .5 ? 'fake' : 'real'}">${pct(p1)}</span>`;
  const flipped = (p1 >= .5) !== (p0 >= .5);
  $('#atkMsg').innerHTML = flipped ? `<b class="${to ? 'fake' : 'real'}">Verdict flipped</b> to ${to ? 'AI-generated' : 'real'} with a max change of ${linf}/255 per pixel.` : `Verdict held at ε = ${eps}/255 after ${steps} steps. Try a larger budget.`;
  chart($('#atkChart'), { h: 200, label: 'PGD trajectory', x: { min: 0, max: steps, ticks: [...Array(steps + 1).keys()].filter(i => i % Math.ceil(steps / 10) === 0), label: 'PGD step' }, y: { min: 0, max: 1, ticks: [0, .5, 1], fmt: v => v.toFixed(1) },
    refs: [{ x1: 0, x2: steps, y1: .5, y2: .5 }], series: [{ name: 'P(AI)', color: to ? 'var(--fake)' : 'var(--real)', pts: [[0, p0], ...r.traj.map((v, i) => [i + 1, v])], dots: true }] });
  btn.disabled = false; btn.textContent = 'Run attack on current image';
}

// ------------------------------------------------------------------ explorer
function renderGallery() {
  const ft = $('#fTruth').value, fc = $('#fClass').value, fr = $('#fRes').value, el = $('#gallery'); el.innerHTML = '';
  let n = 0;
  for (let i = 0; i < NS; i++) {
    const y = D.samples.y[i], c = D.samples.c[i], pr = D.samples.p.resnet[i], pb = D.samples.p.baseline[i];
    if (ft !== 'all' && +ft !== y) continue; if (fc !== 'all' && +fc !== c) continue;
    const wr = (pr >= .5) !== !!y, wb = (pb >= .5) !== !!y;
    if (fr === 'wrong' && !wr) continue; if (fr === 'bwrong' && !wb) continue; if (fr === 'disagree' && (pr >= .5) === (pb >= .5)) continue; if (fr === 'unsure' && (pr < .2 || pr > .8)) continue;
    const t = thumb(sampleU8(i), wr ? 'wrong' : '', y ? 'var(--fake)' : 'var(--real)');
    t.title = `truth ${y ? 'AI' : 'real'}${c >= 0 ? ' · ' + CLASSES[c] : ''} · ResNet P(AI)=${pr.toFixed(3)} · baseline P(AI)=${pb.toFixed(3)}`;
    t.onclick = () => { useSample(i); location.hash = '#analyze'; }; el.append(t); n++;
  }
  $('#fCount').textContent = `${n} of ${NS} shown · ✕ = ResNet-50 wrong`;
}

// ------------------------------------------------------------------ results
const E = D.evals, ORDER = D.eval_order;
let resultsDone = false;
function renderResults() {
  if (resultsDone) return; resultsDone = true;
  const main = E[D.main_eval], base = E[D.baseline_eval];
  const ece = main.calibration_ts.ece;
  const jq = main.robustness?.jpeg?.rows.find(r => r.level === 60);
  $('#tiles').innerHTML = [
    ['Test accuracy', pct(main.test.accuracy, 2), `target > 92.98% (CIFAKE paper) · baseline ${pct(base.test.accuracy, 2)}`],
    ['F1 (AI = positive)', main.test.f1.toFixed(4), `precision ${main.test.precision.toFixed(4)} · recall ${main.test.recall.toFixed(4)}`],
    ['ROC-AUC', main.test.roc_auc.toFixed(4), 'threshold-independent separation'],
    ['ECE after scaling', pct(ece, 2), `from ${pct(main.calibration_raw.ece, 2)} raw · T = ${main.temperature.toFixed(2)}`],
    ['JPEG q=60 accuracy', jq ? pct(jq.accuracy, 1) : '–', 'retention under recompression'],
  ].map(([k, v, d]) => `<div class="tile"><span class="k">${k}</span><span class="v">${v}</span><span class="d">${d}</span></div>`).join('');

  const cols = [['Accuracy', r => r.test.accuracy, 4, 1], ['Precision', r => r.test.precision, 4, 1], ['Recall', r => r.test.recall, 4, 1], ['F1', r => r.test.f1, 4, 1], ['ROC-AUC', r => r.test.roc_auc, 4, 1], ['ECE raw', r => r.calibration_raw.ece, 4, -1], ['ECE TS', r => r.calibration_ts.ece, 4, -1], ['T', r => r.temperature, 2, 0]];
  const best = cols.map(([, f, , dir]) => dir === 0 ? null : (dir > 0 ? Math.max : Math.min)(...ORDER.map(k => f(E[k]))));
  let h = '<thead><tr><th>Model</th><th>Input</th>' + cols.map(c => `<th>${c[0]}</th>`).join('') + '<th>Params</th><th>CPU ms/img</th></tr></thead><tbody>';
  h += `<tr><td>CIFAKE paper CNN (reported)</td><td class="muted">32×32</td><td>0.9298</td>${'<td class="muted">–</td>'.repeat(cols.length - 1)}<td class="muted">–</td><td class="muted">–</td></tr>`;
  for (const k of ORDER) { const r = E[k], info = D.eval_labels[k];
    h += `<tr class="${k === D.main_eval ? 'hl' : ''}"><td>${esc(info.name)}</td><td class="muted" style="font-family:var(--f-body)">${esc(info.input)}</td>` + cols.map(([, f, d], j) => { const v = f(r); return `<td class="${best[j] != null && Math.abs(v - best[j]) < 1e-9 ? 'best' : ''}">${v.toFixed(d)}</td>`; }).join('') + `<td>${(r.params / 1e6).toFixed(2)}M</td><td>${r.cpu_ms_per_img.toFixed(2)}</td></tr>`; }
  $('#cmpTable').innerHTML = h + '</tbody>';

  // ROC
  chart($('#rocChart'), { h: 300, label: 'ROC', x: { min: 0, max: .2, ticks: [0, .05, .1, .15, .2], fmt: v => pct(v, 0), label: 'false positive rate (real flagged as AI), zoomed to 0–20%' }, y: { min: .5, max: 1, ticks: [.5, .6, .7, .8, .9, 1], fmt: v => pct(v, 0), label: 'true positive rate' },
    series: ORDER.map(k => ({ color: MCOL[k], width: k === D.main_eval ? 2.5 : 1.8, pts: E[k].roc.fpr.map((f, i) => [f, E[k].roc.tpr[i]]).filter(p => p[0] <= .2 && p[1] >= .5) })) });
  legend($('#rocLegend'), ORDER.map(k => [MCOL[k], `${D.eval_labels[k].short} · AUC ${E[k].test.roc_auc.toFixed(4)}`]));

  // confusion
  $('#cmBox').innerHTML = [D.baseline_eval, D.main_eval].map(k => { const c = E[k].test.confusion, n = c[0][0] + c[0][1];
    const cell = (v, good) => `<div style="background:color-mix(in srgb, ${good ? 'var(--good)' : 'var(--bad)'} ${Math.round(10 + 50 * v / n)}%, transparent)">${v.toLocaleString()}<br><span class="muted">${pct(v / n, 1)}</span></div>`;
    return `<div><div class="eyebrow" style="margin-bottom:6px">${esc(D.eval_labels[k].name)}</div><div class="cm"><div class="h"></div><div class="h">pred real</div><div class="h">pred AI</div><div class="h" style="text-align:right">true real</div>${cell(c[0][0], 1)}${cell(c[0][1], 0)}<div class="h" style="text-align:right">true AI</div>${cell(c[1][0], 0)}${cell(c[1][1], 1)}</div></div>`; }).join('');

  // calibration with model switch
  const seg = $('#calSeg'); seg.innerHTML = ORDER.map(k => `<button data-k="${k}" aria-pressed="${k === D.main_eval}">${esc(D.eval_labels[k].short)}</button>`).join('');
  const drawCal = k => { const r = E[k]; seg.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.k === k));
    const bars = []; const bw = 0.5 / r.calibration_raw.bins.length;
    r.calibration_raw.bins.forEach((b, i) => { if (b.acc != null) bars.push({ x0: b.lo + bw * 0.08, x1: b.lo + bw * 0.5, y: b.acc, color: 'var(--muted)', op: .6, title: `raw: conf ${b.conf.toFixed(3)} acc ${b.acc.toFixed(3)} n=${b.n}` }); });
    r.calibration_ts.bins.forEach((b, i) => { if (b.acc != null) bars.push({ x0: b.lo + bw * 0.5, x1: b.hi - bw * 0.08, y: b.acc, color: 'var(--accent)', op: .9, title: `scaled: conf ${b.conf.toFixed(3)} acc ${b.acc.toFixed(3)} n=${b.n}` }); });
    chart($('#relChart'), { h: 280, label: 'reliability', x: { min: .5, max: 1, ticks: [.5, .6, .7, .8, .9, 1], label: 'predicted confidence' }, y: { min: .4, max: 1, ticks: [.4, .6, .8, 1], label: 'observed accuracy' }, refs: [{ x1: .5, x2: 1, y1: .5, y2: 1, color: 'var(--fg)', text: 'perfect calibration' }], bars });
    $('#calText').innerHTML = `<span style="color:var(--muted)">■</span> raw ECE ${pct(r.calibration_raw.ece, 2)} · NLL ${r.calibration_raw.nll.toFixed(4)} &nbsp; <span style="color:var(--accent)">■</span> temperature-scaled (T = ${r.temperature.toFixed(3)}) ECE ${pct(r.calibration_ts.ece, 2)} · NLL ${r.calibration_ts.nll.toFixed(4)}. Bins with fewer images are noisier.`;
    const hs = r.hist, mx = Math.max(...hs.real, ...hs.fake), bars2 = [];
    hs.real.forEach((v, i) => bars2.push({ x0: hs.edges[i], x1: hs.edges[i + 1] - .004, y: Math.log10(1 + v), color: 'var(--real)', op: .75, title: `real ${v}` }));
    hs.fake.forEach((v, i) => bars2.push({ x0: hs.edges[i] + .004, x1: hs.edges[i + 1], y: Math.log10(1 + v), color: 'var(--fake)', op: .75, title: `AI ${v}` }));
    const top = Math.ceil(Math.log10(1 + mx));
    chart($('#histChart'), { h: 280, label: 'score histogram', x: { min: 0, max: 1, ticks: [0, .25, .5, .75, 1], label: `P(AI) · ${D.eval_labels[k].short}` }, y: { min: 0, max: top, ticks: [...Array(top + 1).keys()], fmt: v => v ? '10' + ['⁰', '¹', '²', '³', '⁴', '⁵'][v] : '0', label: 'images (log)' }, bars: bars2, refs: [{ x1: .5, x2: .5, y1: 0, y2: top }] });
  };
  seg.onclick = e => { const b = e.target.closest('button'); if (b) drawCal(b.dataset.k); };
  drawCal(D.main_eval);

  // per-class
  if (main.per_class && main.per_class.length) {
    const groups = [[D.main_eval, 'real', 'var(--real)'], [D.main_eval, 'fake', 'var(--fake)'], [D.baseline_eval, 'real', 'color-mix(in srgb, var(--real) 45%, transparent)'], [D.baseline_eval, 'fake', 'color-mix(in srgb, var(--fake) 45%, transparent)']];
    const bars = [], gw = 1, bw = 0.8 / groups.length;
    let lo = 1; main.per_class.forEach((pc, i) => groups.forEach(([k, side, col], j) => { const v = E[k].per_class[i]['acc_' + side]; lo = Math.min(lo, v); bars.push({ x0: i + 0.1 + j * bw, x1: i + 0.1 + (j + 1) * bw - 0.02, y: v, color: col, op: 1, title: `${pc.class} · ${D.eval_labels[k].short} · ${side}: ${pct(v, 2)}` }); }));
    const ymin = Math.max(0, Math.floor((lo - 0.02) * 20) / 20);
    chart($('#classChart'), { w: 900, h: 280, label: 'per-class accuracy', x: { min: 0, max: 10, ticks: [] }, y: { min: ymin, max: 1, ticks: [ymin, (ymin + 1) / 2, 1].map(v => +v.toFixed(3)), fmt: v => pct(v, 0) }, bars, m: { b: 30 } });
    const svg = $('#classChart svg'); main.per_class.forEach((pc, i) => svg.insertAdjacentHTML('beforeend', `<text x="${46 + (i + .5) * (900 - 60) / 10}" y="268" text-anchor="middle">${pc.class}</text>`));
    legend($('#classLegend'), [['var(--real)', 'ResNet-50 · real'], ['var(--fake)', 'ResNet-50 · AI'], ['color-mix(in srgb, var(--real) 45%, transparent)', 'Baseline · real'], ['color-mix(in srgb, var(--fake) 45%, transparent)', 'Baseline · AI']]);
  } else $('#classChart').closest('.panel').hidden = true;

  // training curves
  const L = D.logs, keys = Object.keys(L);
  if (keys.length) {
    let ymin = 1, xmax = 0; keys.forEach(k => L[k].val.forEach(v => { ymin = Math.min(ymin, v.acc); xmax = Math.max(xmax, v.min); }));
    ymin = Math.max(0.5, Math.floor(ymin * 20) / 20); xmax = Math.ceil(xmax / 10) * 10;
    chart($('#trainChart'), { h: 280, label: 'validation accuracy', x: { min: 0, max: xmax, ticks: [...Array(xmax / 10 + 1).keys()].map(i => i * 10).filter((v, i, a) => a.length < 8 || i % 2 === 0), label: 'training time (minutes on 2 vCPUs)' }, y: { min: ymin, max: 1, ticks: niceTicks(ymin, 1), fmt: v => pct(v, 0), label: 'val accuracy (2K images)' },
      series: keys.map(k => ({ color: MCOL[k], pts: L[k].val.map(v => [v.min, v.acc]), dots: L[k].val.length < 40, r: 2 })) });
    legend($('#trainLegend'), keys.map(k => [MCOL[k], `${D.eval_labels[k].short} · ${L[k].val[L[k].val.length - 1].epoch.toFixed(2).replace(/\.?0+$/, '')} epochs`]));
  }

  // spectra
  const sp = D.spectra;
  if (sp) {
    $('#specBox').innerHTML = `<div class="explain" style="margin-top:10px"><figure><canvas class="px" id="spR"></canvas><figcaption><b class="real">Real (mean)</b>log |FFT|, 10K test images</figcaption></figure><figure><canvas class="px" id="spF"></canvas><figcaption><b class="fake">AI (mean)</b>log |FFT|, 10K test images</figcaption></figure><figure><canvas class="px" id="spD"></canvas><figcaption><b>AI − Real</b><span class="fake">orange</span> = more energy in AI images</figcaption></figure></div><p class="muted" style="font-size:.82rem;margin-top:10px">${esc(sp.note)}</p>`;
    drawMap($('#spR'), sp.real, 32, 32); drawMap($('#spF'), sp.fake, 32, 32); drawMap($('#spD'), sp.diff, 32, 32, true);
  }
  renderAudit();
}
function niceTicks(a, b) { const span = b - a, step = [0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5].find(s => span / s <= 6) || 10; const t = []; for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) t.push(+v.toFixed(4)); return t; }

function renderAudit() {
  const A = D.audit; if (!A) return;
  const q = A.jpeg_quality || {}, rows = Object.keys(q).sort();
  let h = '<div style="display:grid;gap:22px;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));align-items:start"><div style="min-width:0"><div class="eyebrow" style="margin-bottom:8px">File format & JPEG quality</div><div class="scroll-x"><table class="tbl"><thead><tr><th>Split</th><th>Format</th><th>JPEG quality</th><th>Mean bytes</th><th>EXIF</th></tr></thead><tbody>';
  for (const k of rows) { const fmts = Object.entries(A.formats).filter(([f]) => f.startsWith(k + ':')).map(([f, n]) => `${f.split(':')[1]} (${n.toLocaleString()})`).join(', ');
    const qs = Object.entries(q[k]).sort((a, b) => b[1] - a[1]).slice(0, 2).map(([v, n]) => `q${v} (${n.toLocaleString()})`).join(', ');
    const ex = Object.entries(A.exif).filter(([f]) => f.startsWith(k + ':')).map(([f, n]) => `${f.split(':')[1]}`).join('/');
    h += `<tr><td>${k}</td><td>${fmts}</td><td>${qs}</td><td>${A.file_bytes[k] ? Math.round(A.file_bytes[k].mean) : '–'}</td><td>${ex}</td></tr>`; }
  h += '</tbody></table></div></div>';
  const cs = A.color_stats;
  if (cs) h += `<div style="min-width:0"><div class="eyebrow" style="margin-bottom:8px">Pixel statistics (train)</div><div class="scroll-x"><table class="tbl"><thead><tr><th>Stat</th><th class="real">Real</th><th class="fake">AI</th></tr></thead><tbody>
    <tr><td>Mean RGB</td><td>${cs.REAL.mean_rgb.map(v => v.toFixed(0)).join(' / ')}</td><td>${cs.FAKE.mean_rgb.map(v => v.toFixed(0)).join(' / ')}</td></tr>
    <tr><td>Std RGB</td><td>${cs.REAL.std_rgb.map(v => v.toFixed(0)).join(' / ')}</td><td>${cs.FAKE.std_rgb.map(v => v.toFixed(0)).join(' / ')}</td></tr>
    <tr><td>Saturation</td><td>${cs.REAL.saturation.toFixed(1)}</td><td>${cs.FAKE.saturation.toFixed(1)}</td></tr>
    <tr><td>High-freq energy</td><td>${cs.REAL.hf_energy.toFixed(2)}</td><td>${cs.FAKE.hf_energy.toFixed(2)}</td></tr></tbody></table></div></div>`;
  if (A.shortcut_probe) { h += `<div style="min-width:0"><div class="eyebrow" style="margin-bottom:8px">Shortcut probes (test accuracy)</div><div class="scroll-x"><table class="tbl"><thead><tr><th>Features only</th><th>Accuracy</th></tr></thead><tbody>` +
    A.shortcut_probe.map(p => `<tr><td>${esc(p.name)}</td><td>${pct(p.acc, 1)}</td></tr>`).join('') + `</tbody></table></div><p class="muted" style="font-size:.8rem;margin-top:8px">${esc(A.shortcut_note || '')}</p></div>`; }
  $('#auditBox').innerHTML = h + '</div>';
}

function renderRobustGrid() {
  const el = $('#robustGrid'); if (el.dataset.done) return; el.dataset.done = 1;
  const keys = ORDER.filter(k => E[k].robustness);
  const corr = Object.keys(E[D.main_eval].robustness).filter(k => !['n', 'clean'].includes(k));
  for (const c of corr) {
    const d = document.createElement('div'); d.innerHTML = `<div class="eyebrow" style="margin-bottom:4px">${esc(E[D.main_eval].robustness[c].label)}</div><div></div>`; el.append(d);
    const lv = E[D.main_eval].robustness[c].rows.map(r => r.level), rev = c === 'jpeg' || c === 'rescale' || c === 'crop';
    const clean = rev ? (c === 'jpeg' ? 100 : 1) : 0, all = [clean, ...lv];
    const lo = Math.min(...all), hi = Math.max(...all);
    let ymin = 1; keys.forEach(k => E[k].robustness[c].rows.forEach(r => ymin = Math.min(ymin, r.accuracy)));
    ymin = Math.max(0.4, Math.floor(ymin * 10) / 10);
    chart(d.lastChild, { h: 220, w: 420, label: c, x: { min: rev ? hi : lo, max: rev ? lo : hi, ticks: all.filter((_, i) => i % 2 === 0), label: '' }, y: { min: ymin, max: 1, ticks: niceTicks(ymin, 1), fmt: v => pct(v, 0) },
      series: keys.map(k => ({ color: MCOL[k], dots: true, r: 2.5, pts: [[clean, E[k].robustness.clean.accuracy], ...E[k].robustness[c].rows.map(r => [r.level, r.accuracy])] })), m: { b: 24 } });
  }
  const lg = document.createElement('div'); lg.className = 'legend'; lg.style.gridColumn = '1/-1'; el.append(lg);
  legend(lg, keys.map(k => [MCOL[k], D.eval_labels[k].name]));
}

// ------------------------------------------------------------------ method
let methodDone = false;
function renderMethod() {
  if (methodDone) return; methodDone = true;
  $('#flow').innerHTML = D.method.flow.map(f => `<div><span class="eyebrow">${esc(f[0])}</span><b>${esc(f[1])}</b><span>${esc(f[2])}</span></div>`).join('');
  $('#methodGrid').innerHTML = D.method.cards.map(c => `<div class="panel"><h3>${esc(c.title)}</h3><div class="prose" style="margin-top:10px;font-size:.9rem">${c.html}</div></div>`).join('');
}

// ------------------------------------------------------------------ wiring
function logo() { const c = $('#logo'), ctx = c.getContext('2d'); for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) { const f = (x + y * 0.6 + Math.sin(x * 1.7 + y) * 1.2) > 5.2; ctx.fillStyle = f ? `hsl(${14 + y * 3} 95% ${52 + (x % 2) * 6}%)` : `hsl(${216 + x * 2} 90% ${54 + (y % 2) * 6}%)`; ctx.fillRect(x, y, 1, 1); } }
function init() {
  logo();
  $('#jpegQ').textContent = D.jpeg_q;
  $('#buildInfo').textContent = D.build;
  CLASSES.forEach((c, i) => $('#fClass').insertAdjacentHTML('beforeend', `<option value="${i}">${c}</option>`));
  if (!D.samples.c.some(c => c >= 0)) $('#fClass').hidden = true;
  shuffleStrip(); $('#shuffle').onclick = shuffleStrip;
  const drop = $('#drop');
  $('#file').onchange = e => handleFile(e.target.files[0]);
  ['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', e => handleFile(e.dataTransfer.files[0]));
  window.addEventListener('paste', e => { const f = [...(e.clipboardData?.files || [])][0]; if (f) handleFile(f); });
  $('#optJpeg').onchange = async () => { if (S.rawUpload) { let u = S.rawUpload; if ($('#optJpeg').checked) u = await jpegU8(u, D.jpeg_q); setImage(u, { src: `${S.rawName || 'upload'} · ${S.rawDims[0]}×${S.rawDims[1]} → 32×32${$('#optJpeg').checked ? ' · JPEG q' + D.jpeg_q : ''}` }); } };
  $('#modelSeg').onclick = e => { const b = e.target.closest('button'); if (!b) return; S.sel = b.dataset.m; $$('#modelSeg button').forEach(x => x.setAttribute('aria-pressed', x === b)); S.attackDirty = true; analyze(); };
  $('#camSeg').onclick = e => { const b = e.target.closest('button'); if (!b) return; S.camT = b.dataset.t; $$('#camSeg button').forEach(x => x.setAttribute('aria-pressed', x === b)); analyze(); };
  $('#opacity').oninput = e => { S.opacity = e.target.value / 100; $('#opV').textContent = e.target.value + '%'; redrawOverlays(); };
  ['#kJ', '#kB', '#kN', '#kS', '#kC'].forEach(id => $(id).addEventListener('input', stressUpdate));
  $('#sReset').onclick = () => { $('#kJ').value = 100; $('#kB').value = 0; $('#kN').value = 0; $('#kS').value = 100; $('#kC').value = 100; stressUpdate(); };
  $('#sUse').onclick = () => { if (!S.stressImg) return; const p = stressParams(); setImage(Uint8Array.from(S.stressImg), { truth: S.truth, cls: S.cls, src: `${S.src} · corrupted (q${p.q}, σ${p.b}, n${p.n}, ×${p.s}, crop ${p.c})` }); location.hash = '#analyze'; };
  $('#sweepSeg').onclick = e => { const b = e.target.closest('button'); if (!b) return; sweepKey = b.dataset.c; $$('#sweepSeg button').forEach(x => x.setAttribute('aria-pressed', x === b)); sweep(); };
  $('#kEps').oninput = e => $('#vEps').textContent = e.target.value; $('#kSteps').oninput = e => $('#vSteps').textContent = e.target.value;
  $('#runAttack').onclick = runAttack;
  ['#fTruth', '#fClass', '#fRes'].forEach(id => $(id).onchange = renderGallery);
  // start on a correctly-classified AI sample so the first frame is meaningful
  const first = D.samples.featured ?? 0; useSample(first);
  route();
  loadModels();
}
init();
})();
