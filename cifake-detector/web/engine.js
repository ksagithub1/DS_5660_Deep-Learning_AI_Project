// In-browser inference engine (TensorFlow.js). Rebuilds the exact PyTorch
// forward pass from BN-folded float16 weights; Grad-CAM, saliency and
// adversarial attacks use tf.grad (true autodiff in the page).
//
// Performance notes: every public call is async and reads results back with
// tensor.data() (never dataSync), so the GPU works while the page stays
// responsive. Intermediate activations are freed block by block (tf.tidy keeps
// tensors saved for backprop, so gradients are unaffected), which keeps GPU
// memory flat for batched ResNet passes at 224 px.
const Engine = (() => {
  const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
  const yieldUI = () => new Promise(r => setTimeout(r, 0));
  let H2F = null;
  function halfTable() {
    if (H2F) return H2F;
    H2F = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
      H2F[h] = e === 0 ? s * Math.pow(2, -14) * (f / 1024)
        : e === 31 ? (f ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    return H2F;
  }

  async function fetchBytes(url, onBytes) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`Could not load ${url} (HTTP ${r.status})`);
    if (!r.body || !r.body.getReader) { const b = new Uint8Array(await r.arrayBuffer()); onBytes(b.length); return b; }
    const reader = r.body.getReader(), parts = []; let n = 0;
    for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); n += value.length; onBytes(value.length); }
    const out = new Uint8Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
    return out;
  }

  async function load(base, name, onProgress = () => {}) {
    const man = await (await fetch(`${base}${name}.json`)).json();
    const buf = new Uint8Array(man.bytes); let off = 0, got = 0;
    // fetch shards in parallel, keep order
    const blobs = await Promise.all(man.shards.map(s => fetchBytes(base + s, n => { got += n; onProgress(got / man.bytes); })));
    for (const b of blobs) { buf.set(b, off); off += b.length; }
    const tab = halfTable(), h = new Uint16Array(buf.buffer), W = {};
    let sinceYield = 0;
    for (const t of man.tensors) {
      const f = new Float32Array(t.n), o = t.offset / 2;
      for (let i = 0; i < t.n; i++) f[i] = tab[h[o + i]];
      W[t.name] = tf.tensor(f, t.shape);
      if ((sinceYield += t.n) > 2e6) { sinceYield = 0; await yieldUI(); } // keep the page responsive while decoding
    }
    const model = man.arch.type === 'resnet50' ? resnet(W, man) : baseline(W, man);
    model.manifest = man; model.T = man.temperature || 1;
    await warmup(model);
    return model;
  }

  // Compile the shaders used by predict / Grad-CAM / saliency up front. With
  // KHR_parallel_shader_compile the compile runs off the main thread.
  async function warmup(model) {
    const be = tf.backend();
    const run = () => tf.tidy(() => {
      const x = tf.zeros([1, 32, 32, 3]);
      const a = model.features(x);
      const z = model.head(a);
      const g1 = tf.grad(A => tf.sum(model.head(A)))(a);
      const g2 = tf.grad(X => tf.sum(model.logits(X)))(x);
      return [z, g1, g2];
    });
    if (tf.getBackend() === 'webgl' && be.checkCompileCompletionAsync) {
      try {
        tf.env().set('ENGINE_COMPILE_ONLY', true);
        const outs = run();
        tf.env().set('ENGINE_COMPILE_ONLY', false);
        await be.checkCompileCompletionAsync();
        be.getUniformLocations();
        tf.dispose(outs);
      } catch (e) { tf.env().set('ENGINE_COMPILE_ONLY', false); console.warn('parallel compile unavailable', e); }
    }
    const outs = run(); await Promise.all(outs.map(t => t.data())); tf.dispose(outs);
  }

  function conv(x, W, n, stride, pad, relu = true) {
    return tf.tidy(() => {
      const y = tf.add(tf.conv2d(x, W[n + '.w'], stride, pad), W[n + '.b']);
      return relu ? tf.relu(y) : y;
    });
  }

  function resnet(W, man) {
    const { mode, size } = man.arch;
    const mean = tf.tensor(MEAN, [1, 1, 1, 3]), std = tf.tensor(STD, [1, 1, 1, 3]);
    const nblocks = [3, 4, 6, 3];
    function block(x, p, stride) {
      return tf.tidy(() => {
        let o = conv(x, W, p + '.conv1', 1, 0);
        o = conv(o, W, p + '.conv2', stride, 1);
        o = conv(o, W, p + '.conv3', 1, 0, false);
        const id = W[p + '.down.w'] ? conv(x, W, p + '.down', stride, 0, false) : x;
        return tf.relu(tf.add(o, id));
      });
    }
    function stage(x, li) { // frees each block's input once the next block has it (never the caller's x)
      for (let b = 0; b < nblocks[li - 1]; b++) {
        const prev = x; x = block(prev, `layer${li}.${b}`, b === 0 && li > 1 ? 2 : 1);
        if (b > 0) prev.dispose();
      }
      return x;
    }
    function pre(x) {
      return tf.tidy(() => {
        if (mode === 'upsample' && size !== 32) x = tf.image.resizeBilinear(x, [size, size], false, true);
        return tf.div(tf.sub(x, mean), std);
      });
    }
    // Run up to `upto` (1-4). keep=true returns every stage (pipeline view);
    // keep=false frees each stage as soon as the next one exists.
    function trace(x, upto = 4, keep = true) {
      const out = { input: x };
      let h = pre(x); if (keep) out.pre = h;
      const p0 = h;
      h = mode === 'cifar_stem' ? conv(p0, W, 'conv1', 1, 1) : tf.tidy(() => tf.maxPool(conv(p0, W, 'conv1', 2, 3), 3, 2, 1));
      if (!keep) p0.dispose();
      out.stem = h;
      for (let li = 1; li <= upto; li++) {
        const prev = h; h = stage(prev, li); out['layer' + li] = h;
        if (!keep) prev.dispose();
      }
      return out;
    }
    const features = x => trace(x, 3, false).layer3;
    const head = a => tf.tidy(() => { const l4 = stage(a, 4); return tf.add(tf.matMul(tf.mean(l4, [1, 2]), W['fc.w']), W['fc.b']); });
    const logits = x => tf.tidy(() => { const a = features(x); const z = head(a); a.dispose(); return z; });
    return { kind: 'resnet50', features, head, trace, logits, camLayer: 'layer3' };
  }

  function baseline(W) {
    const features = x => tf.tidy(() => {
      x = tf.sub(tf.mul(x, 2), 1);
      x = tf.maxPool(conv(x, W, 'conv1', 1, 'valid'), 2, 2, 'valid');
      return conv(x, W, 'conv2', 1, 'valid');
    });
    const head = a => tf.tidy(() => {
      let x = tf.maxPool(a, 2, 2, 'valid');
      x = tf.reshape(x, [x.shape[0], -1]);
      x = tf.relu(tf.add(tf.matMul(x, W['fc1.w']), W['fc1.b']));
      return tf.add(tf.matMul(x, W['fc2.w']), W['fc2.b']);
    });
    const trace = x => { const a = features(x); return { input: x, conv2: a }; };
    return { kind: 'baseline', features, head, trace, logits: x => tf.tidy(() => head(features(x))), camLayer: 'conv2' };
  }

  // ---------------------------------------------------------------- helpers
  const toTensor = (u8, n = 1) => tf.tidy(() => tf.div(tf.tensor(Float32Array.from(u8), [n, 32, 32, 3]), 255));
  const softmax2 = (a, b) => { const m = Math.max(a, b), ea = Math.exp(a - m), eb = Math.exp(b - m); return [ea / (ea + eb), eb / (ea + eb)]; };
  async function read(t) { try { return await t.data(); } finally { t.dispose(); } }

  async function predict(model, u8) { // u8: Uint8Array(32*32*3) RGB
    const zz = await read(tf.tidy(() => model.logits(toTensor(u8))));
    const raw = softmax2(zz[0], zz[1]), cal = softmax2(zz[0] / model.T, zz[1] / model.T);
    return { pReal: cal[0], pFake: cal[1], rawFake: raw[1], logits: [zz[0], zz[1]] };
  }

  async function predictBatch(model, u8s, bs = 16) {
    const out = [];
    for (let i = 0; i < u8s.length; i += bs) {
      const chunk = u8s.slice(i, i + bs), n = chunk.length, buf = new Uint8Array(n * 3072);
      chunk.forEach((u, j) => buf.set(u, j * 3072));
      const zz = await read(tf.tidy(() => model.logits(toTensor(buf, n))));
      for (let j = 0; j < n; j++) out.push(softmax2(zz[j * 2] / model.T, zz[j * 2 + 1] / model.T)[1]);
    }
    return out;
  }

  // Grad-CAM on the model's target layer; target = 0 (Real) / 1 (AI) / null (predicted)
  async function gradcam(model, u8, target = null) {
    const [cam, z] = tf.tidy(() => {
      const x = toTensor(u8), a = model.features(x);
      const z = model.head(a);
      const idx = target == null ? tf.argMax(z, 1) : tf.tensor1d([target], 'int32');
      const mask = tf.oneHot(idx, 2).toFloat();
      const g = tf.grad(A => tf.sum(tf.mul(model.head(A), mask)))(a);
      const w = tf.mean(g, [1, 2], true);
      return [tf.relu(tf.sum(tf.mul(w, a), -1)).squeeze([0]), z];
    });
    const [h, w] = cam.shape;
    const [arr, zz] = await Promise.all([read(cam), read(z)]);
    let mx = 0; for (let i = 0; i < arr.length; i++) if (arr[i] > mx) mx = arr[i];
    mx += 1e-8;
    const t = target ?? (zz[1] > zz[0] ? 1 : 0);
    return { cam: Float32Array.from(arr, v => v / mx), h, w, target: t };
  }

  // SmoothGrad input saliency (|grad| averaged over noisy copies); ResNet runs in chunks to bound memory
  async function smoothgrad(model, u8, target, n = 12, sigma = 0.08) {
    const chunk = model.kind === 'resnet50' ? 4 : n;
    const x = toTensor(u8); let acc = null;
    for (let i = 0; i < n; i += chunk) {
      const m = Math.min(chunk, n - i);
      const s = tf.tidy(() => {
        const xs = tf.add(tf.tile(x, [m, 1, 1, 1]), tf.randomNormal([m, 32, 32, 3], 0, sigma));
        const g = tf.grad(X => tf.sum(tf.slice(model.logits(X), [0, target], [m, 1])))(xs);
        const s = tf.sum(tf.sum(tf.abs(g), -1), 0);
        return acc ? tf.add(acc, s) : s;
      });
      if (acc) acc.dispose(); acc = s;
      await yieldUI();
    }
    x.dispose();
    const arr = Float32Array.from(await read(acc), v => v / n);
    const sorted = Float32Array.from(arr).sort(), cap = sorted[Math.floor(arr.length * 0.99)] + 1e-8;
    return Float32Array.from(arr, v => Math.min(1, v / cap));
  }

  // Occlusion sensitivity: drop in P(target) when a patch is replaced by the image mean
  async function occlusion(model, u8, target, patch = 8, stride = 4) {
    const mean = [0, 1, 2].map(c => { let s = 0; for (let i = c; i < 3072; i += 3) s += u8[i]; return s / 1024; });
    const pos = []; for (let y = 0; y + patch <= 32; y += stride) for (let x = 0; x + patch <= 32; x += stride) pos.push([y, x]);
    const imgs = pos.map(([y0, x0]) => { const c = Uint8Array.from(u8);
      for (let y = y0; y < y0 + patch; y++) for (let x = x0; x < x0 + patch; x++) for (let k = 0; k < 3; k++) c[(y * 32 + x) * 3 + k] = mean[k];
      return c; });
    const all = await predictBatch(model, [u8, ...imgs]); // base image rides along in the first batch
    const base = all[0], ps = all.slice(1);
    const pT = target === 1 ? base : 1 - base;
    const acc = new Float32Array(1024), cnt = new Float32Array(1024);
    pos.forEach(([y0, x0], i) => { const d = pT - (target === 1 ? ps[i] : 1 - ps[i]);
      for (let y = y0; y < y0 + patch; y++) for (let x = x0; x < x0 + patch; x++) { acc[y * 32 + x] += d; cnt[y * 32 + x]++; } });
    let mx = 1e-6; for (let i = 0; i < 1024; i++) { acc[i] = cnt[i] ? Math.max(0, acc[i] / cnt[i]) : 0; mx = Math.max(mx, acc[i]); }
    return { map: acc.map(v => v / mx), maxDrop: mx };
  }

  // Targeted PGD (L-inf) towards `toClass`; returns perturbed image + trajectory
  async function attack(model, u8, toClass, eps = 4 / 255, steps = 10, onStep = () => {}) {
    const alpha = eps / 4; const traj = [];
    let adv = toTensor(u8); const x0 = toTensor(u8);
    for (let s = 0; s < steps; s++) {
      onStep(s, steps); await yieldUI();
      const next = tf.tidy(() => {
        const g = tf.grad(X => tf.neg(tf.sum(tf.slice(tf.logSoftmax(model.logits(X)), [0, toClass], [1, 1]))))(adv);
        let x = tf.sub(adv, tf.mul(tf.sign(g), alpha));
        x = tf.clipByValue(tf.minimum(tf.maximum(x, tf.sub(x0, eps)), tf.add(x0, eps)), 0, 1);
        return x;
      });
      adv.dispose(); adv = next;
      const zz = await read(tf.tidy(() => model.logits(tf.round(tf.mul(adv, 255)).div(255))));
      traj.push(softmax2(zz[0] / model.T, zz[1] / model.T)[1]);
    }
    const out = Uint8Array.from(await read(tf.tidy(() => tf.round(tf.mul(adv, 255)))));
    adv.dispose(); x0.dispose();
    return { u8: out, traj };
  }

  // Feature maps of several stages from ONE forward pass: top-k channels by mean
  // activation, selected on the GPU so only k maps per stage are read back
  async function featureMaps(model, u8, stages, k = 6) {
    const sel = tf.tidy(() => {
      const tr = model.trace(toTensor(u8)), out = {};
      for (const s of stages) {
        const t = tr[s]; if (!t) continue;
        const [, h, w, c] = t.shape;
        const { indices } = tf.topk(tf.mean(t, [0, 1, 2]), Math.min(k, c));
        const maps = tf.gather(t.squeeze([0]), indices, 2);             // h, w, k
        const norm = tf.div(maps, tf.maximum(tf.max(maps, [0, 1]), 1e-6));
        out[s] = { h, w, c, indices, norm };
      }
      return out;
    });
    const out = {};
    for (const [s, v] of Object.entries(sel)) {
      const [idx, data] = await Promise.all([read(v.indices), read(v.norm)]);
      const kk = idx.length, hw = v.h * v.w;
      out[s] = { h: v.h, w: v.w, c: v.c, maps: Array.from(idx, (ch, j) => { const m = new Float32Array(hw);
        for (let i = 0; i < hw; i++) m[i] = data[i * kk + j];
        return { ch, map: m }; }) };
    }
    return out;
  }

  async function upsampled(model, u8) { // what ResNet actually sees after bilinear upsampling (de-normalised)
    const s = model.manifest.arch.size;
    if (model.kind !== 'resnet50' || model.manifest.arch.mode !== 'upsample') return { size: 32, data: Float32Array.from(u8, v => v / 255) };
    return { size: s, data: await read(tf.tidy(() => tf.image.resizeBilinear(toTensor(u8), [s, s], false, true).clipByValue(0, 1))) };
  }

  return { load, predict, predictBatch, gradcam, smoothgrad, occlusion, attack, featureMaps, upsampled };
})();
