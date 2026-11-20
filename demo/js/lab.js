/* Live leakage lab: a faithful, miniature version of the study protocol.
   - synthetic n × p data, class ratio ~65/35 like Golub (47 ALL / 25 AML)
   - 10 informative features shifted by d (the "label signal"); d = 0 is pure noise
   - stratified 3-fold × 5-repeat CV (15 outer folds)
   - ANOVA F-test top-k selector: SAFE fits on training rows only,
     LEAKY fits once on all rows (held-out labels included)
   - k-NN (k = 3) with standardisation fit on the training rows only
   - macro-F1 per fold, identical folds for both conditions (paired)        */
(function () {
  "use strict";
  const { el, svg, linear, fmt, hover, row, mount, rerender, tween } = window.Viz;

  const P_STOPS = [100, 200, 500, 1000, 2000, 3000, 5000, 7128, 10000, 12600];
  const N_INFORMATIVE = 10;
  const REPEATS = 5;
  const FOLDS = 3;

  /* ── Seeded RNG ── */
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gaussian(rng) {
    let u = 0;
    while (u === 0) u = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
  }
  function shuffle(arr, rng) {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    return arr;
  }

  /* ── Data ── */
  function generate(n, p, d, seed) {
    const rng = mulberry32(seed);
    const n1 = Math.max(3, Math.round(n * 0.35));
    const y = new Uint8Array(n);
    for (let i = 0; i < n1; i++) y[i] = 1;
    shuffle(y, rng);
    const X = new Float64Array(p * n); // feature-major: X[j * n + i]
    for (let j = 0; j < p; j++) {
      const off = j * n;
      const shift = j < N_INFORMATIVE ? d : 0;
      for (let i = 0; i < n; i++) X[off + i] = gaussian(rng) + (y[i] ? shift : 0);
    }
    return { X, y, n, p };
  }

  function stratifiedFolds(y, rng) {
    const byClass = [[], []];
    for (let i = 0; i < y.length; i++) byClass[y[i]].push(i);
    const folds = Array.from({ length: FOLDS }, () => []);
    let c = 0;
    byClass.forEach((idx) => shuffle(idx, rng).forEach((i) => folds[c++ % FOLDS].push(i)));
    return folds;
  }

  /* Two-class ANOVA F statistic for every feature over the given rows. */
  function fScores(data, rows) {
    const { X, y, n, p } = data;
    const out = new Float64Array(p);
    const m = rows.length;
    let n1 = 0;
    for (const i of rows) n1 += y[i];
    const n0 = m - n1;
    for (let j = 0; j < p; j++) {
      const off = j * n;
      let s0 = 0, s1 = 0, q0 = 0, q1 = 0;
      for (const i of rows) {
        const v = X[off + i];
        if (y[i]) { s1 += v; q1 += v * v; } else { s0 += v; q0 += v * v; }
      }
      const mu0 = s0 / n0, mu1 = s1 / n1, mu = (s0 + s1) / m;
      const between = n0 * (mu0 - mu) ** 2 + n1 * (mu1 - mu) ** 2;
      const within = (q0 - n0 * mu0 * mu0) + (q1 - n1 * mu1 * mu1);
      out[j] = within > 0 ? between / (within / (m - 2)) : 0;
    }
    return out;
  }

  function topK(scores, k) {
    const idx = Array.from(scores.keys());
    idx.sort((a, b) => scores[b] - scores[a]);
    return idx.slice(0, k);
  }

  function knn(data, feats, train, test) {
    const { X, y, n } = data;
    const k = feats.length;
    const mean = new Float64Array(k), sd = new Float64Array(k);
    feats.forEach((f, a) => {
      const off = f * n;
      let s = 0, q = 0;
      for (const i of train) { s += X[off + i]; q += X[off + i] ** 2; }
      const mu = s / train.length;
      mean[a] = mu;
      sd[a] = Math.sqrt(Math.max(q / train.length - mu * mu, 0)) || 1;
    });
    const z = (i, a) => (X[feats[a] * n + i] - mean[a]) / sd[a];
    const trainZ = train.map((i) => Float64Array.from({ length: k }, (_, a) => z(i, a)));
    return test.map((i) => {
      const q = Float64Array.from({ length: k }, (_, a) => z(i, a));
      const best = [[Infinity, 0], [Infinity, 0], [Infinity, 0]];
      trainZ.forEach((t, r) => {
        let dist = 0;
        for (let a = 0; a < k; a++) dist += (q[a] - t[a]) ** 2;
        if (dist < best[2][0]) {
          best[2] = [dist, y[train[r]]];
          best.sort((u, v) => u[0] - v[0]);
        }
      });
      return best[0][1] + best[1][1] + best[2][1] >= 2 ? 1 : 0;
    });
  }

  function macroF1(truth, pred) {
    let f = 0;
    for (const c of [0, 1]) {
      let tp = 0, fp = 0, fn = 0;
      truth.forEach((t, i) => {
        if (pred[i] === c && t === c) tp++;
        else if (pred[i] === c) fp++;
        else if (t === c) fn++;
      });
      f += tp ? (2 * tp) / (2 * tp + fp + fn) : 0;
    }
    return f / 2;
  }

  function jaccardMean(sets) {
    let total = 0, pairs = 0;
    for (let a = 0; a < sets.length; a++) {
      const A = new Set(sets[a]);
      for (let b = a + 1; b < sets.length; b++) {
        let inter = 0;
        sets[b].forEach((f) => { if (A.has(f)) inter++; });
        total += inter / (A.size + sets[b].length - inter);
        pairs++;
      }
    }
    return pairs ? total / pairs : 1;
  }

  /* ── UI state ── */
  const $ = (id) => document.getElementById(id);
  const state = { folds: [], history: [], running: false, params: null };

  function params() {
    const s = +$("i-s").value;
    return {
      n: +$("i-n").value,
      p: P_STOPS[+$("i-p").value],
      k: +$("i-k").value,
      d: s / 10,
    };
  }

  function syncOutputs() {
    const pr = params();
    $("o-n").textContent = pr.n;
    $("o-p").textContent = fmt.int(pr.p);
    $("o-k").textContent = pr.k;
    $("o-s").textContent = pr.d === 0 ? "none (noise)" : `d = ${pr.d.toFixed(1)}`;
    const ratio = Math.round(pr.p / pr.n);
    const ntrain = Math.round((pr.n * 2) / 3);
    $("ratio-line").innerHTML =
      `<b>${ratio}:1</b> features per sample. Each fold trains on ≈<b>${ntrain}</b> rows and tests on ≈<b>${pr.n - ntrain}</b>. ` +
      (pr.d === 0 ? "No feature carries real information." : `${N_INFORMATIVE} of ${fmt.int(pr.p)} features are truly informative.`);
    document.querySelectorAll(".controls input[type=range]").forEach((r) => {
      r.style.setProperty("--fill", ((r.value - r.min) / (r.max - r.min)) * 100 + "%");
    });
  }

  function setPreset(name) {
    const presets = {
      noise: { n: 40, p: 4, k: 20, s: 0 },
      golub: { n: 72, p: 7, k: 50, s: 12 },
      tiny: { n: 20, p: 6, k: 20, s: 8 },
      signal: { n: 100, p: 3, k: 10, s: 16 },
    };
    const pr = presets[name];
    $("i-n").value = pr.n; $("i-p").value = pr.p; $("i-k").value = pr.k; $("i-s").value = pr.s;
    document.querySelectorAll(".presets .chip").forEach((c) => c.classList.toggle("active", c.dataset.preset === name));
    syncOutputs();
    run();
  }

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  async function run() {
    if (state.running) return;
    state.running = true;
    const btn = $("btn-run");
    btn.disabled = true;
    btn.classList.add("running");

    const pr = params();
    state.params = pr;
    const seed = (Math.random() * 1e9) | 0;
    $("seed").textContent = seed.toString(16).padStart(8, "0");
    state.folds = [];
    rerender($("lab-folds"));
    await sleep(30); // let the UI paint before heavy work

    const data = generate(pr.n, pr.p, pr.d, seed);
    const all = Array.from({ length: pr.n }, (_, i) => i);
    const leakySet = topK(fScores(data, all), pr.k); // sees every label, held-out included
    const rng = mulberry32(seed ^ 0x9e3779b9);
    const safeSets = [];

    for (let r = 0; r < REPEATS; r++) {
      const folds = stratifiedFolds(data.y, rng);
      for (let f = 0; f < FOLDS; f++) {
        const test = folds[f];
        const train = folds.filter((_, g) => g !== f).flat();
        const safeSet = topK(fScores(data, train), pr.k);
        safeSets.push(safeSet);
        const truth = test.map((i) => data.y[i]);
        const safe = macroF1(truth, knn(data, safeSet, train, test));
        const leaky = macroF1(truth, knn(data, leakySet, train, test));
        state.folds.push({ safe, leaky });
        updateMeters(false);
        rerender($("lab-folds"));
        await sleep(55);
      }
    }

    const mean = (k) => state.folds.reduce((s, f) => s + f[k], 0) / state.folds.length;
    const result = { safe: mean("safe"), leaky: mean("leaky"), d: pr.d, n: pr.n, p: pr.p };
    state.history.push(result);
    if (state.history.length > 24) state.history.shift();

    $("st-safe").textContent = jaccardMean(safeSets).toFixed(2);
    $("st-leaky").textContent = "1.00";
    if (pr.d > 0) {
      const real = (set) => set.filter((f) => f < N_INFORMATIVE).length;
      const safeReal = safeSets.reduce((s, set) => s + real(set), 0) / safeSets.length;
      $("tr-safe").textContent = safeReal.toFixed(1);
      $("tr-leaky").textContent = String(real(leakySet));
    } else {
      $("tr-safe").textContent = "0";
      $("tr-leaky").textContent = "0";
    }

    updateMeters(true);
    rerender($("lab-history"));
    document.querySelector(".meters").classList.remove("flash");
    void document.querySelector(".meters").offsetWidth;
    document.querySelector(".meters").classList.add("flash");

    btn.disabled = false;
    btn.classList.remove("running");
    state.running = false;
  }

  function updateMeters(final) {
    const fs = state.folds;
    if (!fs.length) return;
    const safe = fs.reduce((s, f) => s + f.safe, 0) / fs.length;
    const leaky = fs.reduce((s, f) => s + f.leaky, 0) / fs.length;
    const inf = leaky - safe;
    tween($("m-safe"), safe, { duration: 250 });
    tween($("m-leaky"), leaky, { duration: 250 });
    tween($("m-inf"), inf, { duration: 250, format: (v) => fmt.signed(v) });
    $("mf-safe").style.width = safe * 100 + "%";
    $("mf-leaky").style.width = leaky * 100 + "%";
    if (!final) {
      $("m-verdict").textContent = `Running fold ${fs.length} of 15…`;
      return;
    }
    const pr = state.params;
    let msg;
    if (pr.d === 0) {
      msg = `The labels are random, so the honest score is about 0.5. The leaky pipeline still reports <b>${leaky.toFixed(2)}</b>. That number is all leakage.`;
    } else if (inf > 0.05) {
      msg = `Leakage adds <b>${fmt.signed(inf, 2)}</b>. Weak signal and small <i>n</i> make the selector's peek at the test labels worth more.`;
    } else {
      msg = `With real signal the gap shrinks to <b>${fmt.signed(inf, 3)}</b>, close to the Golub study (+0.01).`;
    }
    $("m-verdict").innerHTML = msg;
  }

  /* ── Charts ── */
  function renderFolds() {
    const box = $("lab-folds");
    const { root, w, h } = svg(box);
    const m = { l: 40, r: 52, t: 10, b: 26 };
    const x = linear(0.5, 15.5, m.l, w - m.r);
    const y = linear(0, 1, h - m.b, m.t);
    window.Viz.yAxis(root, y, m.l, w - m.r, { ticks: [0, 0.25, 0.5, 0.75, 1] });
    el("line", { x1: m.l, x2: w - m.r, y1: y(0.5), y2: y(0.5), style: "stroke:var(--text-2);stroke-dasharray:3 4;stroke-width:1.2" }, root);
    el("text", { x: w - m.r + 8, y: y(0.5) + 4, cls: "ax-label", text: "chance" }, root);
    for (let i = 1; i <= 15; i++) {
      el("text", { x: x(i), y: h - 8, "text-anchor": "middle", cls: "ax-label", text: i }, root);
    }
    state.folds.forEach((f, i) => {
      const cx = x(i + 1);
      const g = el("g", null, root);
      el("line", { x1: cx, x2: cx, y1: y(f.safe), y2: y(f.leaky), style: "stroke:var(--axis);stroke-width:2" }, g);
      el("circle", { cx, cy: y(f.safe), r: 5.5, style: "fill:var(--safe);stroke:var(--surface);stroke-width:2" }, g);
      el("circle", { cx, cy: y(f.leaky), r: 5.5, style: "fill:var(--leaky);stroke:var(--surface);stroke-width:2" }, g);
      const hit = el("rect", { x: cx - 12, y: m.t, width: 24, height: h - m.t - m.b, style: "fill:transparent" }, g);
      hover(hit, () => `<div class="tt-h">Fold ${i + 1}</div>` +
        row("Safe", fmt.f3(f.safe), "var(--safe)") + row("Leaky", fmt.f3(f.leaky), "var(--leaky)") +
        row("Δ", fmt.signed(f.leaky - f.safe)));
    });
  }

  function renderHistory() {
    const box = $("lab-history");
    const { root, w, h } = svg(box);
    const m = { l: 40, r: 12, t: 8, b: 20 };
    const hist = state.history;
    const slots = Math.max(10, hist.length);
    const x = linear(-0.5, slots - 0.5, m.l, w - m.r);
    const y = linear(0.2, 1, h - m.b, m.t);
    window.Viz.yAxis(root, y, m.l, w - m.r, { ticks: [0.25, 0.5, 0.75, 1] });
    el("line", { x1: m.l, x2: w - m.r, y1: y(0.5), y2: y(0.5), style: "stroke:var(--text-2);stroke-dasharray:3 4;stroke-width:1.2" }, root);
    if (!hist.length) {
      el("text", { x: (m.l + w) / 2, y: h / 2, "text-anchor": "middle", cls: "ax-label", text: "Each run adds a pair of dots here" }, root);
      return;
    }
    hist.forEach((r, i) => {
      const cx = x(i);
      const g = el("g", null, root);
      el("line", { x1: cx, x2: cx, y1: y(r.safe), y2: y(r.leaky), style: "stroke:var(--axis);stroke-width:2" }, g);
      el("circle", { cx, cy: y(r.safe), r: 4.5, style: "fill:var(--safe);stroke:var(--surface);stroke-width:1.5" }, g);
      el("circle", { cx, cy: y(r.leaky), r: 4.5, style: "fill:var(--leaky);stroke:var(--surface);stroke-width:1.5" }, g);
      const hit = el("rect", { x: cx - 10, y: m.t, width: 20, height: h - m.t - m.b, style: "fill:transparent" }, g);
      hover(hit, () => `<div class="tt-h">Run ${i + 1}</div>` +
        row("n × p", `${r.n} × ${fmt.int(r.p)}`) + row("signal d", r.d.toFixed(1)) +
        row("Safe", fmt.f3(r.safe), "var(--safe)") + row("Leaky", fmt.f3(r.leaky), "var(--leaky)"));
    });
  }

  function init() {
    document.querySelectorAll(".controls input[type=range]").forEach((r) => r.addEventListener("input", () => {
      document.querySelectorAll(".presets .chip").forEach((c) => c.classList.remove("active"));
      syncOutputs();
    }));
    document.querySelectorAll(".presets .chip").forEach((c) => c.addEventListener("click", () => setPreset(c.dataset.preset)));
    $("btn-run").addEventListener("click", run);
    $("btn-reset").addEventListener("click", () => { state.history = []; rerender($("lab-history")); });
    syncOutputs();
    mount($("lab-folds"), renderFolds);
    mount($("lab-history"), renderHistory);
  }

  window.Lab = { init, run };
})();
