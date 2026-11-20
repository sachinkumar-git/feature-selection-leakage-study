/* Presentation shell + every results chart. Data comes from data.js
   (generated from results/ by demo/build_data.py). */
(function () {
  "use strict";
  const { el, svg, linear, fmt, hover, row, mount, rerender, tween, yAxis } = window.Viz;
  const S = window.STUDY;
  const $ = (id) => document.getElementById(id);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  /* ═════════════════════ Navigation ═════════════════════ */
  const slides = Array.from(document.querySelectorAll(".slide"));
  let current = 0;

  function buildDots() {
    const nav = $("dots");
    slides.forEach((s, i) => {
      const b = document.createElement("button");
      b.dataset.label = s.dataset.title;
      b.setAttribute("aria-label", `Go to ${s.dataset.title}`);
      b.addEventListener("click", () => go(i));
      nav.appendChild(b);
    });
  }

  function go(i) {
    i = Math.max(0, Math.min(slides.length - 1, i));
    slides[i].scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function setCurrent(i) {
    current = i;
    $("current-section").textContent = slides[i].dataset.title;
    $("slide-counter").textContent = `${i + 1} / ${slides.length}`;
    $("progress-bar").style.width = ((i + 1) / slides.length) * 100 + "%";
    document.querySelectorAll("#dots button").forEach((b, j) => b.classList.toggle("active", j === i));
  }

  function watchSlides() {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) {
          e.target.classList.add("in");
          onEnter(e.target.id);
        }
      });
    }, { threshold: 0.18 });
    slides.forEach((s) => io.observe(s));

    const pick = () => {
      const mid = window.innerHeight * 0.4;
      let best = 0;
      slides.forEach((s, i) => { if (s.getBoundingClientRect().top <= mid) best = i; });
      if (best !== current || !$("slide-counter").dataset.init) {
        $("slide-counter").dataset.init = "1";
        setCurrent(best);
      }
    };
    window.addEventListener("scroll", pick, { passive: true });
    pick();
  }

  const entered = new Set();
  function onEnter(id) {
    if (entered.has(id)) return;
    entered.add(id);
    if (id === "hero") countUp();
    if (id === "lab" && !window.__labRan) { window.__labRan = true; setTimeout(() => window.Lab.run(), 500); }
  }

  function keys() {
    document.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const tag = (document.activeElement && document.activeElement.tagName) || "";
      const inRange = tag === "INPUT";
      const help = $("help");
      if (e.key === "Escape") { help.hidden = true; return; }
      if (!help.hidden && e.key !== "?") return;
      if (!inRange && (e.key === "ArrowRight" || e.key === "PageDown" || (e.key === " " && tag !== "BUTTON"))) {
        e.preventDefault(); go(current + 1);
      } else if (!inRange && (e.key === "ArrowLeft" || e.key === "PageUp")) {
        e.preventDefault(); go(current - 1);
      } else if (/^[1-8]$/.test(e.key) && !inRange) {
        go(+e.key - 1);
      } else if (e.key === "r" || e.key === "R") {
        if (slides[current].id !== "lab") go(slides.findIndex((s) => s.id === "lab"));
        window.Lab.run();
      } else if (e.key === "n" || e.key === "N") {
        nextPStep();
      } else if (e.key === "f" || e.key === "F") {
        toggleFull();
      } else if (e.key === "t" || e.key === "T") {
        toggleTheme();
      } else if (e.key === "?") {
        help.hidden = !help.hidden;
      } else if (e.key === "Home") {
        go(0);
      } else if (e.key === "End") {
        go(slides.length - 1);
      }
    });
  }

  function toggleFull() {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
    else document.exitFullscreen?.();
  }

  function toggleTheme() {
    const root = document.documentElement;
    const dark = root.dataset.theme
      ? root.dataset.theme === "dark"
      : !window.matchMedia("(prefers-color-scheme: light)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("leakage-theme", root.dataset.theme); } catch (e) { /* storage unavailable */ }
    Matrix.recolor();
    rerender($("cons-heat"));
  }

  /* ═════════════════════ Hero ═════════════════════ */
  function countUp() {
    document.querySelectorAll("[data-count]").forEach((node, i) => {
      setTimeout(() => tween(node, +node.dataset.count, { duration: 1400, format: fmt.int }), i * 120);
    });
  }

  const Matrix = (() => {
    const canvas = $("matrix");
    const ctx = canvas.getContext("2d");
    const ROWS = 72;
    let cols = 0, vals, img, colors, scan = 0, running = true, last = 0;

    function hexToRgb(h) {
      h = h.replace("#", "");
      if (h.length === 3) h = h.split("").map((c) => c + c).join("");
      const n = parseInt(h, 16);
      return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }
    function recolor() {
      colors = { safe: hexToRgb(css("--safe")), leaky: hexToRgb(css("--leaky")), bg: hexToRgb(css("--bg")) };
    }
    function size() {
      cols = Math.max(80, Math.round((canvas.clientWidth / canvas.clientHeight) * ROWS));
      canvas.width = cols;
      canvas.height = ROWS;
      vals = new Float32Array(cols * ROWS).map(() => (Math.random() * 2 - 1) * Math.random());
      img = ctx.createImageData(cols, ROWS);
    }
    function draw(t) {
      if (!running) return;
      requestAnimationFrame(draw);
      if (t - last < 70) return;
      last = t;
      for (let k = 0; k < cols * 3; k++) {
        const i = (Math.random() * vals.length) | 0;
        vals[i] = Math.max(-1, Math.min(1, vals[i] * 0.85 + (Math.random() * 2 - 1) * 0.35));
      }
      scan = (scan + 0.6) % cols;
      const d = img.data, { safe, leaky, bg } = colors;
      for (let r = 0; r < ROWS; r++) {
        for (let c = 0; c < cols; c++) {
          const v = vals[r * cols + c];
          const near = Math.max(0, 1 - Math.abs(c - scan) / 6);
          const a = Math.min(1, Math.abs(v) * 0.75 + near * 0.5);
          const col = v >= 0 ? leaky : safe;
          const o = (r * cols + c) * 4;
          d[o] = bg[0] + (col[0] - bg[0]) * a;
          d[o + 1] = bg[1] + (col[1] - bg[1]) * a;
          d[o + 2] = bg[2] + (col[2] - bg[2]) * a;
          d[o + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
    }
    function init() {
      recolor(); size();
      window.addEventListener("resize", size);
      new IntersectionObserver(([e]) => {
        const was = running;
        running = e.isIntersecting;
        if (running && !was) requestAnimationFrame(draw);
      }).observe(canvas);
      if (!window.matchMedia("(prefers-reduced-motion: reduce)").matches) requestAnimationFrame(draw);
      else { running = false; draw(1000); }
    }
    return { init, recolor };
  })();

  /* ═════════════════════ Pipeline (the trap) ═════════════════════ */
  const Pipe = (() => {
    const root = $("pipeline");
    let mode = "safe";
    const nodes = {
      data: { x: 20, y: 133, t: "Dataset", s: "72 rows × 7,128 features" },
      train: { x: 235, y: 40, t: "Training fold", s: "48 rows, with labels" },
      test: { x: 235, y: 226, t: "Test fold", s: "24 rows, held out" },
      sel: { x: 450, y: 40, t: "Feature selector", s: "" },
      model: { x: 655, y: 40, t: "Classifier", s: "ID3 / k-NN" },
      score: { x: 655, y: 226, t: "Score", s: "macro-F1" },
    };
    const W = 150, H = 64;
    const edges = {
      e1: "M170,165 C205,165 200,72 235,72",
      e2: "M170,165 C205,165 200,258 235,258",
      e3: "M385,72 L450,72",
      e4: "M600,72 L655,72",
      e5: "M730,104 L730,226",
      e6: "M385,258 L655,258",
      leak: "M385,240 C450,240 525,190 525,104",
    };
    const nodeEls = {}, edgeEls = {};

    function build() {
      const defs = el("defs", null, root);
      ["ar", "ar-leak"].forEach((id) => {
        const mk = el("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
        el("path", { d: "M0,0 L10,5 L0,10 z", style: `fill:var(${id === "ar" ? "--axis" : "--leaky"})` }, mk);
      });
      for (const k in edges) {
        edgeEls[k] = el("path", { d: edges[k], cls: "pe", "marker-end": k === "leak" ? "url(#ar-leak)" : "url(#ar)" }, root);
      }
      el("text", { x: 400, y: 280, cls: "ax-label", text: "apply the selected features" }, root);
      edgeEls.leakLabel = el("text", { x: 548, y: 178, cls: "pe-label", text: "test rows + labels leak in" }, root);
      for (const k in nodes) {
        const n = nodes[k];
        const g = el("g", { cls: "pn", transform: `translate(${n.x},${n.y})` }, root);
        el("rect", { width: W, height: H, rx: 12 }, g);
        el("text", { x: 14, y: 27, cls: "pn-t", text: n.t }, g);
        n.sub = el("text", { x: 14, y: 47, cls: "pn-s", text: n.s }, g);
        nodeEls[k] = g;
      }
      // Train/test cells strip on the dataset node: 2/3 train, 1/3 test
      const cells = el("g", { cls: "cells", transform: "translate(20,205)" }, root);
      for (let i = 0; i < 18; i++) {
        el("rect", { x: i * 8.3, y: 0, width: 6.5, height: 10, rx: 2, style: `fill:var(${i < 12 ? "--safe" : "--muted"})`, opacity: i < 12 ? 0.85 : 0.6 }, cells);
      }
      el("text", { x: 20, y: 232, cls: "ax-label", text: "■ train  ■ test" }, root);
    }

    function set(m) {
      mode = m;
      document.querySelectorAll("#pipe-toggle button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.mode === m)));
      const leaky = m === "leaky";
      edgeEls.leak.setAttribute("class", "pe " + (leaky ? "leak" : "off"));
      edgeEls.leakLabel.style.opacity = leaky ? 1 : 0;
      nodeEls.sel.setAttribute("class", "pn " + (leaky ? "hot" : "safe-hot"));
      nodeEls.test.setAttribute("class", "pn " + (leaky ? "hot" : ""));
      nodes.sel.sub.textContent = leaky ? "fit on ALL 72 rows" : "fit on 48 training rows";
      const cap = $("pipe-caption");
      cap.classList.toggle("leaky", leaky);
      cap.innerHTML = leaky
        ? "<b>Leaky:</b> the selector ranks features on all 72 rows, including the 24 test rows <em>and their labels</em>. Features get picked partly because they separate this particular test fold."
        : "<b>Leakage-safe:</b> the selector ranks features using only the 48 training rows. The test fold is used once, at scoring time, exactly like new patients would be.";
    }

    function pulse(key, cls) {
      return new Promise((resolve) => {
        const path = edgeEls[key];
        const len = path.getTotalLength();
        const dot = el("circle", { r: 6, cls: "pulse " + (cls || "") }, root);
        path.classList.add(cls === "leak" ? "leak" : "flow");
        const start = performance.now();
        const dur = 650;
        const step = (now) => {
          const k = Math.max(0, Math.min(1, (now - start) / dur));
          const pt = path.getPointAtLength(len * k);
          dot.setAttribute("cx", pt.x); dot.setAttribute("cy", pt.y);
          if (k < 1) requestAnimationFrame(step);
          else { dot.remove(); resolve(); }
        };
        requestAnimationFrame(step);
      });
    }

    let playing = false;
    async function play() {
      if (playing) return;
      playing = true;
      const seq = mode === "safe"
        ? [["e1"], ["e3"], ["e4"], ["e2"], ["e6"], ["e5"]]
        : [["e1", "e2"], ["leak"], ["e3"], ["e4"], ["e6"], ["e5"]];
      for (const step of seq) {
        await Promise.all(step.map((k) => pulse(k, k === "leak" ? "leak" : "")));
      }
      for (const k in edgeEls) if (k !== "leak" && k !== "leakLabel") edgeEls[k].setAttribute("class", "pe");
      playing = false;
    }

    function init() {
      build();
      set("safe");
      document.querySelectorAll("#pipe-toggle button").forEach((b) => b.addEventListener("click", () => set(b.dataset.mode)));
      $("pipe-play").addEventListener("click", play);
    }
    return { init };
  })();

  /* ═════════════════════ Core results ═════════════════════ */
  const core = { clf: "k-NN", sel: "MI", step: 0 };
  const contrast = () => S.core.contrasts.find((c) => c.classifier === core.clf && c.selector === core.sel);

  function buildCombos() {
    const wrap = $("combo-row");
    S.core.contrasts.forEach((c) => {
      const b = document.createElement("button");
      b.className = "combo";
      b.setAttribute("role", "tab");
      b.innerHTML = `<div class="c-name">${c.classifier} <span>· ${c.selector}</span></div>` +
        `<div class="c-delta">${fmt.signed(c.mean)}</div>` +
        `<div class="c-sub">leaky − safe macro-F1</div>`;
      b.addEventListener("click", () => {
        core.clf = c.classifier; core.sel = c.selector; core.step = 0;
        updateCore();
      });
      b._c = c;
      wrap.appendChild(b);
    });
  }

  function updateCore() {
    document.querySelectorAll(".combo").forEach((b) => b.setAttribute("aria-selected", String(b._c.classifier === core.clf && b._c.selector === core.sel)));
    rerender($("core-chart"));
    const safe = S.core.folds[`${core.clf}|${core.sel}|safe`];
    const leaky = S.core.folds[`${core.clf}|${core.sel}|leaky`];
    const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
    const c = contrast();
    $("core-tiles").innerHTML = [
      ["Safe mean", fmt.f3(mean(safe)), "t-safe"],
      ["Leaky mean", fmt.f3(mean(leaky)), "t-leaky"],
      ["Mean Δ", fmt.signed(c.mean), ""],
      ["Folds ↑ / = / ↓", `${c.pos} / ${c.zero} / ${c.neg}`, ""],
    ].map(([k, v, cls]) => `<div class="tile"><span>${k}</span><b class="${cls}">${v}</b></div>`).join("");
    $("pj-p0").textContent = "p = " + fmt.p(c.naiveP);
    $("pj-p1").textContent = "p = " + fmt.p(c.correctedP);
    $("pj-p2").textContent = "p = " + fmt.p(c.holmP);
    setPStep(core.step);
  }

  function renderCore() {
    const box = $("core-chart");
    const { root, w, h } = svg(box);
    const m = { l: 44, r: 58, t: 14, b: 34 };
    const safe = S.core.folds[`${core.clf}|${core.sel}|safe`];
    const leaky = S.core.folds[`${core.clf}|${core.sel}|leaky`];
    const base = S.core.folds[`${core.clf}|none|baseline`];
    const bmean = base.reduce((s, v) => s + v, 0) / base.length;
    const lo = Math.floor((Math.min(...safe, ...leaky, bmean) - 0.02) * 20) / 20;
    const x = linear(0.5, 15.5, m.l, w - m.r);
    const y = linear(lo, 1.0, h - m.b, m.t);
    yAxis(root, y, m.l, w - m.r, { count: 5 });
    for (let i = 1; i <= 15; i++) el("text", { x: x(i), y: h - m.b + 18, "text-anchor": "middle", cls: "ax-label", text: i }, root);
    el("text", { x: (m.l + w - m.r) / 2, y: h - 2, "text-anchor": "middle", cls: "ax-title", text: "outer fold (3-fold × 5 repeats)" }, root);

    const bm = base.reduce((s, v) => s + v, 0) / base.length;
    el("line", { x1: m.l, x2: w - m.r, y1: y(bm), y2: y(bm), style: "stroke:var(--base);stroke-width:2;stroke-dasharray:6 5" }, root);
    el("text", { x: w - m.r + 8, y: y(bm) - 3, cls: "dlabel", text: "all 7,128" }, root);
    el("text", { x: w - m.r + 8, y: y(bm) + 12, cls: "ax-label", text: bm.toFixed(3) }, root);

    const off = Math.min(5, (x(2) - x(1)) / 5);
    safe.forEach((s, i) => {
      const l = leaky[i], cx = x(i + 1);
      const g = el("g", { style: `opacity:0;transition:opacity .35s ${i * 0.03}s` }, root);
      const up = l > s + 1e-9, down = l < s - 1e-9;
      el("line", { x1: cx - off, x2: cx + off, y1: y(s), y2: y(l), style: `stroke:${up ? "var(--leaky)" : down ? "var(--safe)" : "var(--axis)"};stroke-width:2;opacity:${up || down ? 0.8 : 0.6}` }, g);
      el("circle", { cx: cx - off, cy: y(s), r: 6, style: "fill:var(--safe);stroke:var(--surface);stroke-width:2" }, g);
      el("circle", { cx: cx + off, cy: y(l), r: 6, style: "fill:var(--leaky);stroke:var(--surface);stroke-width:2" }, g);
      const hit = el("rect", { x: cx - 14, y: m.t, width: 28, height: h - m.t - m.b, style: "fill:transparent" }, g);
      hover(hit, () => `<div class="tt-h">Fold ${i + 1}</div>` +
        row("Safe", fmt.f3(s), "var(--safe)") + row("Leaky", fmt.f3(l), "var(--leaky)") +
        row("No selection", fmt.f3(base[i]), "var(--base)") + row("Leaky − safe", fmt.signed(l - s)));
      requestAnimationFrame(() => requestAnimationFrame(() => { g.style.opacity = 1; }));
    });
  }

  /* p-value journey */
  let pMarker = null, pScale = null;
  function renderPAxis() {
    const box = $("pj-axis");
    const { root, w, h } = svg(box);
    const m = { l: 14, r: 14 };
    const lx = linear(Math.log10(0.001), 0, m.l, w - m.r);
    pScale = (p) => lx(Math.log10(Math.max(0.001, Math.min(1, p))));
    const yb = h - 30;
    el("rect", { x: m.l, y: yb - 6, width: pScale(0.05) - m.l, height: 12, rx: 6, style: "fill:var(--leaky-wash)" }, root);
    el("rect", { x: pScale(0.05), y: yb - 6, width: w - m.r - pScale(0.05), height: 12, rx: 6, style: "fill:var(--safe-wash)" }, root);
    el("line", { x1: m.l, x2: w - m.r, y1: yb, y2: yb, cls: "baseline" }, root);
    [0.001, 0.01, 0.05, 0.1, 1].forEach((p) => {
      el("line", { x1: pScale(p), x2: pScale(p), y1: yb - 4, y2: yb + 4, cls: "baseline" }, root);
      el("text", { x: pScale(p), y: yb + 20, "text-anchor": "middle", cls: "ax-label", text: p === 0.05 ? "α = 0.05" : String(p) }, root);
    });
    el("line", { x1: pScale(0.05), x2: pScale(0.05), y1: 4, y2: yb + 6, style: "stroke:var(--text-2);stroke-width:1.5;stroke-dasharray:3 3" }, root);
    el("text", { x: pScale(0.05) - 6, y: 14, "text-anchor": "end", cls: "ax-label", text: "“significant”" }, root);
    el("text", { x: pScale(0.05) + 6, y: 14, cls: "ax-label", text: "not significant" }, root);
    pMarker = el("g", { style: "transition:transform .9s cubic-bezier(.3,.9,.2,1)" }, root);
    el("circle", { cx: 0, cy: yb, r: 9, style: "fill:var(--text);stroke:var(--surface);stroke-width:3" }, pMarker);
    pMarker._label = el("text", { x: 0, y: yb - 16, "text-anchor": "middle", style: "fill:var(--text);font-size:13px;font-weight:700;font-family:var(--mono)" }, pMarker);
    placeMarker(false);
  }
  function currentP() {
    const c = contrast();
    return [c.naiveP, c.correctedP, c.holmP][core.step];
  }
  function placeMarker(animate) {
    if (!pMarker) return;
    if (!animate) pMarker.style.transition = "none";
    const p = currentP();
    pMarker.style.transform = `translateX(${pScale(p)}px)`;
    pMarker._label.textContent = "p = " + fmt.p(p);
    if (!animate) requestAnimationFrame(() => { pMarker.style.transition = "transform .9s cubic-bezier(.3,.9,.2,1)"; });
  }
  function setPStep(i) {
    core.step = i;
    document.querySelectorAll(".pj-step").forEach((b, j) => {
      b.classList.toggle("current", j === i);
      b.classList.toggle("done", j < i);
    });
    placeMarker(true);
    const p = currentP();
    const v = $("pj-verdict");
    const sig = p < 0.05;
    v.className = "pj-verdict " + (sig ? "sig" : "ns");
    const notes = [
      sig ? "Looks like a real effect, but this test assumes the folds are independent, and they are not." : "Even the naive test doesn't reach 0.05 for this pair.",
      "Repeated-CV folds share most of their training rows. Correcting the variance shrinks the t statistic by about two thirds.",
      "With 4 comparisons in the family, Holm adjustment pushes p all the way to 1.0. There is no detectable effect.",
    ];
    v.innerHTML = `<span class="badge">${sig ? "p < 0.05" : "n.s."}</span><span>${notes[i]}</span>`;
    $("pj-next").textContent = i < 2 ? "Next correction →" : "↺ Start over";
  }
  function nextPStep() { setPStep((core.step + 1) % 3); }

  /* ═════════════════════ Stability ═════════════════════ */
  let stabSel = "ANOVA";
  function renderStabSafe() {
    const box = $("stab-safe");
    const { root, w, h } = svg(box);
    const sets = S.core.selectedSets[stabSel];
    const freq = new Map();
    sets.forEach((s) => s.forEach((f) => freq.set(f, (freq.get(f) || 0) + 1)));
    const feats = [...freq.keys()].sort((a, b) => freq.get(b) - freq.get(a) || a.localeCompare(b));
    const m = { l: 34, r: 0, t: 4, b: 22 };
    const cw = (w - m.l - m.r) / feats.length;
    const ch = (h - m.t - m.b) / sets.length;
    const g = el("g", { cls: "cellgrid" }, root);
    sets.forEach((s, r) => {
      const set = new Set(s);
      el("text", { x: m.l - 6, y: m.t + r * ch + ch / 2 + 4, "text-anchor": "end", cls: "ax-label", style: "font-size:10px", text: r + 1 }, root);
      feats.forEach((f, c) => {
        if (!set.has(f)) return;
        el("rect", { x: m.l + c * cw, y: m.t + r * ch, width: Math.max(1, cw - (cw > 3 ? 1 : 0)), height: ch - 1.5, style: "fill:var(--safe)" }, g);
      });
    });
    const always = feats.filter((f) => freq.get(f) === sets.length).length;
    el("line", { x1: m.l + always * cw, x2: m.l + always * cw, y1: m.t, y2: h - m.b + 4, style: "stroke:var(--text-2);stroke-dasharray:3 3" }, root);
    el("text", { x: m.l + always * cw + 4, y: h - 6, cls: "ax-label", text: `← ${always} picked in every fold · ${feats.length - always} unstable →` }, root);
    feats.forEach((f, c) => {
      const hit = el("rect", { x: m.l + c * cw, y: m.t, width: Math.max(cw, 1), height: h - m.t - m.b, style: "fill:transparent" }, root);
      hover(hit, () => `<div class="tt-h">${f}</div>` + row("Selected in", `${freq.get(f)} / ${sets.length} folds`, "var(--safe)"));
    });
    $("stab-safe-meta").textContent = `${feats.length} distinct features`;
  }
  function renderStabLeaky() {
    const box = $("stab-leaky");
    const { root, w, h } = svg(box);
    const m = { l: 34, r: 0, t: 4, b: 22 };
    const cols = 50, rows = 15;
    const cw = (w - m.l - m.r) / cols;
    const ch = (h - m.t - m.b) / rows;
    const g = el("g", { cls: "cellgrid" }, root);
    for (let r = 0; r < rows; r++) {
      el("text", { x: m.l - 6, y: m.t + r * ch + ch / 2 + 4, "text-anchor": "end", cls: "ax-label", style: "font-size:10px", text: r + 1 }, root);
      for (let c = 0; c < cols; c++) {
        el("rect", { x: m.l + c * cw, y: m.t + r * ch, width: cw - 1, height: ch - 1.5, style: "fill:var(--leaky)" }, g);
      }
    }
    el("text", { x: m.l, y: h - 6, cls: "ax-label", text: "the same 50 features in all 15 folds" }, root);
    const hit = el("rect", { x: m.l, y: m.t, width: w - m.l, height: h - m.t - m.b, style: "fill:transparent" }, root);
    hover(hit, () => `<div class="tt-h">Leaky selection</div>` + row("Jaccard", "1.000", "var(--leaky)") + row("Kuncheva", "1.000", "var(--leaky)"));
  }
  function updateStab() {
    document.querySelectorAll("#stab-sel button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.sel === stabSel)));
    rerender($("stab-safe"));
    const st = S.core.stability.find((s) => s.selector === stabSel);
    $("stab-stats").innerHTML = [
      ["Jaccard similarity", st.jaccard, "mean over 105 fold pairs"],
      ["Kuncheva index", st.kuncheva, "corrected for chance overlap"],
      ["Distinct features ever chosen", st.ever, "vs 50 for leaky"],
      ["Chosen in every fold", st.always, "vs 50 for leaky"],
    ].map(([k, v, s], i) => {
      const val = i < 2
        ? `<span class="t-safe">${v.toFixed(3)}</span> <span class="muted" style="font-size:.6em">vs</span> <span class="t-leaky">1.000</span>`
        : `<span class="t-safe">${v}</span>`;
      return `<div class="sstat"><span>${k}</span><b>${val}</b><small>${s}</small></div>`;
    }).join("");
  }

  /* ═════════════════════ Consensus ═════════════════════ */
  const cons = { clf: "ID3", sel: "ANOVA", metric: "features" };
  const RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"];
  function rampAt(t) {
    const i = Math.max(0, Math.min(RAMP.length - 1, Math.round(t * (RAMP.length - 1))));
    return { fill: RAMP[i], ink: i >= 6 ? "#ffffff" : "#0b0b0b" };
  }
  function renderConsHeat() {
    const box = $("cons-heat");
    const { root, w, h } = svg(box);
    const rows = S.consensus.grid.filter((r) => r.classifier === cons.clf && r.selector === cons.sel);
    const ks = [10, 25, 50, 100], taus = [0.4, 0.6, 0.8, 1.0];
    const metric = cons.metric;
    const vals = S.consensus.grid.filter((r) => r.classifier === cons.clf).map((r) => r[metric]);
    const vmin = Math.min(...vals), vmax = Math.max(...vals);
    const scaleT = metric === "features" ? (v) => Math.log(v / vmin) / Math.log(vmax / vmin) : (v) => (v - vmin) / (vmax - vmin || 1);
    const format = metric === "features" ? (v) => v.toFixed(v < 100 ? 1 : 0) : metric === "f1" ? fmt.f3 : fmt.f2;
    const m = { l: 62, r: 6, t: 34, b: 8 };
    const gap = 14;
    const cw = (w - m.l - m.r - gap) / 5;
    const ch = (h - m.t - m.b) / 4;
    const colX = (c) => m.l + c * cw + (c > 0 ? gap : 0);
    el("text", { x: colX(0) + cw / 2, y: 14, "text-anchor": "middle", cls: "ax-title", text: "plain" }, root);
    el("text", { x: colX(0) + cw / 2, y: 28, "text-anchor": "middle", cls: "ax-label", text: "top-k" }, root);
    el("text", { x: (colX(1) + colX(4) + cw) / 2, y: 14, "text-anchor": "middle", cls: "ax-title", text: "consensus threshold τ" }, root);
    taus.forEach((t, c) => el("text", { x: colX(c + 1) + cw / 2, y: 28, "text-anchor": "middle", cls: "ax-label", text: t.toFixed(1) }, root));
    ks.forEach((k, r) => {
      el("text", { x: m.l - 10, y: m.t + r * ch + ch / 2 + 4, "text-anchor": "end", cls: "ax-label", text: `k = ${k}` }, root);
      const cells = [rows.find((x) => x.method === "standard" && x.k === k), ...taus.map((t) => rows.find((x) => x.method === "consensus" && x.k === k && x.tau === t))];
      cells.forEach((cell, c) => {
        if (!cell) return;
        const v = cell[metric];
        const col = rampAt(scaleT(v));
        const gx = colX(c), gy = m.t + r * ch;
        const g = el("g", null, root);
        el("rect", { x: gx + 1, y: gy + 1, width: cw - 2, height: ch - 2, rx: 6, style: `fill:${col.fill}` }, g);
        if (cell.primary) el("rect", { x: gx + 2.5, y: gy + 2.5, width: cw - 5, height: ch - 5, rx: 5, style: "fill:none;stroke:var(--text);stroke-width:3" }, g);
        el("text", { x: gx + cw / 2, y: gy + ch / 2 + 5, "text-anchor": "middle", cls: "heat-val", style: `fill:${col.ink}`, text: format(v) }, g);
        hover(g, () => `<div class="tt-h">${cell.method === "standard" ? `Top-${k}` : `Consensus k = ${k}, τ = ${cell.tau}`}${cell.primary ? " · primary" : ""}</div>` +
          row("Features kept", cell.features.toFixed(1)) + row("Macro-F1", fmt.f3(cell.f1)) +
          row("Balanced acc.", fmt.f3(cell.bacc)) + row("Stability (Nogueira)", fmt.f3(cell.nogueira)));
      });
    });
  }
  function renderForest() {
    const box = $("cons-forest");
    const { root, w, h } = svg(box);
    const rows = S.consensus.primary;
    const m = { l: 120, r: 16, t: 14, b: 34 };
    const x = linear(-0.12, 0.12, m.l, w - m.r);
    const rh = (h - m.t - m.b) / rows.length;
    el("rect", { x: x(-0.05), y: m.t - 4, width: x(0.05) - x(-0.05), height: h - m.t - m.b + 8, rx: 6, style: "fill:var(--surface-2)" }, root);
    [-0.1, -0.05, 0, 0.05, 0.1].forEach((v) => {
      el("line", { x1: x(v), x2: x(v), y1: m.t - 4, y2: h - m.b + 4, cls: v === 0 ? "baseline" : "gridline" }, root);
      el("text", { x: x(v), y: h - m.b + 20, "text-anchor": "middle", cls: "ax-label", text: v === 0 ? "0" : fmt.signed(v, 2) }, root);
    });
    el("text", { x: x(0), y: h - 2, "text-anchor": "middle", cls: "ax-label", text: "shaded band = ±0.05 practical margin" }, root);
    rows.forEach((r, i) => {
      const cy = m.t + i * rh + rh / 2;
      const red = Math.round((1 - r.features / 50) * 100);
      el("text", { x: 0, y: cy - 2, cls: "dlabel", text: `${r.classifier} · ${r.selector}` }, root);
      el("text", { x: 0, y: cy + 14, cls: "ax-label", text: `${r.features} features (−${red}%)` }, root);
      const g = el("g", null, root);
      el("line", { x1: x(r.lo), x2: x(r.hi), y1: cy, y2: cy, style: "stroke:var(--text-2);stroke-width:2;stroke-linecap:round" }, g);
      [r.lo, r.hi].forEach((v) => el("line", { x1: x(v), x2: x(v), y1: cy - 6, y2: cy + 6, style: "stroke:var(--text-2);stroke-width:2" }, g));
      el("circle", { cx: x(r.mean), cy, r: 7, style: "fill:var(--safe);stroke:var(--surface);stroke-width:2" }, g);
      const hit = el("rect", { x: m.l, y: cy - rh / 2, width: w - m.l - m.r, height: rh, style: "fill:transparent" }, g);
      hover(hit, () => `<div class="tt-h">${r.classifier} · ${r.selector}, consensus vs top-50</div>` +
        row("Mean Δ macro-F1", fmt.signed(r.mean)) + row("Bonferroni 95% CI", `[${fmt.signed(r.lo)}, ${fmt.signed(r.hi)}]`) +
        row("Holm p", r.holmP === null ? "identical predictions" : fmt.p(r.holmP)) + row("Features", `${r.features} vs 50`));
    });
  }

  /* ═════════════════════ Sweeps ═════════════════════ */
  let swDs = "golub";
  const SWEEPS = {
    signal: { exp: "signal", levels: ["real", "flip10", "flip30", "shuffled"], labels: ["real", "10% flip", "30% flip", "shuffled"], title: "label corruption" },
    n: { exp: "sample_size", levels: ["20", "30", "40", "50", "full"], labels: ["20", "30", "40", "50", "full"], title: "samples n" },
    k: { exp: "feature_count", levels: ["10", "25", "50", "100"], labels: ["10", "25", "50", "100"], title: "selected features k" },
  };
  const yMaxSweep = Math.ceil(Math.max(...S.novelty.map((r) => r.hi)) * 20) / 20;

  function renderSweep(key) {
    const conf = SWEEPS[key];
    const box = $("sw-" + key);
    const { root, w, h } = svg(box);
    const m = { l: 44, r: 44, t: 12, b: 40 };
    const x = linear(0, conf.levels.length - 1, m.l + 8, w - m.r);
    const y = linear(0, yMaxSweep, h - m.b, m.t);
    yAxis(root, y, m.l, w - m.r + 30, { count: 4, zero: 0, format: (v) => (v === 0 ? "0" : "+" + v.toFixed(2)) });
    conf.levels.forEach((lv, i) => {
      let label = conf.labels[i];
      if (lv === "full") label = "full (" + (S.novelty.find((r) => r.dataset === swDs && r.level === "full") || {}).n + ")";
      el("text", { x: x(i), y: h - m.b + 18, "text-anchor": "middle", cls: "ax-label", text: label }, root);
    });
    el("text", { x: (m.l + w - m.r) / 2, y: h - 4, "text-anchor": "middle", cls: "ax-title", text: conf.title }, root);

    const series = ["ID3", "k-NN"].map((clf) => ({
      clf,
      color: clf === "ID3" ? "var(--id3)" : "var(--knn)",
      pts: conf.levels.map((lv) => S.novelty.find((r) => r.dataset === swDs && r.classifier === clf && r.experiment === conf.exp && r.level === lv)),
    }));
    series.forEach((s) => {
      const band = s.pts.map((p, i) => `${x(i)},${y(p.hi)}`).concat(s.pts.slice().reverse().map((p, j) => `${x(s.pts.length - 1 - j)},${y(p.lo)}`));
      el("polygon", { points: band.join(" "), style: `fill:${s.color};opacity:.16` }, root);
    });
    series.forEach((s) => {
      const d = s.pts.map((p, i) => `${i ? "L" : "M"}${x(i)},${y(p.inf)}`).join(" ");
      const path = el("path", { d, style: `fill:none;stroke:${s.color};stroke-width:2.5;stroke-linejoin:round;stroke-linecap:round` }, root);
      const len = path.getTotalLength();
      path.style.strokeDasharray = len;
      path.style.strokeDashoffset = len;
      path.getBoundingClientRect();
      path.style.transition = "stroke-dashoffset .9s ease";
      requestAnimationFrame(() => { path.style.strokeDashoffset = 0; });
      s.pts.forEach((p, i) => el("circle", { cx: x(i), cy: y(p.inf), r: 4.5, style: `fill:${s.color};stroke:var(--surface);stroke-width:2` }, root));
    });
    // Direct labels at the right end, nudged apart if they collide
    const ends = series.map((s) => ({ s, y: y(s.pts[s.pts.length - 1].inf) }));
    if (Math.abs(ends[0].y - ends[1].y) < 15) {
      const mid = (ends[0].y + ends[1].y) / 2;
      const up = ends[0].y <= ends[1].y ? 0 : 1;
      ends[up].y = mid - 8; ends[1 - up].y = mid + 8;
    }
    ends.forEach((e) => el("text", { x: x(conf.levels.length - 1) + 9, y: e.y + 4, cls: "dlabel", text: e.s.clf }, root));

    conf.levels.forEach((lv, i) => {
      const colW = (x(1) - x(0));
      const hit = el("rect", { x: x(i) - colW / 2, y: m.t, width: colW, height: h - m.t - m.b, style: "fill:transparent" }, root);
      const guide = el("line", { x1: x(i), x2: x(i), y1: m.t, y2: h - m.b, style: "stroke:var(--text-2);stroke-width:1;opacity:0;pointer-events:none" }, root);
      hit.addEventListener("pointerenter", () => { guide.style.opacity = 0.5; });
      hit.addEventListener("pointerleave", () => { guide.style.opacity = 0; });
      hover(hit, () => {
        let html = `<div class="tt-h">${conf.title}: ${conf.labels[i]}</div>`;
        series.forEach((s) => {
          const p = s.pts[i];
          html += row(`<b style="color:var(--text);font-family:var(--font)">${s.clf}</b> inflation`, fmt.signed(p.inf), s.color);
          html += row("&nbsp;&nbsp;95% CI", `[${fmt.signed(p.lo)}, ${fmt.signed(p.hi)}]`);
          html += row("&nbsp;&nbsp;safe → leaky", `${fmt.f3(p.safe)} → ${fmt.f3(p.leaky)}`);
        });
        return html;
      });
    });
  }

  function updateSweeps() {
    document.querySelectorAll("#sw-ds button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.v === swDs)));
    ["signal", "n", "k"].forEach((k) => rerender($("sw-" + k)));
    const names = { golub: "Golub", colon: "Colon", prostate: "Prostate" };
    const sh = S.novelty.find((r) => r.dataset === swDs && r.classifier === "k-NN" && r.experiment === "signal" && r.level === "shuffled");
    const n20 = S.novelty.filter((r) => r.dataset === swDs && r.experiment === "sample_size" && r.level === "20").sort((a, b) => b.inf - a.inf)[0];
    $("sw-callout").innerHTML =
      `<div class="co-big"><span class="t-safe">${sh.safe.toFixed(3)}</span><span class="arrow">→</span><span class="t-leaky">${sh.leaky.toFixed(3)}</span></div>` +
      `<p><b>${names[swDs]} k-NN with shuffled labels.</b> The safe pipeline is at chance, but the leaky one reports a classifier that looks useful (+${sh.inf.toFixed(3)}). ` +
      `At n = 20, ${n20.classifier} inflation reaches <b>+${n20.inf.toFixed(3)}</b>. With real labels and full n, it is only +0.01 to +0.04.</p>`;
  }

  /* ═════════════════════ Wire-up ═════════════════════ */
  function segBind(id, attr, fn) {
    document.querySelectorAll(`#${id} button`).forEach((b) => b.addEventListener("click", () => {
      document.querySelectorAll(`#${id} button`).forEach((x) => x.setAttribute("aria-selected", String(x === b)));
      fn(b.dataset[attr]);
    }));
  }

  function init() {
    buildDots();
    watchSlides();
    keys();
    Matrix.init();
    Pipe.init();
    window.Lab.init();

    document.querySelectorAll("[data-goto]").forEach((b) => b.addEventListener("click", () => go(slides.findIndex((s) => s.id === b.dataset.goto))));
    $("btn-theme").addEventListener("click", toggleTheme);
    $("btn-full").addEventListener("click", toggleFull);
    $("btn-help").addEventListener("click", () => { $("help").hidden = false; });
    $("help-close").addEventListener("click", () => { $("help").hidden = true; });
    $("help").addEventListener("click", (e) => { if (e.target.id === "help") $("help").hidden = true; });

    buildCombos();
    mount($("core-chart"), renderCore);
    mount($("pj-axis"), renderPAxis);
    document.querySelectorAll(".pj-step").forEach((b) => b.addEventListener("click", () => setPStep(+b.dataset.step)));
    $("pj-next").addEventListener("click", nextPStep);
    updateCore();

    mount($("stab-safe"), renderStabSafe);
    mount($("stab-leaky"), renderStabLeaky);
    segBind("stab-sel", "sel", (v) => { stabSel = v; updateStab(); });
    updateStab();

    mount($("cons-heat"), renderConsHeat);
    mount($("cons-forest"), renderForest);
    segBind("cons-clf", "v", (v) => { cons.clf = v; rerender($("cons-heat")); });
    segBind("cons-sel", "v", (v) => { cons.sel = v; rerender($("cons-heat")); });
    segBind("cons-metric", "v", (v) => { cons.metric = v; rerender($("cons-heat")); });

    ["signal", "n", "k"].forEach((k) => mount($("sw-" + k), () => renderSweep(k)));
    segBind("sw-ds", "v", (v) => { swDs = v; updateSweeps(); });
    updateSweeps();

    window.addEventListener("scroll", window.Viz.untip, { passive: true });
  }

  if (!S) {
    document.body.insertAdjacentHTML("afterbegin", '<p style="padding:80px 20px;text-align:center">data.js is missing. Run <code>python demo/build_data.py</code>.</p>');
  } else {
    init();
  }
})();
