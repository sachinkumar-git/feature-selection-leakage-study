/* Tiny dependency-free SVG chart toolkit used by every slide.
   Colors are CSS custom properties applied through inline style, so a
   theme switch recolors every chart without re-rendering. */
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    if (attrs) {
      for (const key in attrs) {
        const v = attrs[key];
        if (v === undefined || v === null) continue;
        if (key === "text") node.textContent = v;
        else if (key === "style") node.setAttribute("style", v);
        else if (key === "cls") node.setAttribute("class", v);
        else node.setAttribute(key, v);
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  /** Clear a container and give back a sized <svg> plus its dimensions. */
  function svg(container) {
    container.innerHTML = "";
    const w = Math.max(240, container.clientWidth);
    const h = Math.max(80, container.clientHeight);
    const root = el("svg", { width: w, height: h, viewBox: `0 0 ${w} ${h}` }, container);
    return { root, w, h };
  }

  function linear(d0, d1, r0, r1) {
    const f = (x) => r0 + ((x - d0) / (d1 - d0 || 1)) * (r1 - r0);
    f.domain = [d0, d1];
    f.range = [r0, r1];
    return f;
  }

  /** "Nice" tick values for a numeric range. */
  function ticks(lo, hi, count) {
    const span = hi - lo;
    const raw = span / Math.max(1, count);
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / mag;
    const step = (norm >= 5 ? 10 : norm >= 2 ? 5 : norm >= 1 ? 2 : 1) * mag;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(+v.toFixed(10));
    return out;
  }

  const fmt = {
    f3: (v) => (v === null || v === undefined || isNaN(v) ? "–" : v.toFixed(3)),
    f2: (v) => v.toFixed(2),
    signed: (v, d = 3) => (v > 0 ? "+" : v < 0 ? "−" : "±") + Math.abs(v).toFixed(d),
    int: (v) => Math.round(v).toLocaleString("en-US"),
    p: (v) => (v >= 0.995 ? "1.00" : v < 0.001 ? "<0.001" : v < 0.01 ? v.toFixed(4) : v.toFixed(3)),
  };

  /* ── Tooltip ── */
  const tipEl = () => document.getElementById("tooltip");
  function tip(evt, html) {
    const t = tipEl();
    t.innerHTML = html;
    t.hidden = false;
    const pad = 14;
    const r = t.getBoundingClientRect();
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    if (x + r.width > window.innerWidth - 8) x = evt.clientX - r.width - pad;
    if (y + r.height > window.innerHeight - 8) y = evt.clientY - r.height - pad;
    t.style.left = Math.max(8, x) + "px";
    t.style.top = Math.max(8, y) + "px";
  }
  function untip() { tipEl().hidden = true; }
  function row(label, value, color) {
    const sw = color ? `<i style="background:${color}"></i>` : "";
    return `<div class="tt-r"><span>${sw}${label}</span><b>${value}</b></div>`;
  }
  /** Attach hover + touch handlers that show html(evt) in the tooltip. */
  function hover(node, html) {
    node.style.cursor = "default";
    node.addEventListener("pointermove", (e) => tip(e, html(e)));
    node.addEventListener("pointerenter", (e) => tip(e, html(e)));
    node.addEventListener("pointerleave", untip);
  }

  /** Horizontal gridlines + y labels. Returns the y ticks used. */
  function yAxis(g, y, x0, x1, opts = {}) {
    const ts = opts.ticks || ticks(y.domain[0], y.domain[1], opts.count || 4);
    ts.forEach((v) => {
      const yy = y(v);
      el("line", { x1: x0, x2: x1, y1: yy, y2: yy, cls: v === (opts.zero ?? null) ? "baseline" : "gridline" }, g);
      el("text", { x: x0 - 8, y: yy + 4, "text-anchor": "end", cls: "ax-label", text: (opts.format || fmt.f2)(v) }, g);
    });
    return ts;
  }

  /* Re-render on container resize (debounced to one frame). */
  const renders = new Map();
  const ro = new ResizeObserver((entries) => {
    entries.forEach((entry) => {
      const fn = renders.get(entry.target);
      if (!fn) return;
      cancelAnimationFrame(fn._raf);
      fn._raf = requestAnimationFrame(fn);
    });
  });
  function mount(container, render) {
    renders.set(container, render);
    ro.observe(container);
    render();
  }
  function rerender(container) {
    const fn = renders.get(container);
    if (fn) fn();
  }

  /** Animate a number inside an element. */
  function tween(node, to, opts = {}) {
    const from = parseFloat(node.dataset.v || "0") || 0;
    const dur = opts.duration ?? 600;
    const format = opts.format || fmt.f3;
    const start = performance.now();
    node.dataset.v = to;
    cancelAnimationFrame(node._raf);
    const step = (now) => {
      // rAF timestamps can precede `start` (frame start time), so clamp at 0.
      const k = Math.max(0, Math.min(1, (now - start) / dur));
      const e = 1 - Math.pow(1 - k, 3);
      node.textContent = format(from + (to - from) * e);
      if (k < 1) node._raf = requestAnimationFrame(step);
    };
    node._raf = requestAnimationFrame(step);
  }

  window.Viz = { el, svg, linear, ticks, fmt, tip, untip, row, hover, yAxis, mount, rerender, tween };
})();
