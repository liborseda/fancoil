// fancoil web simulator: drives the Python engine (Pyodide) and draws the coil and charts.

const PYODIDE_VERSION = "314.0.8";
const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

const HEAD = 11; // [time, Q, T_wo, T_ao, phase, Q_ss, T_wo_ss, T_ao_ss, UA_wb, UA_ba, T_outlet]
const MAX_HISTORY_S = 1300;
const SPEEDS = [1, 2, 5, 20, 60];
const WINDOW_FOR_SPEED = { 1: 120, 2: 180, 5: 300, 20: 600, 60: 1200 };
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const $ = (id) => document.getElementById(id);
const fmt = {
  W: (q) => (Number.isFinite(q) ? `${Math.round(q).toLocaleString("en-US")} W` : "–"),
  C: (t) => (Number.isFinite(t) ? `${t.toFixed(1)} °C` : "–"),
  K: (t) => (Number.isFinite(t) ? `${t.toFixed(1)} K` : "–"),
  s: (t) => (Number.isFinite(t) ? (t >= 100 ? `${Math.round(t)} s` : `${t.toFixed(1)} s`) : "–"),
};

// ------------------------------------------------------------------ state
const state = {
  m: 100, V: 450, Twi: 60, Tai: 22,
  speed: 2, N: 20, ss: true, running: true,
  preset: null, // {def, t0, base}
};
let sim = null; // Python Sim proxy
let params = null; // {m_water, C_body, cp, cv, N, M}
let latest = null; // last unpacked step
const history = []; // {t, Q, Two, Tao, Twi, Tai, m, V, Qss}

// ------------------------------------------------------------------ colour
function cssVar(name) {
  return getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(name).trim();
}
function hexToRgb(h) {
  const v = parseInt(h.replace("#", ""), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}
const toLin = (c) => { c /= 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
const fromLin = (c) => { c = Math.min(1, Math.max(0, c)); return Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055)); };
function rgbToOklab([r, g, b]) {
  const R = toLin(r), G = toLin(g), B = toLin(b);
  const l = Math.cbrt(0.4122214708 * R + 0.5363325363 * G + 0.0514459929 * B);
  const m = Math.cbrt(0.2119034982 * R + 0.6806995451 * G + 0.1073969566 * B);
  const s = Math.cbrt(0.0883024619 * R + 0.2817188376 * G + 0.6299787005 * B);
  return [
    0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
  ];
}
function oklabToCss([L, a, b]) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3;
  const r = fromLin(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s);
  const g = fromLin(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s);
  const bb = fromLin(-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s);
  return `rgb(${r},${g},${bb})`;
}

let theme = null;
function readTheme() {
  const stops = cssVar("--temp-scale").split(",").map((s) => rgbToOklab(hexToRgb(s.trim())));
  theme = {
    stops,
    surface: cssVar("--surface-1"),
    text: cssVar("--text-primary"),
    text2: cssVar("--text-secondary"),
    grid: cssVar("--grid"),
    axis: cssVar("--axis"),
    s1: cssVar("--series-1"),
    s2: cssVar("--series-2"),
    context: cssVar("--context"),
    wall: cssVar("--tube-wall"),
  };
}

// temperature scale: diverging around the air inlet temperature
const scale = { R: 40 };
function niceRange(dev) {
  const steps = [5, 10, 15, 20, 30, 40, 50, 60, 80];
  return steps.find((s) => s >= dev) ?? Math.ceil(dev / 20) * 20;
}
function updateScale(maxDev) {
  const need = Math.max(5, maxDev);
  if (need > scale.R || need < 0.45 * scale.R) scale.R = niceRange(need);
}
function tempColor(T) {
  if (!Number.isFinite(T)) return theme.grid;
  const u = Math.max(-1, Math.min(1, (T - state.Tai) / scale.R));
  const x = ((u + 1) / 2) * (theme.stops.length - 1);
  const i = Math.min(theme.stops.length - 2, Math.floor(x));
  const f = x - i;
  const a = theme.stops[i], b = theme.stops[i + 1];
  return oklabToCss([a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])]);
}

// ------------------------------------------------------------------ canvas helpers
function fitCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

// ------------------------------------------------------------------ coil geometry
const PASSES = 6;
let geo = null;
function buildGeometry(w, h) {
  const left = Math.min(150, Math.max(96, w * 0.14));
  const right = 34;
  const top = 96, bottom = h - 86;
  const rowGap = (bottom - top) / (PASSES - 1);
  const r = rowGap / 2;
  const x0 = left, x1 = w - right - r;
  const pts = [];
  const push = (x, y) => pts.push([x, y]);
  for (let i = 0; i < PASSES; i++) {
    const y = top + i * rowGap;
    const [xa, xb] = i % 2 === 0 ? [x0, x1] : [x1, x0];
    const n = Math.max(2, Math.ceil(Math.abs(xb - xa) / 4));
    for (let k = 0; k < n; k++) push(xa + ((xb - xa) * k) / n, y);
    if (i < PASSES - 1) {
      const cx = xb, cy = y + r;
      const side = i % 2 === 0 ? 1 : -1;
      const nb = 24;
      for (let k = 0; k < nb; k++) {
        const ang = -Math.PI / 2 + (Math.PI * k) / nb;
        push(cx + side * r * Math.cos(ang), cy + r * Math.sin(ang));
      }
    } else push(xb, y);
  }
  const cum = [0];
  for (let k = 1; k < pts.length; k++) cum.push(cum[k - 1] + Math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]));
  const total = cum[cum.length - 1];
  geo = { w, h, pts, cum, total, x0, x1, top, bottom, rowGap, r, inY: top, outY: top + (PASSES - 1) * rowGap };
}
function pointAt(s) {
  const { pts, cum } = geo;
  let lo = 0, hi = cum.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (cum[mid] <= s) lo = mid; else hi = mid; }
  const f = (s - cum[lo]) / Math.max(1e-9, cum[hi] - cum[lo]);
  return [pts[lo][0] + f * (pts[hi][0] - pts[lo][0]), pts[lo][1] + f * (pts[hi][1] - pts[lo][1])];
}
// stroke the tube between normalised positions u0 < u1, shortened by gap/2 at each end
function strokeSpan(ctx, u0, u1, gap) {
  const s0 = u0 * geo.total + gap / 2, s1 = u1 * geo.total - gap / 2;
  if (s1 <= s0) return;
  const { pts, cum } = geo;
  ctx.beginPath();
  const p0 = pointAt(s0);
  ctx.moveTo(p0[0], p0[1]);
  for (let k = 0; k < pts.length; k++) if (cum[k] > s0 && cum[k] < s1) ctx.lineTo(pts[k][0], pts[k][1]);
  const p1 = pointAt(s1);
  ctx.lineTo(p1[0], p1[1]);
  ctx.stroke();
}

// ------------------------------------------------------------------ coil drawing
const coilCanvas = $("coil");
const streaks = Array.from({ length: 64 }, (_, i) => ({ fx: (i + 0.5) / 64, ph: Math.random() }));
let airPhase = 0;

function drawArrow(ctx, x, y, dir, size, color) {
  ctx.fillStyle = color;
  ctx.beginPath();
  if (dir === "up") { ctx.moveTo(x, y - size); ctx.lineTo(x - size * 0.8, y + size * 0.4); ctx.lineTo(x + size * 0.8, y + size * 0.4); }
  else if (dir === "left") { ctx.moveTo(x - size, y); ctx.lineTo(x + size * 0.4, y - size * 0.8); ctx.lineTo(x + size * 0.4, y + size * 0.8); }
  else { ctx.moveTo(x + size, y); ctx.lineTo(x - size * 0.4, y - size * 0.8); ctx.lineTo(x - size * 0.4, y + size * 0.8); }
  ctx.closePath();
  ctx.fill();
}

function drawCoil(realDt) {
  const { ctx, w, h } = fitCanvas(coilCanvas);
  if (!geo || geo.w !== w || geo.h !== h) buildGeometry(w, h);
  ctx.clearRect(0, 0, w, h);
  ctx.lineCap = "butt";
  ctx.lineJoin = "round";
  const blockTop = geo.top - geo.rowGap * 0.6, blockBottom = geo.bottom + geo.rowGap * 0.6;
  const bx0 = geo.x0 - geo.r - 6, bx1 = geo.x1 + geo.r + 6;

  // air streaks below (inlet) and above (outlet) the coil
  const fanOn = state.V > 0;
  const tAo = latest ? latest.Tao : NaN;
  if (fanOn) {
    if (!reducedMotion && state.running) airPhase += realDt * (0.25 + (state.V / 600) * 1.1);
    const colIn = tempColor(state.Tai), colOut = Number.isFinite(tAo) ? tempColor(tAo) : colIn;
    ctx.lineWidth = 2;
    ctx.lineCap = "round";
    for (const st of streaks) {
      const x = bx0 + 10 + st.fx * (bx1 - bx0 - 20);
      for (const [y0, y1, col] of [[blockBottom + 4, h - 26, colIn], [34, blockTop - 4, colOut]]) {
        const span = y1 - y0;
        if (span < 20) continue;
        const y = y1 - ((((st.ph + airPhase) % 1) + 1) % 1) * span;
        ctx.strokeStyle = col;
        ctx.globalAlpha = 0.9;
        ctx.beginPath();
        ctx.moveTo(x, Math.min(y1, y + 7));
        ctx.lineTo(x, Math.max(y0, y - 7));
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
    ctx.lineCap = "butt";
  }

  // fin pack
  ctx.fillStyle = theme.surface;
  ctx.fillRect(bx0, blockTop, bx1 - bx0, blockBottom - blockTop);
  ctx.strokeStyle = theme.grid;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = geo.x0 + 3; x < geo.x1; x += 7) { ctx.moveTo(Math.round(x) + 0.5, blockTop); ctx.lineTo(Math.round(x) + 0.5, blockBottom); }
  ctx.stroke();
  ctx.strokeStyle = theme.axis;
  ctx.strokeRect(geo.x0 + 0.5, blockTop + 0.5, geo.x1 - geo.x0, blockBottom - blockTop - 1);

  if (!latest) return;
  const N = latest.N, M = latest.M, p = latest.phase;

  // body cells (outer band)
  const bandW = Math.min(30, geo.rowGap * 0.62);
  ctx.lineWidth = bandW;
  for (let j = 0; j < M; j++) {
    ctx.strokeStyle = tempColor(latest.Tb[j]);
    strokeSpan(ctx, j / M, (j + 1) / M, 2);
  }
  // tube wall + water parcels (inner stripe)
  const tubeW = Math.max(8, Math.min(14, bandW * 0.45));
  ctx.lineWidth = tubeW + 4;
  ctx.strokeStyle = theme.surface;
  strokeSpan(ctx, 0, 1, 0);
  ctx.lineWidth = tubeW;
  for (let i = 0; i <= N; i++) {
    const u0 = Math.max(0, (i - 1 + p) / N), u1 = Math.min(1, (i + p) / N);
    if (u1 - u0 < 1e-4) continue;
    ctx.strokeStyle = tempColor(latest.Tw[i]);
    strokeSpan(ctx, u0, u1, u1 - u0 > 0.004 ? 2 : 0);
  }

  // inlet and outlet stubs
  const stubX = 22;
  ctx.lineWidth = tubeW;
  ctx.strokeStyle = tempColor(state.Twi);
  ctx.beginPath(); ctx.moveTo(stubX, geo.inY); ctx.lineTo(geo.x0 - 2, geo.inY); ctx.stroke();
  ctx.strokeStyle = tempColor(latest.Tout);
  ctx.beginPath(); ctx.moveTo(geo.x0 - 2, geo.outY); ctx.lineTo(stubX + 6, geo.outY); ctx.stroke();
  const flowing = state.m > 0;
  drawArrow(ctx, stubX + 24, geo.inY, "right", 5, flowing ? theme.surface : "transparent");
  if (flowing) drawArrow(ctx, stubX + 4, geo.outY, "left", 8, theme.text2);

  // labels
  ctx.fillStyle = theme.text;
  ctx.font = "600 13px system-ui, -apple-system, 'Segoe UI', sans-serif";
  ctx.textBaseline = "alphabetic";
  ctx.textAlign = "left";
  ctx.fillText("Water in", stubX, geo.inY - 30);
  ctx.fillText("Water out", stubX, geo.outY + 34);
  ctx.font = "13px system-ui, -apple-system, 'Segoe UI', sans-serif";
  ctx.fillStyle = theme.text2;
  ctx.fillText(`${state.Twi.toFixed(1)} °C`, stubX, geo.inY - 14);
  ctx.fillText(`${latest.Two.toFixed(1)} °C`, stubX, geo.outY + 50);

  ctx.textAlign = "center";
  const cx = (bx0 + bx1) / 2;
  ctx.fillStyle = theme.text;
  ctx.font = "600 13px system-ui, -apple-system, 'Segoe UI', sans-serif";
  const outLabel = fanOn ? `Air out ${Number.isFinite(tAo) ? tAo.toFixed(1) + " °C" : "–"}` : "Fan off: free convection only";
  const inLabel = fanOn ? `Air in ${state.Tai.toFixed(1)} °C · ${Math.round(state.V)} m³/h` : `Air ${state.Tai.toFixed(1)} °C`;
  for (const [txt, y] of [[outLabel, 20], [inLabel, h - 8]]) {
    const tw = ctx.measureText(txt).width;
    ctx.fillStyle = theme.surface;
    ctx.globalAlpha = 0.85;
    ctx.fillRect(cx - tw / 2 - 8, y - 14, tw + 16, 19);
    ctx.globalAlpha = 1;
    ctx.fillStyle = theme.text;
    ctx.fillText(txt, cx, y);
  }
  if (!flowing) {
    ctx.textAlign = "left";
    ctx.font = "13px system-ui, -apple-system, 'Segoe UI', sans-serif";
    ctx.fillStyle = theme.text2;
    ctx.fillText("· valve closed", stubX + ctx.measureText(`${state.Twi.toFixed(1)} °C`).width + 6, geo.inY - 14);
  }
}

function drawScale() {
  const canvas = $("scale");
  const { ctx, w, h } = fitCanvas(canvas);
  for (let x = 0; x < w; x++) {
    ctx.fillStyle = tempColor(state.Tai - scale.R + (2 * scale.R * (x + 0.5)) / w);
    ctx.fillRect(x, 0, 1, h);
  }
  const ticks = $("scaleTicks");
  const key = `${scale.R}|${state.Tai}`;
  if (ticks.dataset.key === key) return;
  ticks.dataset.key = key;
  ticks.replaceChildren();
  for (const f of [0, 0.25, 0.5, 0.75, 1]) {
    const T = state.Tai - scale.R + 2 * scale.R * f;
    const span = document.createElement("span");
    span.style.left = `${f * 100}%`;
    if (f === 0) span.style.transform = "none";
    if (f === 1) span.style.transform = "translateX(-100%)";
    span.textContent = f === 0.5 ? `${T.toFixed(0)} °C air in` : `${T.toFixed(0)}`;
    ticks.appendChild(span);
  }
}

// ------------------------------------------------------------------ charts
function niceStep(range, target) {
  const raw = range / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const n = raw / mag;
  return (n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10) * mag;
}

class LineChart {
  constructor(canvas, tip, legend, opts) {
    this.canvas = canvas;
    this.tip = tip;
    this.opts = opts;
    this.hoverX = null;
    canvas.tabIndex = 0;
    canvas.addEventListener("pointermove", (e) => { this.hoverX = e.offsetX; });
    canvas.addEventListener("pointerleave", () => { this.hoverX = null; this.tip.hidden = true; });
    canvas.addEventListener("focus", () => { if (this.hoverX === null && this.plot) this.hoverX = this.plot.x1; });
    canvas.addEventListener("blur", () => { this.hoverX = null; this.tip.hidden = true; });
    canvas.addEventListener("keydown", (e) => {
      if (!this.plot || this.hoverX === null) return;
      if (e.key === "ArrowLeft") this.hoverX = Math.max(this.plot.x0, this.hoverX - 8);
      else if (e.key === "ArrowRight") this.hoverX = Math.min(this.plot.x1, this.hoverX + 8);
      else return;
      e.preventDefault();
    });
    legend.replaceChildren();
    for (const s of opts.series.concat(opts.ref ? [opts.ref] : [])) {
      const span = document.createElement("span");
      const key = document.createElement("i");
      if (s.thin) key.className = "thin";
      if (s.dash) key.className = "dash";
      key.dataset.color = s.color;
      span.append(key, document.createTextNode(s.label));
      legend.appendChild(span);
    }
    this.legend = legend;
  }

  colorOf(s) { return s.color === "ref" ? theme.text2 : theme[s.color]; }

  draw(hist, tEnd, windowS) {
    const { ctx, w, h } = fitCanvas(this.canvas);
    ctx.clearRect(0, 0, w, h);
    for (const key of this.legend.querySelectorAll("i")) key.style.borderTopColor = this.colorOf({ color: key.dataset.color });
    const o = this.opts;
    const x0 = 54, x1 = w - 122, y0 = 10, y1 = h - 26;
    this.plot = { x0, x1, y0, y1 };
    const tStart = Math.max(0, tEnd - windowS);
    const tSpan = Math.max(1e-6, tEnd - tStart) > 1 ? tEnd - tStart : windowS;
    // visible samples, decimated to about two per pixel
    let first = hist.findIndex((d) => d.t >= tStart);
    if (first < 0) first = hist.length;
    const vis = hist.slice(Math.max(0, first - 1));
    const stride = Math.max(1, Math.floor(vis.length / ((x1 - x0) * 2)));
    const pts = [];
    for (let k = 0; k < vis.length; k += stride) pts.push(vis[k]);
    if (vis.length && pts[pts.length - 1] !== vis[vis.length - 1]) pts.push(vis[vis.length - 1]);

    let lo = Infinity, hi = -Infinity;
    for (const d of pts) for (const s of o.series) { const v = d[s.key]; if (Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }
    const refVal = o.ref && hist.length ? hist[hist.length - 1][o.ref.key] : NaN;
    if (Number.isFinite(refVal)) { lo = Math.min(lo, refVal); hi = Math.max(hi, refVal); }
    if (o.zero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    if (!Number.isFinite(lo)) { lo = 0; hi = 1; }
    if (hi - lo < o.minSpan) { const c = (hi + lo) / 2; lo = c - o.minSpan / 2; hi = c + o.minSpan / 2; if (o.zero && lo > 0) { hi -= lo; lo = 0; } }
    const step = niceStep(hi - lo, 4);
    lo = Math.floor(lo / step) * step;
    hi = Math.ceil(hi / step) * step;
    const X = (t) => x0 + ((t - tStart) / tSpan) * (x1 - x0);
    const Y = (v) => y1 - ((v - lo) / (hi - lo)) * (y1 - y0);

    // grid + ticks
    ctx.font = "12px system-ui, -apple-system, 'Segoe UI', sans-serif";
    ctx.fillStyle = theme.text2;
    ctx.strokeStyle = theme.grid;
    ctx.lineWidth = 1;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let v = lo; v <= hi + step * 1e-6; v += step) {
      const y = Math.round(Y(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
      ctx.fillText(o.tick(v), x0 - 8, y);
    }
    if (o.zero && lo < 0 && hi > 0) {
      ctx.strokeStyle = theme.axis;
      const y = Math.round(Y(0)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
    }
    const tStep = niceStep(tSpan, Math.max(2, Math.floor((x1 - x0) / 70)));
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let t = Math.ceil(tStart / tStep) * tStep; t <= tStart + tSpan + 1e-6; t += tStep) {
      const x = X(t);
      ctx.fillText(`${Math.round(t)} s`, x, y1 + 8);
    }
    ctx.strokeStyle = theme.axis;
    ctx.beginPath(); ctx.moveTo(x0, Math.round(y1) + 0.5); ctx.lineTo(x1, Math.round(y1) + 0.5); ctx.stroke();

    ctx.save();
    ctx.beginPath(); ctx.rect(x0, y0 - 4, x1 - x0 + 2, y1 - y0 + 8); ctx.clip();
    // reference line (steady state), over the grid, under the data
    if (Number.isFinite(refVal)) {
      ctx.strokeStyle = theme.text2;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 4]);
      ctx.beginPath(); ctx.moveTo(x0, Y(refVal)); ctx.lineTo(x1, Y(refVal)); ctx.stroke();
      ctx.setLineDash([]);
    }
    // series, context lines first
    const order = [...o.series].sort((a, b) => (b.thin ? 1 : 0) - (a.thin ? 1 : 0));
    for (const s of order) {
      ctx.strokeStyle = this.colorOf(s);
      ctx.lineWidth = s.thin ? 1 : 2;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.beginPath();
      let pen = false;
      for (const d of pts) {
        const v = d[s.key];
        if (!Number.isFinite(v)) { pen = false; continue; }
        const x = X(d.t), y = Y(v);
        if (pen) ctx.lineTo(x, y); else { ctx.moveTo(x, y); pen = true; }
      }
      ctx.stroke();
    }
    ctx.restore();

    // end labels (value + name), skipped when they would collide
    const last = hist[hist.length - 1];
    if (last) {
      const labels = [];
      for (const s of o.series) if (Number.isFinite(last[s.key])) labels.push({ y: Y(last[s.key]), text: `${o.value(last[s.key])} ${s.short}`, strong: !s.thin });
      if (Number.isFinite(refVal)) labels.push({ y: Y(refVal), text: `${o.value(refVal)} ${o.ref.short}`, strong: false });
      const placed = [];
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      for (const l of labels) {
        if (placed.some((p) => Math.abs(p - l.y) < 14)) continue;
        placed.push(l.y);
        ctx.font = `${l.strong ? "600 " : ""}12px system-ui, -apple-system, 'Segoe UI', sans-serif`;
        ctx.fillStyle = l.strong ? theme.text : theme.text2;
        ctx.fillText(l.text, x1 + 10, Math.max(y0 + 4, Math.min(y1 - 4, l.y)));
      }
    }

    // hover crosshair + tooltip
    if (this.hoverX !== null && this.hoverX >= x0 && this.hoverX <= x1 && vis.length) {
      const t = tStart + ((this.hoverX - x0) / (x1 - x0)) * tSpan;
      let best = vis[0];
      for (const d of vis) if (Math.abs(d.t - t) < Math.abs(best.t - t)) best = d;
      const x = Math.round(X(best.t)) + 0.5;
      ctx.strokeStyle = theme.axis;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y1); ctx.stroke();
      for (const s of o.series) {
        const v = best[s.key];
        if (!Number.isFinite(v)) continue;
        ctx.beginPath(); ctx.arc(x, Y(v), 4, 0, 2 * Math.PI);
        ctx.fillStyle = this.colorOf(s); ctx.fill();
        ctx.lineWidth = 2; ctx.strokeStyle = theme.surface; ctx.stroke();
      }
      this.showTip(best, x, w);
    } else this.tip.hidden = true;
  }

  showTip(d, x, w) {
    const o = this.opts;
    const tip = this.tip;
    tip.replaceChildren();
    const head = document.createElement("div");
    head.className = "tt-time";
    head.textContent = `t = ${d.t.toFixed(1)} s`;
    tip.appendChild(head);
    const rows = o.series.map((s) => [s, d[s.key]]);
    if (o.ref) rows.push([o.ref, d[o.ref.key]]);
    for (const [s, v] of rows) {
      const row = document.createElement("div");
      row.className = "tt-row";
      const key = document.createElement("i");
      if (s.thin) key.className = "thin";
      if (s.dash) key.className = "dash";
      key.style.borderTopColor = this.colorOf(s);
      const b = document.createElement("b");
      b.textContent = o.value(v);
      const name = document.createElement("span");
      name.textContent = s.label;
      row.append(key, b, name);
      tip.appendChild(row);
    }
    tip.hidden = false;
    const tw = tip.offsetWidth;
    tip.style.left = `${x + 14 + tw > w ? x - 14 - tw : x + 14}px`;
  }
}

let chartQ, chartT;
function makeCharts() {
  chartQ = new LineChart($("chartQ"), $("tipQ"), $("legendQ"), {
    series: [{ key: "Q", label: "heat output", short: "", color: "s1" }],
    ref: { key: "Qss", label: "steady state for current inputs", short: "steady", color: "ref", dash: true },
    zero: true, minSpan: 200,
    tick: (v) => (Math.abs(v) >= 10000 ? `${(v / 1000).toFixed(0)}K` : v.toLocaleString("en-US")),
    value: (v) => fmt.W(v),
  });
  chartT = new LineChart($("chartT"), $("tipT"), $("legendT"), {
    series: [
      { key: "Two", label: "water out", short: "water out", color: "s1" },
      { key: "Tao", label: "air out", short: "air out", color: "s2" },
      { key: "Twi", label: "water in", short: "water in", color: "context", thin: true },
      { key: "Tai", label: "air in", short: "air in", color: "context", thin: true },
    ],
    zero: false, minSpan: 4,
    tick: (v) => `${v.toFixed(0)}`,
    value: (v) => fmt.C(v),
  });
}

// ------------------------------------------------------------------ simulation bridge
function unpack(arr) {
  const N = params.N, M = params.M;
  return {
    t: arr[0], Q: arr[1], Two: arr[2], Tao: arr[3], phase: arr[4], Qss: arr[5], Two_ss: arr[6], Tao_ss: arr[7],
    UAwb: arr[8], UAba: arr[9], Tout: arr[10],
    Tw: arr.slice(HEAD, HEAD + N + 1), Tb: arr.slice(HEAD + N + 1, HEAD + N + 1 + M), N, M,
  };
}
function callSim(method, ...args) {
  const res = sim[method](...args);
  const arr = res.toJs();
  res.destroy();
  return arr;
}
function refreshInfo() {
  const info = sim.info().toJs();
  params = { m_water: info[0], C_body: info[1], cp: info[2], cv: info[3], N: info[4], M: info[5] };
}
function stepSim(dt) {
  latest = unpack(callSim("step", dt, state.m, state.V, state.Twi, state.Tai));
  record(latest);
}
function snapshot() {
  latest = unpack(callSim("snapshot", state.m, state.V, state.Twi, state.Tai));
}
function record(d) {
  // keep rows about 0.1 s apart; the newest row is live and replaced until the gap is reached
  const row = { t: d.t, Q: d.Q, Two: d.Two, Tao: d.Tao, Twi: state.Twi, Tai: state.Tai, m: state.m, V: state.V, Qss: d.Qss };
  const n = history.length;
  if (n >= 2 && d.t - history[n - 2].t < 0.1) history[n - 1] = row;
  else history.push(row);
  while (history.length && history[0].t < d.t - MAX_HISTORY_S) history.shift();
}
function resetCoil(T0) {
  sim.rebuild(state.N, state.ss, T0);
  refreshInfo();
  history.length = 0;
  snapshot();
  record(latest);
}

// ------------------------------------------------------------------ presets
const PRESETS = [
  {
    id: "paper", label: "Paper demo", reset: 30, speed: 5, duration: 200,
    text: "Dostál & Havlena (2021) demo: flow step, inlet step, fan ramp",
    at: (t) => ({ m: t < 50 ? 100 : 75, Twi: t < 100 ? 60 : 70, V: t < 160 ? 450 : t < 170 ? 450 - 20 * (t - 160) : 250, Tai: 30 }),
  },
  {
    id: "cold", label: "Cold start", reset: 20, speed: 2, duration: 90,
    text: "Hot water reaches a cold coil",
    at: () => ({ m: 100, V: 350, Twi: 70, Tai: 20 }),
  },
  {
    id: "valve", label: "Valve closes", speed: 5, duration: 230,
    text: "Water stops for two minutes",
    at: (t, b) => ({ m: t >= 10 && t < 130 ? 0 : b.m || 100 }),
  },
  {
    id: "fan", label: "Fan off", speed: 5, duration: 230,
    text: "Fan stops for two minutes",
    at: (t, b) => ({ V: t >= 10 && t < 130 ? 0 : b.V || 450 }),
  },
  {
    id: "low", label: "Low water flow", speed: 5, duration: 300,
    text: "Water flow drops to 15 kg/h",
    at: (t, b) => ({ m: t >= 10 ? 15 : b.m }),
  },
];

function startPreset(def) {
  if (def.reset !== undefined) {
    state.Tai = def.at(0).Tai ?? state.Tai;
    resetCoil(def.reset);
  }
  state.preset = { def, t0: latest.t, base: { m: state.m, V: state.V, Twi: state.Twi, Tai: state.Tai } };
  setSpeed(def.speed);
  state.running = true;
  applyPreset();
  syncControls();
}
function stopPreset() {
  state.preset = null;
  syncControls();
}
function applyPreset() {
  const pr = state.preset;
  if (!pr) return;
  const t = latest.t - pr.t0;
  Object.assign(state, pr.def.at(t, pr.base));
  if (t >= pr.def.duration) state.preset = null;
}

// ------------------------------------------------------------------ controls
const sliders = {
  m: { el: $("mw"), out: $("mwOut"), f: (v) => `${v} kg/h` },
  V: { el: $("va"), out: $("vaOut"), f: (v) => `${v} m³/h` },
  Twi: { el: $("twi"), out: $("twiOut"), f: (v) => `${(+v).toFixed(1)} °C` },
  Tai: { el: $("tai"), out: $("taiOut"), f: (v) => `${(+v).toFixed(1)} °C` },
};
function syncControls() {
  for (const [k, s] of Object.entries(sliders)) {
    const v = k === "m" || k === "V" ? Math.round(state[k]) : state[k];
    if (document.activeElement !== s.el) s.el.value = v;
    s.out.textContent = s.f(v);
  }
  $("pause").textContent = state.running ? "Pause" : "Resume";
  for (const b of $("presets").children) b.setAttribute("aria-pressed", state.preset && state.preset.def.id === b.dataset.id ? "true" : "false");
  const ps = $("presetStatus");
  if (state.preset && latest) {
    ps.hidden = false;
    const t = Math.min(state.preset.def.duration, latest.t - state.preset.t0);
    $("presetText").textContent = `${state.preset.def.text} · ${Math.round(t)} / ${state.preset.def.duration} s`;
  } else ps.hidden = true;
  const hints = [];
  if (state.V > 0 && (state.V < 250 || state.V > 450)) hints.push("Air flow is outside the fitted 250–450 m³/h; the heat-transfer extension applies.");
  if (state.Twi < state.Tai) hints.push("Cooling: dry coil only, condensation isn't modelled.");
  $("rangeHint").textContent = hints.join(" ");
}
function setSpeed(v) {
  state.speed = v;
  for (const b of $("speed").children) b.setAttribute("aria-checked", +b.dataset.v === v ? "true" : "false");
}
function bindControls() {
  for (const [k, s] of Object.entries(sliders)) {
    s.el.addEventListener("input", () => {
      state[k] = +s.el.value;
      if (state.preset) stopPreset();
      if (!state.running && sim) snapshot();
      syncControls();
    });
  }
  const sp = $("speed");
  for (const v of SPEEDS) {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("role", "radio");
    b.dataset.v = v;
    b.textContent = `${v}×`;
    b.addEventListener("click", () => setSpeed(v));
    sp.appendChild(b);
  }
  setSpeed(state.speed);
  const pr = $("presets");
  for (const def of PRESETS) {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.id = def.id;
    b.textContent = def.label;
    b.title = def.text;
    b.disabled = true;
    b.addEventListener("click", () => startPreset(def));
    pr.appendChild(b);
  }
  $("presetStop").addEventListener("click", stopPreset);
  $("pause").addEventListener("click", () => { state.running = !state.running; syncControls(); });
  $("reset").addEventListener("click", () => { stopPreset(); resetCoil(state.Tai); });
  $("nParcels").addEventListener("change", (e) => {
    state.N = +e.target.value;
    sim.resample(state.N, state.ss);
    refreshInfo();
    snapshot();
  });
  $("ssCorr").addEventListener("change", (e) => {
    state.ss = e.target.checked;
    sim.resample(state.N, state.ss);
    refreshInfo();
    snapshot();
  });
  $("csv").addEventListener("click", downloadCsv);
  for (const id of ["pause", "reset", "nParcels", "ssCorr"]) $(id).disabled = true;
}

// ------------------------------------------------------------------ readouts
function updateTiles() {
  if (!latest) return;
  const d = latest;
  $("qVal").textContent = fmt.W(d.Q);
  $("qSub").textContent = state.V > 0 ? `steady state ${fmt.W(d.Qss)}` : `free convection · steady ${fmt.W(d.Qss)}`;
  $("twoVal").textContent = fmt.C(d.Two);
  $("twoSub").textContent = state.m > 0 ? `${fmt.K(state.Twi - d.Two)} below inlet` : "no flow: water at the outlet end";
  if (state.Twi < state.Tai && state.m > 0) $("twoSub").textContent = `${fmt.K(d.Two - state.Twi)} above inlet`;
  $("taoVal").textContent = fmt.C(d.Tao);
  $("taoSub").textContent = state.V > 0 ? `${d.Tao >= state.Tai ? "+" : "−"}${fmt.K(Math.abs(d.Tao - state.Tai))} vs air in` : "no air flow";
  const transit = state.m > 0 ? params.m_water / (state.m / 3600) : NaN;
  $("transitVal").textContent = state.m > 0 ? fmt.s(transit) : "–";
  $("transitSub").textContent = state.m > 0 ? `${params.N} parcels, ${fmt.s(transit / params.N)} each` : "valve closed";
}

let tableClock = 0;
function updateTable(force) {
  const details = document.querySelector(".table-card");
  if (!details.open || (!force && performance.now() - tableClock < 1000)) return;
  tableClock = performance.now();
  const body = document.querySelector("#dataTable tbody");
  body.replaceChildren();
  if (!history.length) return;
  const tEnd = history[history.length - 1].t;
  let k = history.length - 1;
  for (let i = 0; i <= 12; i++) {
    const target = tEnd - 5 * i;
    if (target < history[0].t - 1e-9) break;
    while (k > 0 && history[k].t > target + 1e-9) k--;
    const d = history[k];
    const tr = document.createElement("tr");
    for (const v of [d.t.toFixed(1), d.m.toFixed(0), d.V.toFixed(0), d.Twi.toFixed(1), d.Tai.toFixed(1), Math.round(d.Q).toString(), d.Two.toFixed(2), Number.isFinite(d.Tao) ? d.Tao.toFixed(2) : "–"]) {
      const td = document.createElement("td");
      td.textContent = v;
      tr.appendChild(td);
    }
    body.appendChild(tr);
  }
}
function downloadCsv() {
  const lines = ["time_s,water_flow_kgh,air_flow_m3h,water_in_C,air_in_C,heat_W,water_out_C,air_out_C,steady_heat_W"];
  for (const d of history) lines.push([d.t.toFixed(2), d.m, d.V, d.Twi, d.Tai, d.Q.toFixed(2), d.Two.toFixed(3), Number.isFinite(d.Tao) ? d.Tao.toFixed(3) : "", d.Qss.toFixed(2)].join(","));
  const blob = new Blob([lines.join("\n") + "\n"], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "fancoil_history.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// ------------------------------------------------------------------ main loop
let lastFrame = performance.now();
let frameNo = 0;
function frame(now) {
  const realDt = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;
  if (sim && latest) {
    if (state.running) {
      applyPreset();
      stepSim(realDt * state.speed);
    }
    const devs = [Math.abs(state.Twi - state.Tai), ...latest.Tw.map((t) => Math.abs(t - state.Tai)), ...latest.Tb.map((t) => Math.abs(t - state.Tai))];
    updateScale(Math.max(...devs));
    if (frameNo % 6 === 0) { syncControls(); updateTiles(); }
    const windowS = WINDOW_FOR_SPEED[state.speed];
    const tEnd = latest.t;
    chartQ.draw(history, tEnd, windowS);
    chartT.draw(history, tEnd, windowS);
    updateTable(false);
  }
  drawCoil(realDt);
  if (sim) drawScale();
  frameNo++;
  requestAnimationFrame(frame);
}

// ------------------------------------------------------------------ boot
async function boot() {
  const loadText = $("loadText");
  try {
    const { loadPyodide } = await import(PYODIDE_URL + "pyodide.mjs");
    const py = await loadPyodide({ indexURL: PYODIDE_URL });
    loadText.textContent = "Loading NumPy…";
    await py.loadPackage("numpy");
    loadText.textContent = "Loading fancoil…";
    const manifest = await (await fetch("py/manifest.json")).json();
    const root = "/home/pyodide/fcweb";
    py.FS.mkdirTree(`${root}/fancoil`);
    await Promise.all(manifest.files.map(async (f) => {
      const r = await fetch(`py/${f}`);
      if (!r.ok) throw new Error(`could not fetch py/${f} (${r.status})`);
      py.FS.writeFile(`${root}/${f}`, await r.text());
    }));
    py.runPython(`import sys\nif "${root}" not in sys.path: sys.path.insert(0, "${root}")`);
    const mod = py.pyimport("fancoil_web");
    sim = mod.Sim(state.N, state.ss, state.Tai);
    refreshInfo();
    snapshot();
    record(latest);
    $("overlay").hidden = true;
    for (const b of $("presets").children) b.disabled = false;
    for (const id of ["pause", "reset", "nParcels", "ssCorr"]) $(id).disabled = false;
    syncControls();
    updateTiles();
    document.body.dataset.ready = "true";
  } catch (err) {
    console.error(err);
    const box = document.querySelector(".overlay-box");
    box.classList.add("error");
    box.replaceChildren();
    const h = document.createElement("strong");
    h.textContent = "The simulator couldn't start.";
    const p = document.createElement("div");
    p.textContent = `Loading Python in the browser failed: ${err.message || err}. It needs a recent browser and access to cdn.jsdelivr.net.`;
    box.append(h, p);
  }
}

readTheme();
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { readTheme(); });
makeCharts();
bindControls();
syncControls();
requestAnimationFrame(frame);
boot();
