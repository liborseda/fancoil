// fancoil web simulator: drives the Python engine (Pyodide) and draws the coil and charts.

const PYODIDE_VERSION = "314.0.8";
const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

const MAX_HISTORY_S = 1300;
const SPEEDS = [1, 2, 5, 20, 60, "max"];
const WINDOW_FOR_SPEED = { 1: 120, 2: 180, 5: 300, 20: 600, 60: 1200, max: 1200 };
const CHUNK_S = 1; // longest single engine step, so scenario events land on time
const TEST_CHUNK_S = 0.2; // finer while a step test runs, so its timings don't depend on the speed
const LEAD_S = 10; // a step test holds the steady state this long before the step
const TEST_CAP_S = 1200; // and gives up this long after it
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const $ = (id) => document.getElementById(id);
const fmt = {
  W: (q) => (Number.isFinite(q) ? `${Math.round(q).toLocaleString("en-US")} W` : "–"),
  C: (t) => (Number.isFinite(t) ? `${t.toFixed(1)} °C` : "–"),
  K: (t) => (Number.isFinite(t) ? `${t.toFixed(1)} K` : "–"),
  s: (t) => (Number.isFinite(t) ? (t >= 100 ? `${Math.round(t)} s` : `${t.toFixed(1)} s`) : "–"),
};
function fmtClock(t) {
  t = Math.max(0, Math.floor(t + 1e-6));
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), sec = String(t % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${sec}` : `${m}:${sec}`;
}
const fmtDur = (t) => (!Number.isFinite(t) ? "–" : t < 10 ? `${t.toFixed(1)} s` : t < 100 ? `${Math.round(t)} s` : fmtClock(t));

// ------------------------------------------------------------------ state
const FAN_SPEEDS = [["Off", 0], ["Low", 250], ["Med", 350], ["High", 450]];
const CMP_SIZES = { parcels: [2, 4, 8, 12, 20, 40], fvm: [4, 10, 20, 50, 100, 200] };

const state = {
  m: 100, V: 450, Twi: 60, Tai: 22,
  speed: 2, N: 20, ss: true,
  status: "loading", // ready (waiting for Start) | running | paused | finished
  running: false, // status === "running"
  run: null, // scenario {kind: "scenario", def, t0, base} or step test {kind: "test", key, from, to, ...}
  note: null, // short message in the status bar: {text, until}
  onRelease: true,
  ghost: { kind: "none", n: 4, ss: true },
  ua: null, // {wb_ref, wb_exp, ba_mode, ba_ref, ba_exp, natural}
};
let uaDefaults = null;
let uaCurves = null;
let sim = null; // Python Sim proxy
let meta = null; // {m_water, cv_air, cp_water}
let latest = null; // last step: {t, Q, Two, Tao, phase, N, M, Tout, Tw, Tb, Qss, Twoss, Taoss, NTU, r, ghost}
const history = []; // {t, Q, Two, Tao, Twi, Tai, m, V, Qss, gQ, gTwo, gTao}
const pending = {}; // slider values waiting for release
const markers = []; // input changes shown on the time charts: {t, tLast, kind, parts | label}
const tests = []; // finished step tests, newest first
let testView = null; // the step test shown in the result card
const INPUT_INFO = {
  m: { name: "water flow", unit: "kg/h", digits: 0, short: (v) => `water ${v.toFixed(0)} kg/h` },
  V: { name: "air flow", unit: "m³/h", digits: 0, short: (v) => `air ${v.toFixed(0)} m³/h` },
  Twi: { name: "water inlet temperature", unit: "°C", digits: 1, short: (v) => `water in ${v.toFixed(1)} °C` },
  Tai: { name: "air inlet temperature", unit: "°C", digits: 1, short: (v) => `air in ${v.toFixed(1)} °C` },
};
const fmtIn = (k, v) => `${v.toFixed(INPUT_INFO[k].digits)} ${INPUT_INFO[k].unit}`;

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
const FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif";
function niceStep(range, target) {
  const raw = range / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const n = raw / mag;
  return (n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10) * mag;
}
function niceDomain(lo, hi, minSpan, zero) {
  if (zero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
  if (!Number.isFinite(lo)) { lo = 0; hi = 1; }
  if (hi - lo < minSpan) {
    const c = (hi + lo) / 2;
    lo = c - minSpan / 2; hi = c + minSpan / 2;
    if (zero && lo > 0) { hi -= lo; lo = 0; }
  }
  const step = niceStep(hi - lo, 4);
  return { lo: Math.floor(lo / step) * step, hi: Math.ceil(hi / step) * step, step };
}
const ghostOn = () => state.ghost.kind !== "none";
// line styles: main series solid 2px, context 1px, reference dashed grey, comparison dotted
function lineStyle(ctx, kind, color) {
  ctx.strokeStyle = color;
  ctx.lineJoin = "round";
  if (kind === "ref") { ctx.lineWidth = 1.5; ctx.setLineDash([6, 4]); ctx.lineCap = "butt"; }
  else if (kind === "ghost") { ctx.lineWidth = 2.2; ctx.setLineDash([0.5, 4.5]); ctx.lineCap = "round"; }
  else if (kind === "thin") { ctx.lineWidth = 1; ctx.setLineDash([]); ctx.lineCap = "round"; }
  else { ctx.lineWidth = 2; ctx.setLineDash([]); ctx.lineCap = "round"; }
}
function legendKey(cls, color) {
  const key = document.createElement("i");
  if (cls) key.className = cls;
  if (cls === "band") key.style.background = color;
  else key.style.borderTopColor = color;
  return key;
}

// shared hover / keyboard behaviour: a vertical crosshair that follows the pointer
class HoverChart {
  constructor(canvas, tip, legend) {
    this.canvas = canvas;
    this.tip = tip;
    this.legend = legend;
    this.hoverX = null;
    this.plot = null;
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
  }
  setLegend(entries) {
    const sig = entries.map((e) => e.label + e.cls + e.color).join("|");
    if (this.legendSig === sig) return;
    this.legendSig = sig;
    this.legend.replaceChildren();
    for (const e of entries) {
      const span = document.createElement("span");
      span.append(legendKey(e.cls, e.color), document.createTextNode(e.label));
      this.legend.appendChild(span);
    }
  }
  frame(m = { l: 54, r: 122, t: 10, b: 26 }) {
    const { ctx, w, h } = fitCanvas(this.canvas);
    ctx.clearRect(0, 0, w, h);
    const x0 = m.l, x1 = w - m.r, y0 = m.t, y1 = h - m.b;
    this.plot = { x0, x1, y0, y1, w, h };
    return ctx;
  }
  grid(ctx, dom, Y, tick) {
    const { x0, x1 } = this.plot;
    ctx.font = `12px ${FONT}`;
    ctx.fillStyle = theme.text2;
    ctx.strokeStyle = theme.grid;
    ctx.lineWidth = 1;
    ctx.setLineDash([]);
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let v = dom.lo; v <= dom.hi + dom.step * 1e-6; v += dom.step) {
      const y = Math.round(Y(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
      ctx.fillText(tick(v), x0 - 8, y);
    }
  }
  baseline(ctx, y) {
    ctx.strokeStyle = theme.axis;
    ctx.lineWidth = 1;
    ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(this.plot.x0, Math.round(y) + 0.5); ctx.lineTo(this.plot.x1, Math.round(y) + 0.5); ctx.stroke();
  }
  endLabels(ctx, labels) {
    const { x1, y0, y1 } = this.plot;
    const placed = [];
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    for (const l of labels) {
      if (!Number.isFinite(l.y) || placed.some((p) => Math.abs(p - l.y) < 14)) continue;
      placed.push(l.y);
      ctx.font = `${l.strong ? "600 " : ""}12px ${FONT}`;
      ctx.fillStyle = l.strong ? theme.text : theme.text2;
      ctx.fillText(l.text, x1 + 10, Math.max(y0 + 4, Math.min(y1 - 4, l.y)));
    }
  }
  crosshair(ctx, x, dots) {
    const { y0, y1 } = this.plot;
    ctx.strokeStyle = theme.axis;
    ctx.lineWidth = 1;
    ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, y0); ctx.lineTo(Math.round(x) + 0.5, y1); ctx.stroke();
    for (const [y, color] of dots) {
      if (!Number.isFinite(y)) continue;
      ctx.beginPath(); ctx.arc(x, y, 4, 0, 2 * Math.PI);
      ctx.fillStyle = color; ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = theme.surface; ctx.stroke();
    }
  }
  showTip(title, rows, x) {
    const tip = this.tip;
    tip.replaceChildren();
    const head = document.createElement("div");
    head.className = "tt-time";
    head.textContent = title;
    tip.appendChild(head);
    for (const r of rows) {
      const row = document.createElement("div");
      row.className = "tt-row";
      const b = document.createElement("b");
      b.textContent = r.value;
      const name = document.createElement("span");
      name.textContent = r.label;
      row.append(legendKey(r.cls, r.color), b, name);
      tip.appendChild(row);
    }
    tip.hidden = false;
    const tw = tip.offsetWidth;
    tip.style.left = `${x + 14 + tw > this.plot.w ? x - 14 - tw : x + 14}px`;
  }
}

// value over time; each series may carry a comparison-model key drawn dotted
class TimeChart extends HoverChart {
  constructor(canvas, tip, legend, opts) {
    super(canvas, tip, legend);
    this.opts = opts;
  }
  colorOf(s) { return theme[s.color]; }
  legendEntries() {
    const o = this.opts;
    const e = o.series.map((s) => ({ label: s.label, cls: s.thin ? "thin" : "", color: this.colorOf(s) }));
    if (o.ref) e.push({ label: o.ref.label, cls: "dash", color: theme.text2 });
    if (ghostOn() && o.series.some((s) => s.ghost)) e.push({ label: "comparison model", cls: "dot", color: theme.text2 });
    return e;
  }
  draw(hist, tStart, tEnd, marks) {
    this.setLegend(this.legendEntries());
    const ctx = this.frame();
    const { x0, x1, y0, y1 } = this.plot;
    const o = this.opts;
    const tSpan = Math.max(1, tEnd - tStart);
    const ms = (marks || []).filter((mk) => mk.t >= tStart - 1e-9 && mk.t <= tEnd + 1e-9).sort((a, b) => a.t - b.t);
    let first = hist.findIndex((d) => d.t >= tStart);
    if (first < 0) first = hist.length;
    const vis = hist.slice(Math.max(0, first - 1));
    const stride = Math.max(1, Math.floor(vis.length / ((x1 - x0) * 2)));
    const pts = [];
    for (let k = 0; k < vis.length; k += stride) pts.push(vis[k]);
    if (vis.length && pts[pts.length - 1] !== vis[vis.length - 1]) pts.push(vis[vis.length - 1]);
    const showGhost = ghostOn();
    const keys = o.series.flatMap((s) => (showGhost && s.ghost ? [s.key, s.ghost] : [s.key]));
    let lo = Infinity, hi = -Infinity;
    for (const d of pts) for (const k of keys) { const v = d[k]; if (Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }
    const last = hist[hist.length - 1];
    const refVal = o.ref && last ? last[o.ref.key] : NaN;
    if (Number.isFinite(refVal)) { lo = Math.min(lo, refVal); hi = Math.max(hi, refVal); }
    const dom = niceDomain(lo, hi, o.minSpan, o.zero);
    const X = (t) => x0 + ((t - tStart) / tSpan) * (x1 - x0);
    const Y = (v) => y1 - ((v - dom.lo) / (dom.hi - dom.lo)) * (y1 - y0);

    this.grid(ctx, dom, Y, o.tick);
    if (o.zero && dom.lo < 0 && dom.hi > 0) this.baseline(ctx, Y(0));
    const tStep = niceStep(tSpan, Math.max(2, Math.floor((x1 - x0) / 70)));
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillStyle = theme.text2;
    for (let t = Math.ceil(tStart / tStep) * tStep; t <= tStart + tSpan + 1e-6; t += tStep) ctx.fillText(`${Math.round(t)} s`, X(t), y1 + 8);
    this.baseline(ctx, y1);

    ctx.save();
    ctx.beginPath(); ctx.rect(x0, y0 - 4, x1 - x0 + 2, y1 - y0 + 8); ctx.clip();
    for (const mk of ms) {
      lineStyle(ctx, "thin", theme.axis);
      if (mk.kind === "settled") ctx.setLineDash([3, 3]);
      const x = Math.round(X(mk.t)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y1); ctx.stroke();
    }
    ctx.setLineDash([]);
    if (Number.isFinite(refVal)) {
      lineStyle(ctx, "ref", theme.text2);
      ctx.beginPath(); ctx.moveTo(x0, Y(refVal)); ctx.lineTo(x1, Y(refVal)); ctx.stroke();
    }
    const path = (key) => {
      ctx.beginPath();
      let pen = false;
      for (const d of pts) {
        const v = d[key];
        if (!Number.isFinite(v)) { pen = false; continue; }
        if (pen) ctx.lineTo(X(d.t), Y(v)); else { ctx.moveTo(X(d.t), Y(v)); pen = true; }
      }
      ctx.stroke();
    };
    for (const s of o.series.filter((s) => s.thin)) { lineStyle(ctx, "thin", this.colorOf(s)); path(s.key); }
    if (showGhost) for (const s of o.series.filter((s) => s.ghost)) { lineStyle(ctx, "ghost", this.colorOf(s)); path(s.ghost); }
    for (const s of o.series.filter((s) => !s.thin)) { lineStyle(ctx, "main", this.colorOf(s)); path(s.key); }
    ctx.setLineDash([]);
    ctx.restore();

    if (last) {
      const labels = o.series.map((s) => ({ y: Y(last[s.key]), text: `${o.value(last[s.key])} ${s.short}`.trim(), strong: !s.thin }));
      if (Number.isFinite(refVal)) labels.push({ y: Y(refVal), text: `${o.value(refVal)} ${o.ref.short}`, strong: false });
      this.endLabels(ctx, labels);
    }
    if (o.markLabels && ms.length) {
      ctx.font = `12px ${FONT}`;
      ctx.textBaseline = "top";
      ctx.textAlign = "left";
      const rows = [-Infinity, -Infinity, -Infinity]; // labels that would collide stack in up to three rows
      for (const mk of ms) {
        const label = markerLabel(mk), w = ctx.measureText(label).width, xm = X(mk.t);
        let x = xm + 5;
        if (x + w > x1) x = xm - 5 - w;
        const row = rows.findIndex((r) => x >= r + 8);
        if (row < 0 || x < x0) continue;
        const y = y0 + row * 18;
        ctx.fillStyle = theme.surface;
        ctx.globalAlpha = 0.85;
        ctx.fillRect(x - 3, y, w + 6, 17);
        ctx.globalAlpha = 1;
        ctx.fillStyle = theme.text2;
        ctx.fillText(label, x, y + 2);
        rows[row] = x + w;
      }
    }

    if (this.hoverX !== null && this.hoverX >= x0 && this.hoverX <= x1 && vis.length) {
      const t = tStart + ((this.hoverX - x0) / (x1 - x0)) * tSpan;
      let best = vis[0];
      for (const d of vis) if (Math.abs(d.t - t) < Math.abs(best.t - t)) best = d;
      const x = X(best.t);
      this.crosshair(ctx, x, o.series.map((s) => [Y(best[s.key]), this.colorOf(s)]));
      const rows = o.series.map((s) => ({ value: o.value(best[s.key]), label: s.label, cls: s.thin ? "thin" : "", color: this.colorOf(s) }));
      if (o.ref) rows.push({ value: o.value(best[o.ref.key]), label: o.ref.label, cls: "dash", color: theme.text2 });
      if (showGhost) for (const s of o.series.filter((s) => s.ghost)) rows.push({ value: o.value(best[s.ghost]), label: `comparison, ${s.label}`, cls: "dot", color: this.colorOf(s) });
      this.showTip(`t = ${best.t.toFixed(1)} s`, rows, x);
    } else this.tip.hidden = true;
  }
}

// temperature against position along the tube (0 = inlet, 1 = outlet)
class ProfileChart extends HoverChart {
  legendEntries() {
    const e = [
      { label: "water parcels", cls: "", color: theme.s1 },
      { label: "tube and fins", cls: "", color: theme.s2 },
      { label: "steady state", cls: "dash", color: theme.text2 },
    ];
    if (ghostOn()) e.push({ label: "comparison model", cls: "dot", color: theme.text2 });
    return e;
  }
  draw(d) {
    this.setLegend(this.legendEntries());
    const ctx = this.frame();
    if (!d) return;
    const { x0, x1, y0, y1 } = this.plot;
    const N = d.N, p = d.phase;
    const main = {
      we: [0, ...Array.from({ length: N }, (_, i) => (i + p) / N), 1], wt: d.Tw,
      be: Array.from({ length: d.M + 1 }, (_, j) => j / d.M), bt: d.Tb,
    };
    const g = ghostOn() && d.ghost ? d.ghost : null;
    const ssW = (x) => (d.NTU < 0 ? state.Tai : state.Tai + (state.Twi - state.Tai) * Math.exp(-d.NTU * x));
    const ssB = (x) => state.Tai + d.r * (ssW(x) - state.Tai);
    const values = [...main.wt, ...main.bt, state.Tai, ssW(0), ssW(1), ssB(0), ssB(1), ...(g ? [...g.wt, ...g.bt] : [])];
    const dom = niceDomain(Math.min(...values.filter(Number.isFinite)), Math.max(...values.filter(Number.isFinite)), 4, false);
    const X = (u) => x0 + u * (x1 - x0);
    const Y = (v) => y1 - ((v - dom.lo) / (dom.hi - dom.lo)) * (y1 - y0);

    this.grid(ctx, dom, Y, (v) => `${v.toFixed(0)}`);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillStyle = theme.text2;
    for (const [u, txt] of [[0, "inlet"], [0.25, "25 %"], [0.5, "50 %"], [0.75, "75 %"], [1, "outlet"]]) ctx.fillText(txt, X(u), y1 + 8);
    this.baseline(ctx, y1);

    ctx.save();
    ctx.beginPath(); ctx.rect(x0 - 2, y0 - 4, x1 - x0 + 4, y1 - y0 + 8); ctx.clip();
    // air inlet reference
    lineStyle(ctx, "thin", theme.context);
    ctx.beginPath(); ctx.moveTo(x0, Y(state.Tai)); ctx.lineTo(x1, Y(state.Tai)); ctx.stroke();
    // exact steady-state profiles
    lineStyle(ctx, "ref", theme.text2);
    for (const f of [ssW, ssB]) {
      ctx.beginPath();
      for (let k = 0; k <= 80; k++) { const u = k / 80; if (k) ctx.lineTo(X(u), Y(f(u))); else ctx.moveTo(X(u), Y(f(u))); }
      ctx.stroke();
    }
    const steps = (edges, temps) => {
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < temps.length; i++) {
        if (!Number.isFinite(temps[i])) continue;
        const xa = X(edges[i]), xb = X(edges[i + 1]), y = Y(temps[i]);
        if (started) ctx.lineTo(xa, y); else { ctx.moveTo(xa, y); started = true; }
        ctx.lineTo(xb, y);
      }
      ctx.stroke();
    };
    if (g) {
      lineStyle(ctx, "ghost", theme.s2); steps(g.be, g.bt);
      lineStyle(ctx, "ghost", theme.s1); steps(g.we, g.wt);
    }
    lineStyle(ctx, "main", theme.s2); steps(main.be, main.bt);
    lineStyle(ctx, "main", theme.s1); steps(main.we, main.wt);
    ctx.setLineDash([]);
    ctx.restore();

    const lastW = main.wt[main.wt.length - 1], lastB = main.bt[main.bt.length - 1];
    this.endLabels(ctx, [
      { y: Y(lastW), text: `${fmt.C(lastW)} water`, strong: true },
      { y: Y(lastB), text: `${fmt.C(lastB)} body`, strong: true },
      { y: Y(ssW(1)), text: `${fmt.C(ssW(1))} steady`, strong: false },
    ]);

    if (this.hoverX !== null && this.hoverX >= x0 && this.hoverX <= x1) {
      const u = (this.hoverX - x0) / (x1 - x0);
      const at = (edges, temps) => {
        for (let i = 0; i < temps.length; i++) if (u >= edges[i] && u <= edges[i + 1] && edges[i + 1] > edges[i]) return temps[i];
        return NaN;
      };
      const w = at(main.we, main.wt), b = at(main.be, main.bt);
      this.crosshair(ctx, this.hoverX, [[Y(w), theme.s1], [Y(b), theme.s2]]);
      const rows = [
        { value: fmt.C(w), label: "water parcel", cls: "", color: theme.s1 },
        { value: fmt.C(b), label: "tube and fins", cls: "", color: theme.s2 },
        { value: fmt.C(ssW(u)), label: "steady state, water", cls: "dash", color: theme.text2 },
        { value: fmt.C(ssB(u)), label: "steady state, body", cls: "dash", color: theme.text2 },
      ];
      if (g) {
        rows.push({ value: fmt.C(at(g.we, g.wt)), label: "comparison, water", cls: "dot", color: theme.s1 });
        rows.push({ value: fmt.C(at(g.be, g.bt)), label: "comparison, body", cls: "dot", color: theme.s2 });
      }
      this.showTip(`${(u * 100).toFixed(0)} % along the tube`, rows, this.hoverX);
    } else this.tip.hidden = true;
  }
}

// heat-transfer coefficient against flow: current, published, operating point
class UACurveChart extends HoverChart {
  constructor(canvas, tip, legend, opts) {
    super(canvas, tip, legend);
    this.opts = opts;
  }
  legendEntries(samePub) {
    const o = this.opts;
    const e = [{ label: samePub ? "published" : "current", cls: "", color: theme[o.color] }];
    if (!samePub) e.push({ label: "published", cls: "dash", color: theme.text2 });
    if (o.cap) e.push({ label: "air capacity rate", cls: "thin", color: theme.context });
    if (o.band) e.push({ label: "fitted range", cls: "band", color: theme.grid });
    return e;
  }
  draw(curves, d) {
    const o = this.opts;
    const cur = curves && curves[o.cur], pub = curves && curves[o.pub];
    if (cur !== this.curRef) { this.curRef = cur; this.samePub = !!cur && cur.every((v, i) => Math.abs(v - pub[i]) <= 1e-9 * Math.max(1, Math.abs(v))); }
    const samePub = this.samePub;
    this.setLegend(this.legendEntries(samePub));
    const ctx = this.frame({ l: 48, r: 18, t: 12, b: 26 });
    if (!curves || !d) return;
    const { x0, x1, y0, y1 } = this.plot;
    const xs = curves[o.x];
    const xmax = xs[xs.length - 1];
    const flow = state[o.flowKey], uaNow = d[o.uaKey];
    const top = Math.max(...cur, ...pub, Number.isFinite(uaNow) ? uaNow : 0);
    const dom = niceDomain(0, top, 10, true);
    const X = (x) => x0 + (x / xmax) * (x1 - x0);
    const Y = (v) => y1 - ((v - dom.lo) / (dom.hi - dom.lo)) * (y1 - y0);
    if (o.band) {
      ctx.fillStyle = theme.grid;
      ctx.globalAlpha = 0.6;
      ctx.fillRect(X(o.band[0]), y0, X(o.band[1]) - X(o.band[0]), y1 - y0);
      ctx.globalAlpha = 1;
    }
    this.grid(ctx, dom, Y, (v) => `${v.toFixed(0)}`);
    const step = niceStep(xmax, Math.max(2, Math.floor((x1 - x0) / 60)));
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillStyle = theme.text2;
    for (let x = 0; x <= xmax + 1e-9; x += step) ctx.fillText(x === 0 ? `0 ${o.unit}` : `${x}`, X(x), y1 + 8);
    this.baseline(ctx, y1);
    ctx.save();
    ctx.beginPath(); ctx.rect(x0, y0 - 4, x1 - x0 + 2, y1 - y0 + 8); ctx.clip();
    const line = (ys) => { ctx.beginPath(); ys.forEach((v, i) => (i ? ctx.lineTo(X(xs[i]), Y(v)) : ctx.moveTo(X(xs[i]), Y(v)))); ctx.stroke(); };
    if (o.cap) { lineStyle(ctx, "thin", theme.context); line(curves[o.cap]); }
    if (!samePub) { lineStyle(ctx, "ref", theme.text2); line(pub); }
    lineStyle(ctx, "main", theme[o.color]); line(cur);
    ctx.setLineDash([]);
    ctx.restore();
    // operating point with its value
    if (Number.isFinite(uaNow)) {
      const px = X(Math.min(flow, xmax)), py = Y(uaNow);
      ctx.beginPath(); ctx.arc(px, py, 5, 0, 2 * Math.PI);
      ctx.fillStyle = theme[o.color]; ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = theme.surface; ctx.stroke();
      ctx.font = `600 12px ${FONT}`;
      ctx.fillStyle = theme.text;
      ctx.textBaseline = "bottom";
      const label = `${Math.round(uaNow)} W/K`;
      const tw = ctx.measureText(label).width;
      ctx.textAlign = px + 10 + tw > x1 ? "right" : "left";
      ctx.fillText(label, ctx.textAlign === "right" ? px - 10 : px + 10, py - 6);
    }
    if (this.hoverX !== null && this.hoverX >= x0 && this.hoverX <= x1) {
      const x = ((this.hoverX - x0) / (x1 - x0)) * xmax;
      const i = Math.max(0, Math.min(xs.length - 2, Math.floor((x / xmax) * (xs.length - 1))));
      const f = (x - xs[i]) / (xs[i + 1] - xs[i]);
      const at = (ys) => ys[i] + f * (ys[i + 1] - ys[i]);
      this.crosshair(ctx, this.hoverX, [[Y(at(cur)), theme[o.color]]]);
      const rows = [{ value: `${at(cur).toFixed(1)} W/K`, label: samePub ? "published" : "current", cls: "", color: theme[o.color] }];
      if (!samePub) rows.push({ value: `${at(pub).toFixed(1)} W/K`, label: "published", cls: "dash", color: theme.text2 });
      if (o.cap) rows.push({ value: `${at(curves[o.cap]).toFixed(1)} W/K`, label: "air capacity rate", cls: "thin", color: theme.context });
      this.showTip(`${Math.round(x)} ${o.unit}`, rows, this.hoverX);
    } else this.tip.hidden = true;
  }
}

let chartQ, chartT, chartP, chartUw, chartUa;
function makeCharts() {
  chartQ = new TimeChart($("chartQ"), $("tipQ"), $("legendQ"), {
    series: [{ key: "Q", label: "heat output", short: "", color: "s1", ghost: "gQ" }],
    ref: { key: "Qss", label: "steady state for current inputs", short: "steady" },
    zero: true, minSpan: 200, markLabels: true,
    tick: (v) => (Math.abs(v) >= 10000 ? `${(v / 1000).toFixed(0)}K` : v.toLocaleString("en-US")),
    value: (v) => fmt.W(v),
  });
  chartT = new TimeChart($("chartT"), $("tipT"), $("legendT"), {
    series: [
      { key: "Two", label: "water out", short: "water out", color: "s1", ghost: "gTwo" },
      { key: "Tao", label: "air out", short: "air out", color: "s2", ghost: "gTao" },
      { key: "Twi", label: "water in", short: "water in", color: "context", thin: true },
      { key: "Tai", label: "air in", short: "air in", color: "context", thin: true },
    ],
    zero: false, minSpan: 4,
    tick: (v) => `${v.toFixed(0)}`,
    value: (v) => fmt.C(v),
  });
  chartP = new ProfileChart($("chartP"), $("tipP"), $("legendP"));
  chartUw = new UACurveChart($("chartUw"), $("tipUw"), $("legendUw"), {
    x: "m", cur: "wb", pub: "wb0", color: "s1", unit: "kg/h", flowKey: "m", uaKey: "UAwb",
  });
  chartUa = new UACurveChart($("chartUa"), $("tipUa"), $("legendUa"), {
    x: "v", cur: "ba", pub: "ba0", cap: "cap", band: [250, 450], color: "s2", unit: "m³/h", flowKey: "V", uaKey: "UAba",
  });
}

// ------------------------------------------------------------------ simulation bridge
function callSim(method, ...args) {
  const res = sim[method](...args);
  const obj = res.toJs({ dict_converter: Object.fromEntries });
  res.destroy();
  return obj;
}
function stepSim(dt) {
  latest = callSim("step", dt, state.m, state.V, state.Twi, state.Tai);
  record(latest);
}
function snapshot() {
  latest = callSim("snapshot", state.m, state.V, state.Twi, state.Tai);
}
function record(d) {
  // keep rows about 0.1 s apart; the newest row is live and replaced until the gap is reached
  const g = d.ghost;
  const row = {
    t: d.t, Q: d.Q, Two: d.Two, Tao: d.Tao, Twi: state.Twi, Tai: state.Tai, m: state.m, V: state.V, Qss: d.Qss,
    gQ: g ? g.Q : NaN, gTwo: g ? g.Two : NaN, gTao: g ? g.Tao : NaN,
  };
  const n = history.length;
  if (n >= 2 && d.t - history[n - 2].t < 0.1) history[n - 1] = row;
  else history.push(row);
  while (history.length && history[0].t < d.t - MAX_HISTORY_S) history.shift();
  while (markers.length && history.length && markers[0].t < history[0].t) markers.shift();
}
function restart(fn) {
  fn();
  history.length = 0;
  markers.length = 0;
  snapshot();
  record(latest);
}
const resetCoil = (T0) => restart(() => sim.rebuild(state.N, state.ss, T0));
const resetSteady = () => restart(() => sim.reset_steady(state.m, state.V, state.Twi, state.Tai));

// ------------------------------------------------------------------ playback: status, scenarios, step tests
function setStatus(s) {
  state.status = s;
  state.running = s === "running";
  syncTransport();
}
function play() {
  if (!sim || !latest) return;
  if (state.status === "finished") state.run = null; // carry on freely from the end of the run
  setStatus("running");
}
const togglePlay = () => (state.running ? setStatus("paused") : play());
function say(text) {
  state.note = { text, until: performance.now() + 7000 };
  syncTransport();
}
const runName = (r) => (r.kind === "scenario" ? r.def.label : "Step test");
// End the scenario or step test in progress; the coil keeps its state. With a reason
// (the user took over), a finished run stays on the charts until Continue or a reset.
function cancelRun(why) {
  const r = state.run;
  if (!r || (why && r.done)) return;
  state.run = null;
  if (r.done) return;
  if (r.kind === "test") { r.cancelled = true; renderTest(); }
  if (why) say(`${runName(r)} ${state.status === "ready" ? "cleared" : "stopped"}: ${why}.`);
}
function cancelTest(why) {
  if (state.run && state.run.kind === "test") cancelRun(why);
}
function finishRun(text) {
  state.run.done = true;
  state.run.endText = text;
  setStatus("finished");
}
function resetTo(kind) {
  cancelRun();
  for (const k of Object.keys(pending)) delete pending[k];
  if (kind === "steady") resetSteady(); else resetCoil(state.Tai);
  setStatus("ready");
  syncControls();
}
function noteChange(k, v) {
  if (!latest || latest.t <= 1e-9) return; // nothing to mark before the run has started
  const t = latest.t, text = INPUT_INFO[k].short(v);
  const last = markers[markers.length - 1];
  // a slider drag or a ramp keeps updating one marker; changes at the same moment share one
  if (last && last.parts && ((k in last.parts && t - last.tLast < 1.5) || t - last.t < 0.05)) {
    last.parts[k] = text;
    last.tLast = t;
    return;
  }
  markers.push({ t, tLast: t, kind: "change", parts: { [k]: text } });
}
const markerLabel = (mk) => mk.label ?? Object.values(mk.parts).join(", ");

const SCENARIOS = [
  {
    id: "paper", label: "Paper demo", start: 30, speed: 5, duration: 200, events: [50, 100, 160, 170], publishedUA: true,
    text: "Dostál & Havlena (2021) demo: flow step, inlet step, fan ramp",
    at: (t) => ({ m: t < 50 ? 100 : 75, Twi: t < 100 ? 60 : 70, V: t < 160 ? 450 : t < 170 ? 450 - 20 * (t - 160) : 250, Tai: 30 }),
  },
  {
    id: "cold", label: "Cold start", start: 20, speed: 2, duration: 90,
    text: "Hot water reaches a cold coil",
    at: () => ({ m: 100, V: 350, Twi: 70, Tai: 20 }),
  },
  {
    id: "valve", label: "Valve closes", start: "steady", speed: 5, duration: 230, events: [10, 130],
    text: "From steady state, the water stops for two minutes",
    at: (t, b) => ({ m: t >= 10 && t < 130 ? 0 : b.m || 100 }),
  },
  {
    id: "fan", label: "Fan off", start: "steady", speed: 5, duration: 230, events: [10, 130],
    text: "From steady state, the fan stops for two minutes",
    at: (t, b) => ({ V: t >= 10 && t < 130 ? 0 : b.V || 450 }),
  },
  {
    id: "low", label: "Low water flow", start: "steady", speed: 5, duration: 300, events: [10],
    text: "From steady state, the water flow drops to 15 kg/h",
    at: (t, b) => ({ m: t >= 10 ? 15 : b.m || 100 }),
  },
];
function loadScenario(def) {
  cancelRun();
  for (const k of Object.keys(pending)) delete pending[k];
  if (def.publishedUA && !uaIsPublished()) applyUA({ ...uaDefaults });
  const base = { m: state.m, V: state.V, Twi: state.Twi, Tai: state.Tai };
  Object.assign(state, def.at(0, base));
  if (def.start === "steady") resetSteady(); else resetCoil(def.start);
  state.run = { kind: "scenario", def, t0: latest.t, base };
  setSpeed(def.speed);
  setStatus("ready");
  syncControls();
}

// inputs the run prescribes at the current time
function applyRun() {
  const r = state.run;
  if (!r || r.done || !latest) return;
  const t = latest.t + 1e-6;
  const target = r.kind === "scenario" ? r.def.at(Math.min(t - r.t0, r.def.duration), r.base) : { [r.key]: t < r.tStep ? r.from : r.to };
  for (const [k, v] of Object.entries(target)) {
    if (state[k] === v) continue;
    state[k] = v;
    if (r.kind === "scenario") noteChange(k, v);
    else markers.push({ t: latest.t, kind: "step", label: `step: ${INPUT_INFO[k].short(v)}` });
  }
}
// times at which the run changes something; engine steps end exactly there
function runEvents(r) {
  if (r.kind === "scenario") return [...(r.def.events || []), r.def.duration].map((e) => r.t0 + e);
  return [r.tStep, r.tStep + TEST_CAP_S];
}
const testRunning = () => state.run && !state.run.done && state.run.kind === "test";
function advance(dt) {
  while (dt > 1e-9 && state.running) {
    const r = state.run;
    let h = Math.min(dt, testRunning() ? TEST_CHUNK_S : CHUNK_S);
    if (r && !r.done) for (const e of runEvents(r)) if (e > latest.t + 1e-6) h = Math.min(h, e - latest.t);
    applyRun();
    stepSim(h);
    dt -= h;
    afterStep();
  }
}
function afterStep() {
  const r = state.run;
  if (!r || r.done) return;
  const t = latest.t;
  if (r.kind === "scenario") {
    if (t - r.t0 >= r.def.duration - 1e-6) finishRun(`${r.def.label} finished`);
    return;
  }
  if (t <= r.tStep + 1e-6) return;
  if (!r.after) {
    r.after = { Q: latest.Qss, Two: latest.Twoss, Tao: latest.Taoss };
    r.tracks = makeTracks(r);
  }
  const ts = t - r.tStep;
  let settled = true;
  for (const tr of r.tracks) {
    updateTrack(tr, ts, latest[tr.key]);
    if (ts - tr.lastOut < Math.max(10, 0.15 * ts)) settled = false;
  }
  if (settled) finishTest(r, true);
  else if (ts >= TEST_CAP_S - 1e-6) finishTest(r, false);
}

// step test: one input steps, the response is followed until it has settled
const TRACKS = [
  { key: "Q", label: "Heat output", floor: 2, val: (v) => fmt.W(v), diff: (v) => signed(v, (x) => `${Math.round(x).toLocaleString("en-US")} W`) },
  { key: "Two", label: "Water outlet", floor: 0.05, val: (v) => fmt.C(v), diff: (v) => signed(v, fmt.K) },
  { key: "Tao", label: "Air outlet", floor: 0.05, val: (v) => fmt.C(v), diff: (v) => signed(v, fmt.K) },
];
const LEVELS = [0.1, 0.283, 0.632];
function makeTracks(r) {
  return TRACKS.filter((s) => Number.isFinite(r.before[s.key]) && Number.isFinite(r.after[s.key])).map((s) => {
    const x0 = r.before[s.key], x1 = r.after[s.key], d = x1 - x0;
    return {
      key: s.key, x0, x1, d, band: Math.max(0.02 * Math.abs(d), s.floor), meaningful: Math.abs(d) > s.floor,
      tPrev: 0, fPrev: 0, cross: {}, peak: 0, first: null, lastOut: 0,
    };
  });
}
function updateTrack(tr, ts, x) {
  if (!Number.isFinite(x)) return;
  if (Math.abs(x - tr.x1) > tr.band) tr.lastOut = ts;
  if (!tr.meaningful) return;
  const f = (x - tr.x0) / tr.d; // fraction of the change reached
  if (tr.first === null) tr.first = f;
  for (const lv of LEVELS) {
    if (tr.cross[lv] === undefined && f >= lv) tr.cross[lv] = tr.tPrev + ((lv - tr.fPrev) / (f - tr.fPrev)) * (ts - tr.tPrev);
  }
  tr.peak = Math.max(tr.peak, f);
  tr.tPrev = ts;
  tr.fPrev = f;
}
const clampInput = (k, v) => Math.min(+inputs[k].range.max, Math.max(+inputs[k].range.min, v));
const stepText = (r) => `${INPUT_INFO[r.key].name} ${fmtIn(r.key, r.from)} → ${fmtIn(r.key, r.to)}`;
function conditionsText(key) {
  const parts = ["m", "V", "Twi", "Tai"].filter((k) => k !== key).map((k) => INPUT_INFO[k].short(state[k]));
  parts.push(`${state.N} parcels${state.ss ? "" : ", no correction"}`, uaIsPublished() ? "published UA" : "own UA");
  return parts.join(" · ");
}
function testDefaults(key) {
  const from = state[key], hi = +inputs[key].range.max;
  let to;
  if (key === "m") to = from >= 60 ? from - 50 : from + 50;
  else if (key === "V") to = from >= 350 ? 250 : 450;
  else if (key === "Twi") to = from + 10 <= hi ? from + 10 : from - 10;
  else to = from + 4 <= hi ? from + 4 : from - 4;
  return [from, clampInput(key, to)];
}
function syncTestFields(fresh) {
  const key = $("testKey").value, inp = inputs[key], info = INPUT_INFO[key];
  const from = $("testFrom"), to = $("testTo");
  for (const el of [from, to]) { el.min = inp.range.min; el.max = inp.range.max; el.step = inp.range.step; }
  $("testUnit").textContent = info.unit;
  if (fresh) {
    const [a, b] = testDefaults(key);
    from.value = a.toFixed(info.digits);
    to.value = b.toFixed(info.digits);
  }
  const a = parseFloat(from.value), b = parseFloat(to.value);
  $("testRun").disabled = !sim || !Number.isFinite(a) || !Number.isFinite(b) || clampInput(key, a) === clampInput(key, b);
}
function startTest() {
  const key = $("testKey").value;
  const from = clampInput(key, parseFloat($("testFrom").value)), to = clampInput(key, parseFloat($("testTo").value));
  if (!sim || !Number.isFinite(from) || !Number.isFinite(to) || from === to) { syncTestFields(false); return; }
  cancelRun();
  for (const k of Object.keys(pending)) delete pending[k];
  state[key] = from;
  resetSteady();
  testView = state.run = {
    kind: "test", key, from, to, t0: latest.t, tStep: latest.t + LEAD_S,
    before: { Q: latest.Qss, Two: latest.Twoss, Tao: latest.Taoss }, after: null, tracks: [],
    conditions: conditionsText(key),
  };
  syncControls();
  setStatus("running"); // not play(): from "finished" that would drop the new run
  renderTest();
}
function finishTest(r, settled) {
  r.settled = settled;
  r.settleT = Math.max(0, ...r.tracks.map((tr) => tr.lastOut));
  if (settled) markers.push({ t: r.tStep + r.settleT, kind: "settled", label: "settled" });
  const q = r.tracks.find((tr) => tr.key === "Q");
  tests.unshift({
    r, step: stepText(r), conditions: r.conditions, q: `${fmt.W(r.before.Q)} → ${fmt.W(r.after.Q)}`,
    t63: q && q.meaningful ? fmtDur(q.cross[0.632]) : "–", settle: settled ? fmtDur(r.settleT) : `> ${fmtDur(TEST_CAP_S)}`,
  });
  if (tests.length > 8) tests.pop();
  finishRun(settled ? `Step test settled ${fmtDur(r.settleT)} after the step` : `Step test stopped: not settled within ${fmtDur(TEST_CAP_S)}`);
  renderTest();
}
function gainText(r, q) {
  const K = q.d / (r.to - r.from);
  const unit = r.key === "m" ? "W per kg/h" : r.key === "V" ? "W per m³/h" : "W/K";
  const digits = Math.abs(K) >= 100 ? 0 : Math.abs(K) >= 10 ? 1 : 2;
  return `${K.toFixed(digits).replace("-", "−")} ${unit}`;
}
function tableRow(body, cells, cls) {
  const tr = document.createElement("tr");
  cells.forEach((c, i) => {
    const td = document.createElement("td");
    td.textContent = c;
    if (cls && cls[i]) td.className = cls[i];
    tr.appendChild(td);
  });
  body.appendChild(tr);
}
function renderTest() {
  const r = testView, card = $("testCard");
  card.hidden = !r;
  if (!r) return;
  const open = !r.done && !r.cancelled;
  $("testTitle").textContent = `Step response: ${stepText(r)}`;
  $("testState").textContent = r.cancelled ? "cancelled before it settled"
    : r.done ? (r.settled ? `settled ${fmtDur(r.settleT)} after the step` : `not settled within ${fmtDur(TEST_CAP_S)}`)
    : r.after ? "waiting for everything to settle…" : `steady state; the step comes at ${fmtClock(LEAD_S)}`;
  const body = $("testTable").tBodies[0];
  body.replaceChildren();
  const wait = open ? "…" : "–";
  for (const s of TRACKS) {
    const x0 = r.before[s.key], x1 = r.after ? r.after[s.key] : NaN;
    if (!Number.isFinite(x0) && r.after && !Number.isFinite(x1)) continue; // air outlet with the fan off throughout
    const tr = r.tracks.find((x) => x.key === s.key);
    const cells = [s.label, s.val(x0), r.after ? s.val(x1) : wait, r.after ? s.diff(x1 - x0) : wait];
    if (tr && tr.meaningful) {
      cells.push(tr.cross[0.1] !== undefined ? fmtDur(tr.cross[0.1]) : wait);
      cells.push(tr.cross[0.632] !== undefined ? fmtDur(tr.cross[0.632]) : wait);
      cells.push(r.done ? (r.settled ? fmtDur(tr.lastOut) : `> ${fmtDur(TEST_CAP_S)}`) : wait);
      cells.push(tr.peak > 1.02 ? `${Math.round((tr.peak - 1) * 100)} %` : open ? "…" : r.done ? "none" : "–");
    } else cells.push(...(r.after || !open ? ["–", "–", "–", "–"] : ["…", "…", "…", "…"]));
    tableRow(body, cells, cells.map((c) => (c === "…" ? "pending" : "")));
  }
  $("testNote").textContent = `Other inputs and model: ${r.conditions}. Times are counted from the step.`;
  let fit = "";
  const q = r.tracks.find((x) => x.key === "Q");
  if (r.done && q && q.meaningful) {
    if (q.first !== null && q.first >= 0.2) {
      const jump = signed(q.first * q.d, (x) => `${Math.round(x).toLocaleString("en-US")} W`);
      fit = `The heat output jumps ${jump} at once, because the heat-transfer coefficients change with the flow, and then creeps to its new value; a first-order fit would mislead.`;
    } else if (q.peak > 1.05) fit = `The heat output overshoots its new steady value by ${Math.round((q.peak - 1) * 100)} % of the change, so a first-order fit would mislead.`;
    else if (q.cross[0.283] !== undefined && q.cross[0.632] !== undefined) {
      const tau = 1.5 * (q.cross[0.632] - q.cross[0.283]);
      const theta = Math.max(0, q.cross[0.632] - tau);
      fit = `First-order fit of the heat output: gain ${gainText(r, q)}, time constant ${fmtDur(tau)}, dead time ${fmtDur(theta)}.`;
    }
  }
  $("testFit").textContent = fit;
  const prev = tests.filter((x) => x.r !== r);
  $("testHistoryWrap").hidden = !prev.length;
  const hb = $("testHistory").tBodies[0];
  hb.replaceChildren();
  for (const x of prev) tableRow(hb, [x.step, x.conditions, x.q, x.t63, x.settle]);
}

// the bar above the coil
function syncTransport() {
  const st = state.status, r = state.run;
  $("transport").dataset.status = st;
  $("play").textContent = { running: "❚❚ Pause", paused: "▶ Resume", finished: "▶ Continue" }[st] ?? "▶ Start";
  $("startBig").hidden = st !== "ready";
  let text;
  if (state.note && state.note.until > performance.now()) text = state.note.text;
  else {
    state.note = null;
    let what = "";
    if (r && !r.done) {
      if (r.kind === "scenario") what = r.def.label;
      else what = latest && latest.t < r.tStep - 1e-6 ? `Step test · steady until ${fmtClock(r.tStep)}` : "Step test · waiting to settle";
    }
    if (st === "loading") text = "Loading…";
    else if (st === "ready") text = what ? `${what} loaded · press Start` : "Ready · press Start";
    else if (st === "running") text = what ? `Running · ${what}` : "Running";
    else if (st === "paused") text = what ? `Paused · ${what}` : "Paused";
    else text = (r && r.endText) || "Finished";
  }
  $("statusText").textContent = text;
  if (latest) $("clock").textContent = r && r.kind === "scenario" ? `${fmtClock(latest.t - r.t0)} / ${fmtClock(r.def.duration)}` : fmtClock(latest.t);
  $("progress").style.width = r && r.kind === "scenario" && latest ? `${Math.min(100, ((latest.t - r.t0) / r.def.duration) * 100)}%` : "0";
}
function chartRange() {
  const t = latest.t, r = state.run;
  if (r && r.kind === "scenario") return [r.t0, Math.max(t, r.t0 + r.def.duration)];
  if (r && r.kind === "test") return [r.t0, Math.max(t, r.tStep + 50)];
  const t0 = Math.max(history.length ? history[0].t : 0, t - WINDOW_FOR_SPEED[state.speed]);
  return [t0, Math.max(t, t0 + 30)];
}
function bindResetMenu() {
  const btn = $("resetBtn"), menu = $("resetMenu");
  const items = [...menu.querySelectorAll("[data-reset]")];
  const open = (on) => {
    menu.hidden = !on;
    btn.setAttribute("aria-expanded", String(on));
    if (on) items[0].focus();
  };
  btn.addEventListener("click", () => open(menu.hidden));
  document.addEventListener("click", (e) => { if (!menu.hidden && !e.target.closest(".menu-wrap")) open(false); });
  menu.addEventListener("keydown", (e) => {
    const i = items.indexOf(document.activeElement);
    if (e.key === "Escape") { open(false); btn.focus(); }
    else if (e.key === "ArrowDown") items[(i + 1) % items.length].focus();
    else if (e.key === "ArrowUp") items[(i - 1 + items.length) % items.length].focus();
    else return;
    e.preventDefault();
  });
  for (const b of items) b.addEventListener("click", () => { open(false); resetTo(b.dataset.reset); });
}
function bindTest() {
  $("testKey").addEventListener("change", () => syncTestFields(true));
  for (const id of ["testFrom", "testTo"]) {
    $(id).addEventListener("input", () => syncTestFields(false));
    $(id).addEventListener("keydown", (e) => { if (e.key === "Enter") startTest(); });
  }
  $("testRun").addEventListener("click", startTest);
  $("testClear").addEventListener("click", () => {
    const keep = tests.filter((x) => x.r === testView);
    tests.length = 0;
    tests.push(...keep);
    renderTest();
  });
}
function onSpace(e) {
  if (e.code !== "Space" || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target.closest && e.target.closest("input, select, textarea, button, summary, a")) return;
  if (!sim || !latest) return;
  e.preventDefault();
  togglePlay();
}

// ------------------------------------------------------------------ controls
const inputs = {
  m: { range: $("mw"), num: $("mwNum"), digits: 0 },
  V: { range: $("va"), num: $("vaNum"), digits: 0 },
  Twi: { range: $("twi"), num: $("twiNum"), digits: 1 },
  Tai: { range: $("tai"), num: $("taiNum"), digits: 1 },
};
function applyInput(k, v) {
  const inp = inputs[k];
  if (!Number.isFinite(v)) { syncControls(); return; }
  v = Math.min(+inp.range.max, Math.max(+inp.range.min, v));
  delete pending[k];
  if (v !== state[k]) {
    cancelRun(`you changed the ${INPUT_INFO[k].name}`);
    state[k] = v;
    noteChange(k, v);
    if (!state.running && sim) snapshot();
  }
  syncControls();
}
function syncControls() {
  for (const [k, inp] of Object.entries(inputs)) {
    const isPending = pending[k] !== undefined;
    const shown = isPending ? pending[k] : state[k];
    if (!isPending) inp.range.value = state[k];
    if (document.activeElement !== inp.num) inp.num.value = (+shown).toFixed(inp.digits);
    inp.num.classList.toggle("pending", isPending);
  }
  for (const b of $("fanSpeeds").children) b.setAttribute("aria-checked", Math.abs(state.V - +b.dataset.v) < 0.5 ? "true" : "false");
  const sc = state.run && state.run.kind === "scenario" ? state.run.def.id : null;
  for (const b of $("presets").children) b.setAttribute("aria-pressed", sc === b.dataset.id ? "true" : "false");
  const hints = [];
  if (state.V > 0 && (state.V < 250 || state.V > 450)) hints.push("Air flow is outside the fitted 250–450 m³/h; the heat-transfer extension applies.");
  if (state.Twi < state.Tai) hints.push("Cooling: dry coil only, condensation isn't modelled.");
  if (latest && state.m > 0 && state.V > 0 && Number.isFinite(latest.Taoss) && (state.Twi - state.Tai) * (latest.Taoss - state.Twi) > 0.02 * (state.Twi - state.Tai) ** 2)
    hints.push("At steady state the air would leave beyond the water inlet temperature, which a real coil can't do: the tube → air UA is too high for this air flow.");
  $("rangeHint").textContent = hints.join(" ");
  if ($("nParcels").value !== String(state.N)) $("nParcels").value = String(state.N);
  if ($("ssCorr").checked !== state.ss) $("ssCorr").checked = state.ss;
}
function setSpeed(v) {
  state.speed = v;
  for (const b of $("speed").children) b.setAttribute("aria-checked", b.dataset.v === String(v) ? "true" : "false");
}
function setMain(N, ss) {
  if (N === state.N && ss === state.ss) return;
  cancelTest("you changed the model");
  state.N = N;
  state.ss = ss;
  sim.resample(N, ss);
  snapshot();
  syncControls();
}

// comparison model
function syncCompare() {
  const g = state.ghost;
  $("cmpKind").value = g.kind;
  const fam = g.kind === "parcels" ? "parcels" : "fvm";
  $("cmpNField").hidden = g.kind === "none";
  $("cmpSsField").hidden = g.kind !== "parcels";
  $("cmpNLabel").textContent = g.kind === "parcels" ? "Parcels" : "Cells";
  const sel = $("cmpN");
  if (sel.dataset.fam !== fam) {
    sel.dataset.fam = fam;
    sel.replaceChildren(...CMP_SIZES[fam].map((n) => { const o = document.createElement("option"); o.value = n; o.textContent = n; return o; }));
  }
  sel.value = String(g.n);
  $("cmpSs").checked = g.ss;
  $("cmpReadout").hidden = g.kind === "none";
}
function setGhost(kind, n, ss) {
  if (kind !== "none") {
    const sizes = CMP_SIZES[kind === "parcels" ? "parcels" : "fvm"];
    if (!sizes.includes(n)) n = kind === "parcels" ? 4 : 20;
  }
  state.ghost = { kind, n, ss };
  sim.set_ghost(kind, n, ss);
  for (const row of history) { row.gQ = NaN; row.gTwo = NaN; row.gTao = NaN; }
  snapshot();
  syncCompare();
}
const QUICK = [
  { label: "4 vs 40 parcels", main: [4, true], ghost: ["parcels", 40, true] },
  { label: "Correction on vs off", main: [4, true], ghost: ["parcels", 4, false] },
  { label: "4 parcels vs 4 cells", main: [4, true], ghost: ["fvm_vanleer", 4, false] },
  { label: "vs fine grid", main: null, ghost: ["fvm_vanleer", 200, false] },
];

// heat-transfer coefficients
const UA_LOG = { min: 10, max: 2000 };
const toLog = (v) => Math.round((1000 * Math.log(v / UA_LOG.min)) / Math.log(UA_LOG.max / UA_LOG.min));
const fromLog = (x) => UA_LOG.min * (UA_LOG.max / UA_LOG.min) ** (x / 1000);
const uaInputs = {
  wb_ref: { range: $("wbRef"), num: $("wbRefNum"), digits: 0, log: true },
  wb_exp: { range: $("wbExp"), num: $("wbExpNum"), digits: 2 },
  ba_ref: { range: $("baRef"), num: $("baRefNum"), digits: 0, log: true },
  ba_exp: { range: $("baExp"), num: $("baExpNum"), digits: 2 },
  natural: { range: $("nat"), num: $("natNum"), digits: 0 },
};
function uaIsPublished() {
  const a = state.ua, b = uaDefaults;
  return a.ba_mode === b.ba_mode && ["wb_ref", "wb_exp", "ba_ref", "ba_exp", "natural"].every((k) => Math.abs(a[k] - b[k]) < 1e-6 * Math.max(1, Math.abs(b[k])));
}
function applyUA(ua) {
  const u = state.ua = { ...ua };
  u.natural = sim.set_ua(u.wb_ref, u.wb_exp, u.ba_mode, u.ba_ref, u.ba_exp, u.natural);
  uaCurves = callSim("ua_curves");
  if (!state.running) snapshot();
  syncUA();
}
function setUAValue(k, v) {
  const inp = uaInputs[k];
  if (!Number.isFinite(v)) { syncUA(); return; }
  v = Math.min(+inp.num.max, Math.max(+inp.num.min, v));
  cancelTest("you changed the heat transfer");
  applyUA({ ...state.ua, [k]: v });
}
function syncUA() {
  if (!state.ua) return;
  for (const [k, inp] of Object.entries(uaInputs)) {
    const v = state.ua[k];
    if (document.activeElement !== inp.range) inp.range.value = inp.log ? toLog(v) : v;
    if (document.activeElement !== inp.num) inp.num.value = (+v).toFixed(inp.digits);
    inp.num.classList.remove("pending");
  }
  for (const b of $("baMode").children) b.setAttribute("aria-checked", b.dataset.v === state.ua.ba_mode ? "true" : "false");
  $("baExpSub").textContent = state.ua.ba_mode === "power" ? "whole curve" : "above 450 m³/h";
}
function bindUA() {
  for (const [k, inp] of Object.entries(uaInputs)) {
    const fromRange = () => (inp.log ? fromLog(+inp.range.value) : +inp.range.value);
    inp.range.addEventListener("input", () => {
      inp.num.value = fromRange().toFixed(inp.digits);
      inp.num.classList.add("pending");
    });
    inp.range.addEventListener("change", () => setUAValue(k, fromRange()));
    inp.num.addEventListener("change", () => setUAValue(k, parseFloat(inp.num.value)));
    inp.num.addEventListener("keydown", (e) => { if (e.key === "Enter") inp.num.blur(); });
  }
  for (const b of $("baMode").children) b.addEventListener("click", () => {
    if (b.dataset.v === state.ua.ba_mode) return;
    cancelTest("you changed the heat transfer");
    applyUA({ ...state.ua, ba_mode: b.dataset.v });
  });
  $("uaReset").addEventListener("click", () => {
    if (uaIsPublished()) return;
    cancelTest("you changed the heat transfer");
    applyUA({ ...uaDefaults });
  });
}
function updateUANow() {
  if (!latest || !state.ua) return;
  const d = latest;
  const overall = d.UAwb * d.UAba / (d.UAwb + d.UAba);
  const ntu = d.NTU < 0 ? "–" : d.NTU.toFixed(2);
  $("uaNow").textContent = `Now: water → tube ${Math.round(d.UAwb)} W/K, tube → air ${Math.round(d.UAba)} W/K, overall ${Math.round(overall)} W/K, NTU ${ntu}${uaIsPublished() ? "" : " · modified"}`;
}

function bindControls() {
  for (const [k, inp] of Object.entries(inputs)) {
    inp.range.addEventListener("input", () => {
      if (state.onRelease) { pending[k] = +inp.range.value; syncControls(); }
      else applyInput(k, +inp.range.value);
    });
    inp.range.addEventListener("change", () => applyInput(k, +inp.range.value));
    inp.num.addEventListener("change", () => applyInput(k, parseFloat(inp.num.value)));
    inp.num.addEventListener("keydown", (e) => { if (e.key === "Enter") inp.num.blur(); });
  }
  const fan = $("fanSpeeds");
  for (const [label, v] of FAN_SPEEDS) {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("role", "radio");
    b.dataset.v = v;
    b.textContent = label;
    b.title = `${v} m³/h`;
    b.addEventListener("click", () => applyInput("V", v));
    fan.appendChild(b);
  }
  $("onRelease").addEventListener("change", (e) => { state.onRelease = e.target.checked; });
  const sp = $("speed");
  for (const v of SPEEDS) {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("role", "radio");
    b.dataset.v = String(v);
    b.textContent = v === "max" ? "Max" : `${v}×`;
    b.title = v === "max" ? "As fast as your browser can compute" : `${v}× real time`;
    b.addEventListener("click", () => setSpeed(v));
    sp.appendChild(b);
  }
  setSpeed(state.speed);
  const pr = $("presets");
  for (const def of SCENARIOS) {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.id = def.id;
    b.textContent = def.label;
    b.title = def.text;
    b.addEventListener("click", () => loadScenario(def));
    pr.appendChild(b);
  }
  $("play").addEventListener("click", togglePlay);
  $("startBig").addEventListener("click", play);
  bindResetMenu();
  bindTest();
  document.addEventListener("keydown", onSpace);
  $("nParcels").addEventListener("change", (e) => setMain(+e.target.value, state.ss));
  $("ssCorr").addEventListener("change", (e) => setMain(state.N, e.target.checked));
  $("cmpKind").addEventListener("change", (e) => setGhost(e.target.value, state.ghost.n, state.ghost.ss));
  $("cmpN").addEventListener("change", (e) => setGhost(state.ghost.kind, +e.target.value, state.ghost.ss));
  $("cmpSs").addEventListener("change", (e) => setGhost(state.ghost.kind, state.ghost.n, e.target.checked));
  const quick = $("cmpQuick");
  for (const q of QUICK) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = q.label;
    b.addEventListener("click", () => {
      if (q.main) setMain(...q.main);
      setGhost(...q.ghost);
    });
    quick.appendChild(b);
  }
  $("csv").addEventListener("click", downloadCsv);
  bindUA();
  syncCompare();
  setEnabled(false);
}
function setEnabled(on) {
  for (const el of document.querySelectorAll(".controls button, .controls select, .controls input, .transport button")) el.disabled = !on;
}

// ------------------------------------------------------------------ readouts
function signed(v, f) {
  if (!Number.isFinite(v)) return "–";
  return `${v >= 0 ? "+" : "−"}${f(Math.abs(v))}`;
}
function updateTiles() {
  if (!latest) return;
  const d = latest;
  $("qVal").textContent = fmt.W(d.Q);
  $("qSub").textContent = state.V > 0 ? `steady state ${fmt.W(d.Qss)}` : `free convection · steady ${fmt.W(d.Qss)}`;
  $("twoVal").textContent = fmt.C(d.Two);
  if (state.m <= 0) $("twoSub").textContent = "no flow: water at the outlet end";
  else if (state.Twi < state.Tai) $("twoSub").textContent = `${fmt.K(d.Two - state.Twi)} above inlet`;
  else $("twoSub").textContent = `${fmt.K(state.Twi - d.Two)} below inlet`;
  $("taoVal").textContent = fmt.C(d.Tao);
  $("taoSub").textContent = state.V > 0 ? `${signed(d.Tao - state.Tai, fmt.K)} vs air in` : "no air flow";
  const transit = state.m > 0 ? meta.m_water / (state.m / 3600) : NaN;
  $("transitVal").textContent = state.m > 0 ? fmt.s(transit) : "–";
  $("transitSub").textContent = state.m > 0 ? `${d.N} parcels, ${fmt.s(transit / d.N)} each` : "valve closed";
  const ro = $("cmpReadout");
  if (ghostOn() && d.ghost) {
    const g = d.ghost;
    ro.textContent = `Comparison now: ${fmt.W(g.Q)} (${signed(g.Q - d.Q, (v) => `${Math.round(v)} W`)}), water out ${fmt.C(g.Two)} (${signed(g.Two - d.Two, fmt.K)})`;
  }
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
  const num = (v, n) => (Number.isFinite(v) ? v.toFixed(n) : "");
  const lines = ["time_s,water_flow_kgh,air_flow_m3h,water_in_C,air_in_C,heat_W,water_out_C,air_out_C,steady_heat_W,cmp_heat_W,cmp_water_out_C,cmp_air_out_C"];
  for (const d of history) lines.push([num(d.t, 2), d.m, d.V, d.Twi, d.Tai, num(d.Q, 2), num(d.Two, 3), num(d.Tao, 3), num(d.Qss, 2), num(d.gQ, 2), num(d.gTwo, 3), num(d.gTao, 3)].join(","));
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
      if (state.speed === "max") {
        const t0 = performance.now();
        do advance(testRunning() ? TEST_CHUNK_S : CHUNK_S); while (state.running && performance.now() - t0 < 12);
      } else advance(realDt * state.speed);
    }
    const devs = [Math.abs(state.Twi - state.Tai), ...latest.Tw.map((t) => Math.abs(t - state.Tai)), ...latest.Tb.map((t) => Math.abs(t - state.Tai))];
    updateScale(Math.max(...devs.filter(Number.isFinite)));
    if (frameNo % 6 === 0) {
      syncControls();
      syncTransport();
      updateTiles();
      updateUANow();
      if (testView && !testView.done && !testView.cancelled) renderTest();
    }
    const [t0, t1] = chartRange();
    chartQ.draw(history, t0, t1, markers);
    chartT.draw(history, t0, t1, markers);
    chartP.draw(latest);
    chartUw.draw(uaCurves, latest);
    chartUa.draw(uaCurves, latest);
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
      py.FS.mkdirTree(`${root}/${f.split("/").slice(0, -1).join("/")}`);
      py.FS.writeFile(`${root}/${f}`, await r.text());
    }));
    py.runPython(`import sys\nif "${root}" not in sys.path: sys.path.insert(0, "${root}")`);
    const mod = py.pyimport("fancoil_web");
    sim = mod.Sim(state.N, state.ss, state.Tai);
    meta = callSim("meta");
    uaDefaults = { ...meta.ua };
    state.ua = { ...uaDefaults };
    uaCurves = callSim("ua_curves");
    syncUA();
    snapshot();
    record(latest);
    $("overlay").hidden = true;
    setEnabled(true);
    setStatus("ready");
    syncTestFields(true);
    syncControls();
    syncCompare();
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
syncTransport();
requestAnimationFrame(frame);
boot();
