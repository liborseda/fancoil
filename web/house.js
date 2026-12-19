// Tepelný model domu: page logic. The computation runs in house_worker.js (house_engine.js, a JavaScript port of fancoil.building).
const $ = (id) => document.getElementById(id);
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif";
const LS = "fancoil.house.v1";

// ------------------------------------------------------------------ formatting
const nf = {};
function fmt(v, d = 1) {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  const k = String(d);
  nf[k] ??= new Intl.NumberFormat("cs-CZ", { minimumFractionDigits: d, maximumFractionDigits: d });
  return nf[k].format(v).replace("-", "−");
}
function fmtTime(t) {
  if (!Number.isFinite(t)) return "–";
  const h = Math.round(t);
  if (h < 48) return `${h} h`;
  const d = Math.floor(h / 24), r = h % 24;
  return `${h} h · ${d} d${r ? ` ${r} h` : ""}`;
}

const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
// surfaces a room can show: [key, label]
const QTY = [["air", "Vzduch"], ["floor", "Podlaha"], ["wall_out", "Zeď ven"], ["wall_temp", "Zeď k temperovanému"],
  ["wall_int", "Vnitřní zeď"], ["ceiling", "Strop"]];

// ------------------------------------------------------------------ theme and colours
const theme = {};
const toLin = (c) => { c /= 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
const fromLin = (c) => { c = Math.min(1, Math.max(0, c)); return Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055)); };
function hexToRgb(h) { h = h.trim().replace("#", ""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); }
function rgbToOklab([r, g, b]) {
  r = toLin(r); g = toLin(g); b = toLin(b);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}
function oklabToRgb([L, a, b]) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3, m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3, s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [fromLin(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s), fromLin(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s), fromLin(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s)];
}
function readTheme() {
  const cs = getComputedStyle(document.querySelector(".viz-root"));
  for (const k of ["surface-1", "page", "text-primary", "text-secondary", "grid", "axis", "series-1", "series-2", "series-3", "series-4", "series-5", "context", "accent"]) {
    theme[k] = cs.getPropertyValue(`--${k}`).trim() || "#888";
  }
  theme.scale = cs.getPropertyValue("--temp-scale").split(",").map((s) => rgbToOklab(hexToRgb(s)));
  theme.dark = rgbToOklab(hexToRgb(theme["surface-1"]))[0] < 0.5;
}
const TMID = 20, TSPAN = 10; // the colour scale: 10..30 degC, neutral at 20
function tempLab(T) {
  const f = Math.min(1, Math.max(0, (T - (TMID - TSPAN)) / (2 * TSPAN))) * (theme.scale.length - 1);
  const i = Math.min(theme.scale.length - 2, Math.floor(f)), u = f - i;
  const a = theme.scale[i], b = theme.scale[i + 1];
  return [0, 1, 2].map((k) => a[k] + (b[k] - a[k]) * u);
}
const tempColor = (T) => { const [r, g, b] = oklabToRgb(tempLab(T)); return `rgb(${r},${g},${b})`; };
const inkOn = (T) => (tempLab(T)[0] < 0.62 ? "#ffffff" : "#191919");

// ------------------------------------------------------------------ worker
const worker = new Worker(new URL("house_worker.js", import.meta.url), { type: "module" });
const pending = new Map();
let msgId = 0;
worker.onmessage = (e) => {
  const m = e.data;
  const p = pending.get(m.id);
  if (!p) return;
  pending.delete(m.id);
  if (m.ok) p.resolve(m.data === "null" ? null : JSON.parse(m.data)); else p.reject(new Error(m.error));
};
worker.onerror = (e) => {
  e.preventDefault();
  for (const p of pending.values()) p.reject(new Error("výpočet se nespustil (chyba ve skriptu výpočtu)"));
  pending.clear();
};
function call(cmd, ...args) {
  return new Promise((resolve, reject) => { const id = ++msgId; pending.set(id, { resolve, reject }); worker.postMessage({ id, cmd, args }); });
}

// ------------------------------------------------------------------ state
const S = {
  info: null, specText: null, params: {}, defaults: {}, flows: {}, scen: {}, result: null, circuits: null,
  zone: "living-kitchen", q: "air", idx: 0, busy: false, again: false, timer: null, playing: false,
  design: null, Te: -15, TintAll: 20, Tint: {},
};
const EXTRA_PARAMS = {
  strips: { value: 1, label: "Pokládka trubek", group: "Výpočet", options: [[1, "šnek (bifilární spirála)"], [3, "meandr (had), pomalejší"]],
    source: "šnek: deska místnosti stejně teplá; meandr: deska ve 3 pruzích za sebou, teplo sleduje vodu", certainty: "nejisté" },
  state_factor: { value: 1, label: "Jemnost vrstev", group: "Výpočet", options: [[0.5, "hrubá (rychlejší)"], [1, "standardní"], [2, "jemná (pomalejší)"]],
    source: "počet uzlů ve vrstvách; standardní se od jemné liší o setiny stupně", certainty: "" },
};
const IN_SCENARIO = new Set(["flow_lpm", "rad_flow_lpm", "heater_zone"]);
const SCEN_IDS = ["T_out", "T_out_amp", "T_init", "init", "t_on", "days", "T_supply", "ramp", "T_max", "rad_mode", "T_rad"];
const hasRads = () => (S.info.radiators || []).length > 0;
function syncRadFields() {
  $("radFields").hidden = !hasRads();
  $("radTRow").hidden = $("s_rad_mode").value !== "own";
}
const LOSS_NAMES = {
  ext_wall: "Obvodové zdi", party_wall: "Společná zeď se sousedem", roof: "Střecha", window: "Okna", door: "Vchodové dveře",
  ventilation: "Větrání a infiltrace", floor_ground: "Podlaha do zeminy", floor_cellar: "Podlaha do sklepa",
  thermal_bridge: "Tepelné mosty", rooms: "Do jinak teplých místností",
};
let SAVED = null; // what the page had before: from claude.hot (a republish) or localStorage

// only what differs from the house's defaults is kept, so that new defaults of the house come through
const changedParams = () => Object.fromEntries(Object.entries(S.params).filter(([k, v]) => JSON.stringify(v) !== JSON.stringify(S.defaults[k])));
const snapshot = () => (S.info ? { params: changedParams(), flows: S.flows, scen: readScenario(), zone: S.zone, q: S.q, Te: S.Te, TintAll: S.TintAll, Tint: S.Tint } : {});
function save() {
  try { localStorage.setItem(LS, JSON.stringify(snapshot())); } catch { /* private mode */ }
}
function loadSaved() {
  if (SAVED) return SAVED;
  try { return JSON.parse(localStorage.getItem(LS) || "null"); } catch { return null; }
}

// a number field that is empty or outside its min..max is marked invalid; runs wait until it is fixed
const badNumber = (inp) => inp.value === "" || inp.validity.badInput || inp.validity.rangeUnderflow || inp.validity.rangeOverflow;
document.addEventListener("input", (e) => {
  const t = e.target;
  if (t.type !== "number") return;
  if (!badNumber(t)) { t.removeAttribute("aria-invalid"); return; }
  t.setAttribute("aria-invalid", "true");
  setStatus("error", `Neplatná hodnota: ${fieldName(t)}`);
}, true); // capture: before the field's own handler reads it
const fieldName = (inp) => {
  const name = (inp.labels?.[0]?.firstChild?.textContent || inp.getAttribute("aria-label") || inp.id).trim();
  return inp.min !== "" || inp.max !== "" ? `${name} (${inp.min || "…"} až ${inp.max || "…"})` : name;
};

// ------------------------------------------------------------------ building the controls
function numField(id, label, value, unit, step, opts = {}) {
  const row = document.createElement("div");
  row.className = "frow";
  const l = document.createElement("label");
  l.htmlFor = id;
  l.textContent = label;
  if (opts.sub) { const s = document.createElement("span"); s.className = "sub"; s.textContent = opts.sub; l.append(s); }
  const wrap = document.createElement("span");
  wrap.className = "num";
  const inp = document.createElement("input");
  Object.assign(inp, { type: "number", id, step: String(step ?? "any"), value: String(value) });
  if (opts.min !== undefined) inp.min = String(opts.min);
  if (opts.max !== undefined) inp.max = String(opts.max);
  const u = document.createElement("span");
  u.className = "unit";
  u.textContent = unit || "";
  wrap.append(inp, u);
  row.append(l, wrap);
  return { row, inp };
}
function selectField(id, label, options, value) {
  const row = document.createElement("div");
  row.className = "frow";
  const l = document.createElement("label");
  l.htmlFor = id;
  l.textContent = label;
  const sel = document.createElement("select");
  sel.id = id;
  for (const [v, t] of options) { const o = document.createElement("option"); o.value = String(v); o.textContent = t; sel.append(o); }
  sel.value = String(value);
  row.append(l, sel);
  return { row, sel };
}
const zoneOptions = () => S.info.zones.map((z) => [z.id, `${z.num} ${z.label.replace(/\s*\(\d+\)$/, "")}`]);
const roundTo = (v, step) => { const d = Math.max(0, -Math.floor(Math.log10(step || 1) + 1e-9)); return Number(v.toFixed(Math.min(6, d + 1))); };

function buildScenario(saved) {
  const bf = $("boundaryFields");
  bf.replaceChildren();
  if (S.info.boundaries.some((b) => b.id !== "outdoor")) {
    bf.append(Object.assign(document.createElement("div"), { className: "fhead", textContent: "Temperované prostory (stálá teplota)" }));
  }
  for (const b of S.info.boundaries) {
    if (b.id === "outdoor") continue;
    const { row, inp } = numField(`b_${b.id}`, b.label, saved?.T?.[b.id] ?? b.default, "°C", 1);
    inp.addEventListener("input", changed);
    bf.append(row);
  }
  const gf = $("gainFields");
  gf.replaceChildren();
  for (const g of S.info.gains) {
    const { row, inp } = numField(`g_${g.id}`, g.label, (saved?.gains?.[g.id] ?? 0) / 1000, "kW", 0.5, { min: 0 });
    inp.addEventListener("input", changed);
    gf.append(row);
    if (typeof g.zone === "string" && g.zone.startsWith("$")) {
      const key = g.zone.slice(1);
      const { row: r2, sel } = selectField(`p_${key}`, "v místnosti", zoneOptions(), S.params[key]);
      sel.addEventListener("change", () => { S.params[key] = sel.value; paramsChanged(); });
      gf.append(r2);
    } else {
      const z = S.info.zones.find((zz) => zz.id === g.zone);
      if (z) row.querySelector("label").append(Object.assign(document.createElement("span"), { className: "sub", textContent: `${z.num} ${z.label.replace(/\s*\(\d+\)$/, "")}` }));
    }
  }
  for (const k of SCEN_IDS) {
    const el = $(`s_${k}`);
    if (saved?.[k] !== undefined && saved[k] !== null) el.value = saved[k];
    else el.value = el.tagName === "SELECT" ? (el.querySelector("option[selected]") || el.options[0]).value : el.defaultValue;
    el.removeAttribute("aria-invalid");
  }
  $("p_flow_lpm").value = S.params.flow_lpm;
  $("p_rad_flow_lpm").value = S.params.rad_flow_lpm ?? 0.5;
  syncRadFields();
}

function buildParams() {
  const root = $("paramGroups");
  root.replaceChildren();
  const all = { ...S.info.params, ...EXTRA_PARAMS };
  const groups = new Map();
  for (const [k, p] of Object.entries(all)) {
    if (p.hidden || IN_SCENARIO.has(k)) continue;
    if (!groups.has(p.group)) groups.set(p.group, []);
    groups.get(p.group).push([k, p]);
  }
  let first = true;
  for (const [g, items] of groups) {
    const det = document.createElement("details");
    det.className = "pgroup";
    if (first) det.open = true;
    first = false;
    const sum = document.createElement("summary");
    sum.textContent = g || "Ostatní";
    det.append(sum);
    for (const [k, p] of items) {
      const box = document.createElement("div");
      box.className = "prow";
      let row;
      if (p.options) {
        const r = selectField(`p_${k}`, p.label, p.options, S.params[k]);
        r.sel.addEventListener("change", () => { const v = r.sel.value; S.params[k] = typeof p.value === "number" ? parseFloat(v) : v; markChanged(box, k); paramsChanged(); });
        row = r.row;
      } else if (typeof p.value === "boolean") {
        row = document.createElement("div");
        row.className = "frow";
        const l = document.createElement("label");
        l.htmlFor = `p_${k}`;
        l.textContent = p.label;
        const cb = Object.assign(document.createElement("input"), { type: "checkbox", id: `p_${k}`, checked: !!S.params[k] });
        cb.addEventListener("change", () => {
          if (k === "doors_open") { setAllDoors(cb.checked); markChanged(box, k); return; }
          S.params[k] = cb.checked; markChanged(box, k); paramsChanged();
        });
        row.append(l, cb);
      } else if (typeof p.value === "number") {
        const sc = p.scale || 1;
        const r = numField(`p_${k}`, p.label, roundTo(S.params[k] * sc, p.step || 0.01), p.unit, p.step ?? "any", { min: p.min, max: p.max });
        r.inp.addEventListener("input", () => {
          if (r.inp.hasAttribute("aria-invalid")) return;
          S.params[k] = parseFloat(r.inp.value) / sc; markChanged(box, k); paramsChanged();
        });
        row = r.row;
      } else continue;
      box.append(row);
      if (p.source || p.certainty) {
        const src = document.createElement("div");
        src.className = "src";
        if (p.certainty) src.append(Object.assign(document.createElement("span"), { className: `badge b-${p.certainty.replace("é", "e")}`, textContent: p.certainty }));
        src.append(document.createTextNode(p.source || ""));
        box.append(src);
      }
      markChanged(box, k);
      det.append(box);
    }
    root.append(det);
  }
}
function markChanged(box, k) { box.classList.toggle("changed", JSON.stringify(S.params[k]) !== JSON.stringify(S.defaults[k])); }

function readScenario() {
  const v = (id) => parseFloat($(`s_${id}`).value);
  const T = { outdoor: v("T_out") };
  for (const b of S.info.boundaries) if (b.id !== "outdoor") T[b.id] = parseFloat($(`b_${b.id}`).value);
  const gains = {};
  for (const g of S.info.gains) gains[g.id] = 1000 * (parseFloat($(`g_${g.id}`).value) || 0);
  const s = { T, gains, init: $("s_init").value, rad_mode: $("s_rad_mode").value };
  for (const k of ["T_out_amp", "T_init", "t_on", "days", "T_supply", "ramp", "T_max", "T_rad"]) s[k] = v(k);
  s.T_out = T.outdoor;
  s.days = Math.min(28, Math.max(0.25, s.days || 1));
  if (!(s.T_max >= s.T_supply)) s.T_max = s.T_supply;
  if (!Number.isFinite(s.T_out_amp)) s.T_out_amp = 0;
  if (!Number.isFinite(s.ramp)) s.ramp = 0;
  if (!Number.isFinite(s.t_on)) s.t_on = 0;
  return s;
}
const paramsForRun = () => ({ ...S.params, flows: { ...S.flows } });

// ------------------------------------------------------------------ running
function setStatus(state, text) {
  const st = $("status");
  st.dataset.state = state;
  st.querySelector("span").textContent = text;
}
function changed() { save(); refreshDesign(); schedule(); }
async function paramsChanged() {
  save();
  try { S.circuits = await call("circuits", JSON.stringify(paramsForRun())); renderCircuits(); } catch (e) { console.error(e); }
  refreshDesign();
  schedule();
}
async function refreshDesign() {
  const T = {};
  for (const b of S.info.boundaries) if (b.id !== "outdoor") T[b.id] = parseFloat($(`b_${b.id}`).value);
  const T_int = Object.fromEntries(S.info.zones.map((z) => [z.id, S.Tint[z.id] ?? S.TintAll]));
  if (Object.values(T).some((v) => !Number.isFinite(v))) return;
  try {
    S.design = await call("design", JSON.stringify(paramsForRun()), JSON.stringify({ T_e: S.Te, T_int, T }));
    renderDesign();
    if (S.result) renderTiles();
  } catch (e) { console.error(e); }
}
function schedule() {
  clearTimeout(S.timer);
  setStatus("busy", "Změna, počítám za chvíli…");
  S.timer = setTimeout(run, 700);
}
async function run() {
  clearTimeout(S.timer);
  if (S.busy) { S.again = true; return; }
  const bad = [...document.querySelectorAll("main input[aria-invalid]")].find((el) => !el.closest("[hidden]"));
  if (bad) { setStatus("error", `Neplatná hodnota: ${fieldName(bad)}`); return; }
  S.busy = true;
  $("runBtn").disabled = true;
  setStatus("busy", "Počítám…");
  const t0 = performance.now();
  try {
    const scen = readScenario();
    const prevT = S.result ? S.result.t_h[S.idx] : null;
    const atEnd = !S.result || S.idx === S.result.t_h.length - 1;
    const res = await call("run", JSON.stringify(paramsForRun()), JSON.stringify(scen));
    S.result = res;
    S.scenUsed = scen;
    const n = res.t_h.length;
    let idx = n - 1;
    if (!atEnd && prevT !== null) { idx = res.t_h.findIndex((t) => t >= prevT); if (idx < 0) idx = n - 1; }
    S.idx = idx;
    $("timeSlider").max = String(n - 1);
    $("timeSlider").value = String(idx);
    renderAll();
    const s = (performance.now() - t0) / 1000;
    setStatus("ok", `Hotovo za ${fmt(s, 1)} s · ${res.states} teplot v modelu`);
  } catch (e) {
    console.error(e);
    setStatus("error", `Chyba: ${e.message.split("\n").slice(-2).join(" ")}`);
  } finally {
    S.busy = false;
    $("runBtn").disabled = false;
    if (S.again) { S.again = false; run(); }
  }
}

// ------------------------------------------------------------------ plans
function zoneValue(z, q, i) {
  const s = S.result?.zones?.[z]?.[q];
  return s ? s[i] : null;
}
function buildPlans() {
  const plan = S.info.plan || {};
  const ns = "http://www.w3.org/2000/svg";
  const M = 0.35;
  const doorById = Object.fromEntries(S.info.openings.map((o) => [o.id, o]));
  for (const level of ["ground", "upper"]) {
    const svg = $(`plan_${level}`);
    svg.replaceChildren();
    const zs = S.info.zones.filter((zz) => zz.level === level);
    let [x0, y0, x1, y1] = plan.extent?.[level] || [Infinity, Infinity, -Infinity, -Infinity];
    if (!plan.extent?.[level]) for (const z of zs) for (const b of z.plan) { x0 = Math.min(x0, b[0]); y0 = Math.min(y0, b[1]); x1 = Math.max(x1, b[2]); y1 = Math.max(y1, b[3]); }
    const W = x1 - x0, H = y1 - y0;
    svg.setAttribute("viewBox", `${-M} ${-M} ${W + 2 * M} ${H + 2 * M}`);
    const X = (x) => (plan.flip_x ? x1 - x : x - x0), Y = (y) => y1 - y; // y up
    const el = (tag, attrs, cls) => {
      const e = document.createElementNS(ns, tag);
      for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
      if (cls) e.setAttribute("class", cls);
      return e;
    };
    const rect = (b, cls, pad = 0) => el("rect", {
      x: Math.min(X(b[0]), X(b[2])) - pad, y: Y(b[3]) - pad, width: b[2] - b[0] + 2 * pad, height: b[3] - b[1] + 2 * pad }, cls);
    for (const z of zs) {
      for (const b of z.plan) {
        const r = rect(b, "room");
        r.dataset.zone = z.id;
        r.addEventListener("click", () => selectZone(z.id));
        r.addEventListener("pointermove", (e) => planTip(e, z.id));
        r.addEventListener("pointerleave", () => { $("planTip").hidden = true; });
        svg.append(r);
      }
    }
    const doors = [];
    for (const w of plan[level] || []) {
      const b = w.box;
      if (w.open === "window" || (w.open === "door" && w.ext)) svg.append(rect(b, "win"));
      else if (w.open === "door" && w.door && doorById[w.door]) doors.push(w);
      else if (w.open === "door") continue; // a doorway we know nothing about: leave the gap
      else svg.append(rect(b, w.ext ? "wall ext" : "wall"));
    }
    for (const w of doors) { // a door: a leaf across the gap when closed; a larger target to click
      const b = w.box, o = doorById[w.door];
      const g = el("g", { tabindex: "0", role: "button" }, "door");
      g.dataset.door = o.id;
      const along = b[2] - b[0] > b[3] - b[1]; // the gap runs along x
      const t = 0.06;
      const leaf = along
        ? [b[0], (b[1] + b[3]) / 2 - t / 2, b[2], (b[1] + b[3]) / 2 + t / 2]
        : [(b[0] + b[2]) / 2 - t / 2, b[1], (b[0] + b[2]) / 2 + t / 2, b[3]];
      g.append(rect(b, "door-gap"), rect(leaf, "door-leaf"), rect(b, "door-hit", 0.18));
      const toggle = () => toggleDoor(o.id);
      g.addEventListener("click", toggle);
      g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } });
      g.addEventListener("pointermove", (e) => doorTip(e, o));
      g.addEventListener("pointerleave", () => { $("planTip").hidden = true; });
      svg.append(g);
    }
    for (const z of zs) {
      const big = z.plan.reduce((a, b) => ((b[2] - b[0]) * (b[3] - b[1]) > (a[2] - a[0]) * (a[3] - a[1]) ? b : a));
      const cx = (X(big[0]) + X(big[2])) / 2, cy = Y((big[1] + big[3]) / 2);
      const small = Math.min(big[2] - big[0], big[3] - big[1]) < 1.0;
      const t1 = el("text", { x: cx, y: cy - (small ? 0.02 : 0.08) }, "lbl-num");
      t1.textContent = z.num;
      const t2 = el("text", { x: cx, y: cy + 0.3 }, "lbl-val");
      t2.dataset.zone = z.id;
      t1.dataset.zone = z.id;
      svg.append(t1, t2);
    }
    const lab = plan.labels || {};
    if (lab.top) { const c = el("text", { x: W / 2, y: -0.08 }, "compass"); c.textContent = lab.top; svg.append(c); }
    if (lab.bottom) { const c = el("text", { x: W / 2, y: H + 0.3 }, "compass"); c.textContent = lab.bottom; svg.append(c); }
  }
  $("planCaption").textContent = `${plan.caption ? `${plan.caption} ` : ""}Klepni na místnost: grafy níže ukážou ji. Klepnutím na dveře je otevřeš nebo zavřeš.`;
}
const doorIsOpen = (o) => o.always_open || (S.params.doors?.[o.id] ?? S.params.doors_open);
function toggleDoor(id) {
  const o = S.info.openings.find((d) => d.id === id);
  S.params.doors = { ...(S.params.doors || {}), [id]: !doorIsOpen(o) };
  renderDoors();
  paramsChanged();
}
function setAllDoors(open) {
  S.params.doors_open = open;
  S.params.doors = {};
  const cb = $("p_doors_open");
  if (cb) cb.checked = open;
  renderDoors();
  paramsChanged();
}
function renderDoors() {
  const doors = S.info.openings.filter((o) => !o.always_open);
  for (const g of document.querySelectorAll(".plan svg .door")) {
    const o = S.info.openings.find((d) => d.id === g.dataset.door);
    const open = doorIsOpen(o);
    g.classList.toggle("closed", !open);
    g.setAttribute("aria-label", `Dveře ${o.label}: ${open ? "otevřené, klepnutím zavřít" : "zavřené, klepnutím otevřít"}`);
    g.setAttribute("aria-pressed", String(!open));
  }
  const nOpen = doors.filter(doorIsOpen).length;
  $("doorCount").textContent = `Dveře: ${nOpen} otevřených, ${doors.length - nOpen} zavřených`;
}
function doorTip(e, o) {
  const tip = $("planTip");
  tip.innerHTML = `<div class="tt-time"><b>Dveře ${esc(o.label)}</b></div><div>${doorIsOpen(o) ? "otevřené · klepnutím zavřít" : "zavřené · klepnutím otevřít"}</div>`;
  placeTip(tip, e);
}
function placeTip(tip, e) {
  tip.hidden = false;
  const card = tip.parentElement.getBoundingClientRect();
  let x = e.clientX - card.left + 14;
  const y = e.clientY - card.top + 14;
  if (x + 230 > card.width) x = e.clientX - card.left - 240;
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}
function renderPlans() {
  const i = S.idx;
  renderDoors();
  for (const el of document.querySelectorAll(".plan svg .room")) {
    const v = zoneValue(el.dataset.zone, S.q, i);
    el.style.fill = v === null ? theme.grid : tempColor(v);
    el.classList.toggle("sel", el.dataset.zone === S.zone);
  }
  for (const el of document.querySelectorAll(".plan svg text[data-zone]")) {
    const v = zoneValue(el.dataset.zone, S.q, i);
    el.style.fill = v === null ? theme["text-secondary"] : inkOn(v);
    if (el.classList.contains("lbl-val")) el.textContent = v === null ? "–" : `${fmt(v, 1)}°`;
  }
}
function planTip(e, z) {
  const tip = $("planTip");
  const zone = S.info.zones.find((zz) => zz.id === z);
  const i = S.idx;
  const rows = QTY.filter(([k]) => zoneValue(z, k, i) !== null)
    .map(([k, t]) => `<div class="tt-row tt-plain"><span>${t}</span><b>${fmt(zoneValue(z, k, i), 1)} °C</b></div>`).join("");
  tip.innerHTML = `<div class="tt-time"><b>${esc(zone.label)}</b> · ${fmtTime(S.result?.t_h[i])}</div>${rows}`;
  placeTip(tip, e);
}
function drawScale() {
  const cv = $("scale");
  const dpr = window.devicePixelRatio || 1;
  cv.width = 260 * dpr; cv.height = 12 * dpr;
  const ctx = cv.getContext("2d");
  for (let x = 0; x < cv.width; x++) { ctx.fillStyle = tempColor(TMID - TSPAN + (2 * TSPAN * x) / (cv.width - 1)); ctx.fillRect(x, 0, 1, cv.height); }
  const ticks = $("scaleTicks");
  ticks.replaceChildren();
  for (let T = TMID - TSPAN; T <= TMID + TSPAN; T += 5) {
    const s = document.createElement("span");
    s.style.left = `${((T - TMID + TSPAN) / (2 * TSPAN)) * 100}%`;
    s.textContent = T === TMID - TSPAN ? `≤${T}` : T === TMID + TSPAN ? `≥${T}` : String(T);
    ticks.append(s);
  }
}

// ------------------------------------------------------------------ line charts
function niceStep(range, target) {
  const raw = range / Math.max(1, target), p = 10 ** Math.floor(Math.log10(raw)), m = raw / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p;
}
class LineChart {
  constructor(canvas, unit, digits) {
    this.cv = canvas; this.unit = unit; this.digits = digits; this.series = []; this.t = []; this.hoverI = null;
    this.wrap = canvas.parentElement;
    this.tip = document.createElement("div");
    this.tip.className = "tooltip";
    this.tip.hidden = true;
    this.wrap.append(this.tip);
    canvas.addEventListener("pointermove", (e) => this.onMove(e));
    canvas.addEventListener("pointerleave", () => { this.hoverI = null; this.tip.hidden = true; this.draw(); });
    canvas.addEventListener("click", (e) => { const i = this.indexAt(e); if (i !== null) setIdx(i); });
    new ResizeObserver(() => this.draw()).observe(canvas);
  }
  set(t, series, marks = []) { this.t = t; this.series = series; this.marks = marks; this.draw(); }
  geom() {
    const r = this.cv.getBoundingClientRect();
    return { w: r.width, h: r.height, l: 44, r: 118, t: 10, b: 26 };
  }
  domain() {
    let lo = Infinity, hi = -Infinity;
    for (const s of this.series) for (const v of s.values) if (v !== null && Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    if (!Number.isFinite(lo)) { lo = 0; hi = 1; }
    if (this.zero) lo = Math.min(0, lo);
    if (hi - lo < 2) { const m = (hi + lo) / 2; lo = m - 1; hi = m + 1; }
    const st = niceStep(hi - lo, 5);
    return [Math.floor(lo / st) * st, Math.ceil(hi / st) * st, st];
  }
  indexAt(e) {
    if (!this.t.length) return null;
    const g = this.geom(), r = this.cv.getBoundingClientRect();
    const x = e.clientX - r.left;
    const t0 = this.t[0], t1 = this.t[this.t.length - 1];
    const tt = t0 + ((x - g.l) / (g.w - g.l - g.r)) * (t1 - t0);
    let best = 0;
    for (let i = 0; i < this.t.length; i++) if (Math.abs(this.t[i] - tt) < Math.abs(this.t[best] - tt)) best = i;
    return best;
  }
  onMove(e) {
    const i = this.indexAt(e);
    if (i === null) return;
    this.hoverI = i;
    this.draw();
    const rows = this.series.map((s) => `<div class="tt-row"><i class="${s.dash ? "dash" : ""}" style="border-color:${s.color}"></i><span>${esc(s.label)}</span><b>${fmt(s.values[i], this.digits)} ${this.unit}</b></div>`).join("");
    this.tip.innerHTML = `<div class="tt-time">${fmtTime(this.t[i])}</div>${rows}`;
    this.tip.hidden = false;
    const g = this.geom(), x = g.l + ((this.t[i] - this.t[0]) / (this.t[this.t.length - 1] - this.t[0])) * (g.w - g.l - g.r);
    this.tip.style.left = `${x + 14 + 200 > g.w ? x - 214 : x + 14}px`;
  }
  draw() {
    const cv = this.cv, g = this.geom(), dpr = window.devicePixelRatio || 1;
    if (!g.w) return;
    cv.width = Math.round(g.w * dpr); cv.height = Math.round(g.h * dpr);
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, g.w, g.h);
    if (!this.t.length) return;
    const [lo, hi, st] = this.domain();
    const t0 = this.t[0], t1 = this.t[this.t.length - 1] || 1;
    const X = (t) => g.l + ((t - t0) / (t1 - t0 || 1)) * (g.w - g.l - g.r);
    const Y = (v) => g.t + (1 - (v - lo) / (hi - lo)) * (g.h - g.t - g.b);
    ctx.font = `12px ${FONT}`;
    ctx.fillStyle = theme["text-secondary"];
    ctx.strokeStyle = theme.grid;
    ctx.lineWidth = 1;
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (let v = lo; v <= hi + 1e-9; v += st) {
      const y = Math.round(Y(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(g.l, y); ctx.lineTo(g.w - g.r, y); ctx.stroke();
      ctx.fillText(fmt(v, st < 1 ? 1 : 0), g.l - 6, y);
    }
    ctx.textAlign = "left"; ctx.textBaseline = "top";
    ctx.fillText(this.unit, 2, 0);
    // time ticks
    const span = t1 - t0;
    const steps = [1, 2, 3, 6, 12, 24, 48, 72, 168];
    const ts = steps.find((s) => span / s <= 9) || 168;
    ctx.textAlign = "center";
    ctx.strokeStyle = theme.axis;
    ctx.beginPath(); ctx.moveTo(g.l, g.h - g.b + 0.5); ctx.lineTo(g.w - g.r, g.h - g.b + 0.5); ctx.stroke();
    for (let t = Math.ceil(t0 / ts) * ts; t <= t1 + 1e-9; t += ts) {
      const x = Math.round(X(t)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, g.h - g.b); ctx.lineTo(x, g.h - g.b + 4); ctx.stroke();
      ctx.fillText(ts >= 24 ? `${t / 24} d` : `${t} h`, x, g.h - g.b + 7);
    }
    for (const m of this.marks || []) {
      const x = Math.round(X(m.t)) + 0.5;
      ctx.save(); ctx.strokeStyle = theme["text-secondary"]; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(x, g.t); ctx.lineTo(x, g.h - g.b); ctx.stroke(); ctx.restore();
      ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.fillStyle = theme["text-secondary"];
      ctx.fillText(m.label, x + 4, g.t);
    }
    // series
    const ends = [];
    for (const s of this.series) {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 2;
      ctx.setLineDash(s.dash ? [5, 4] : []);
      ctx.lineJoin = "round";
      ctx.beginPath();
      let pen = false, last = null;
      for (let i = 0; i < this.t.length; i++) {
        const v = s.values[i];
        if (v === null || !Number.isFinite(v)) { pen = false; continue; }
        const x = X(this.t[i]), y = Y(v);
        if (pen) ctx.lineTo(x, y); else ctx.moveTo(x, y);
        pen = true; last = [x, y];
      }
      ctx.stroke();
      if (last) ends.push({ y: last[1], x: last[0], s });
    }
    ctx.setLineDash([]);
    // direct labels at the right end, pushed apart
    ends.sort((a, b) => a.y - b.y);
    for (let k = 1; k < ends.length; k++) if (ends[k].y - ends[k - 1].y < 15) ends[k].y = ends[k - 1].y + 15;
    ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.font = `12px ${FONT}`;
    for (const e of ends) { ctx.fillStyle = theme["text-primary"]; ctx.fillText(e.s.short || e.s.label, e.x + 8, e.y); }
    // cursor (time slider) and hover crosshair
    const cur = (i, color, w) => {
      const x = Math.round(X(this.t[i])) + 0.5;
      ctx.strokeStyle = color; ctx.lineWidth = w;
      ctx.beginPath(); ctx.moveTo(x, g.t); ctx.lineTo(x, g.h - g.b); ctx.stroke();
      return x;
    };
    if (S.idx < this.t.length) cur(S.idx, theme["text-secondary"], 1);
    if (this.hoverI !== null) {
      const x = cur(this.hoverI, theme.axis, 1);
      for (const s of this.series) {
        const v = s.values[this.hoverI];
        if (v === null || !Number.isFinite(v)) continue;
        ctx.fillStyle = s.color; ctx.strokeStyle = theme["surface-1"]; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(x, Y(v), 4, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      }
    }
  }
}
let chartT, chartQ;
function legend(el, series) {
  el.replaceChildren(...series.map((s) => {
    const sp = document.createElement("span");
    const i = document.createElement("i");
    if (s.dash) i.className = "dash";
    i.style.borderColor = s.color;
    sp.append(i, document.createTextNode(s.label));
    return sp;
  }));
}
function renderCharts() {
  const r = S.result;
  if (!r) return;
  const z = r.zones[S.zone];
  const zone = S.info.zones.find((zz) => zz.id === S.zone);
  $("roomTitle").textContent = zone.label;
  const marks = S.scenUsed?.t_on > 0 && S.scenUsed.t_on < r.t_h[r.t_h.length - 1] ? [{ t: S.scenUsed.t_on, label: "start topení" }] : [];
  const sT = [
    { label: "Vzduch", values: z.air, color: theme["series-1"] },
    z.floor && { label: "Povrch podlahy", short: "Podlaha", values: z.floor, color: theme["series-2"] },
    z.wall_out && { label: "Povrch zdi ven", short: "Zeď ven", values: z.wall_out, color: theme["series-3"] },
    z.wall_temp && { label: `Povrch zdi: ${tempWallLabel().toLowerCase()}`, short: tempWallShort(), values: z.wall_temp, color: theme["series-4"] },
    z.wall_int && { label: "Povrch vnitřních zdí", short: "Vnitřní zeď", values: z.wall_int, color: theme["series-5"] },
    { label: "Venku", values: r.T_out, color: theme.context, dash: true, width: 1.5 },
  ].filter(Boolean);
  legend($("legendT"), sT);
  chartT.set(r.t_h, sT, marks);
  const kW = (a) => a.map((v) => (v === null ? null : v / 1000));
  const gainsW = Object.values(S.scenUsed?.gains || {}).reduce((a, b) => a + b, 0);
  const sQ = [
    { label: "Výkon podlahovky", short: "Podlahovka", values: kW(r.Q_floor), color: theme["series-1"] },
    { label: "Tepelná ztráta domu", short: "Ztráta", values: kW(r.Q_loss), color: theme["series-2"] },
    hasRads() && { label: "Výkon radiátorů", short: "Radiátory", values: kW(r.Q_rad), color: theme["series-4"] },
    gainsW > 0 && { label: "Kamna a přímotop", short: "Kamna…", values: r.t_h.map(() => gainsW / 1000), color: theme["series-3"] },
  ].filter(Boolean);
  legend($("legendQ"), sQ);
  chartQ.zero = true;
  chartQ.set(r.t_h, sQ, marks);
}

// ------------------------------------------------------------------ tables, tiles
function renderTiles() {
  const r = S.result, i = S.idx;
  const zs = S.info.zones;
  let a = 0, s = 0, lo = [Infinity, ""], hi = [-Infinity, ""];
  for (const z of zs) {
    const v = r.zones[z.id].air[i];
    a += z.floor_area; s += z.floor_area * v;
    if (v < lo[0]) lo = [v, z.num];
    if (v > hi[0]) hi = [v, z.num];
  }
  $("tileT_label").textContent = "Vzduch, průměr domu";
  $("tileT").textContent = `${fmt(s / a, 1)} °C`;
  $("tileT_sub").textContent = `${fmt(lo[0], 1)} °C v ${lo[1]} až ${fmt(hi[0], 1)} °C v ${hi[1]}`;
  const rads = hasRads();
  const qOf = (k) => r.Q_floor[k] + (rads ? r.Q_rad[k] : 0);
  $("tileQ_label").textContent = rads ? "Výkon podlahovky a radiátorů" : "Výkon podlahovky";
  $("tileQ").textContent = `${fmt(qOf(i) / 1000, 1)} kW`;
  const rets = Object.values(r.circuits).map((c) => c.T_return[i]).filter((v) => v !== null);
  const radW = rads && r.heating[i] ? `, radiátory ${fmt(r.Q_rad[i], 0)} W` : "";
  $("tileQ_sub").textContent = r.heating[i] ? `voda ${fmt(r.T_supply[i], 0)} °C, zpátečky ${fmt(Math.min(...rets), 1)}–${fmt(Math.max(...rets), 1)} °C${radW}` : "topení ještě neběží";
  let e = 0;
  for (let k = 1; k <= i; k++) e += 0.5 * (qOf(k) + qOf(k - 1)) * (r.t_h[k] - r.t_h[k - 1]);
  $("tileE").textContent = `${fmt(e / 1000, 0)} kWh`;
  const gW = Object.values(S.scenUsed?.gains || {}).reduce((x, y) => x + y, 0);
  $("tileE_sub").textContent = gW > 0 ? `+ ${fmt((gW * r.t_h[i]) / 1000, 0)} kWh z kamen a přímotopu` : `za ${fmtTime(r.t_h[i])}`;
  if (S.design) {
    const t = designTotals();
    $("tileL_label").textContent = `Tepelná ztráta při ${fmt(S.Te, 0)} °C`;
    $("tileL").textContent = `${fmt(t.total / 1000, 1)} kW`;
    $("tileL_sub").textContent = `prostup ${fmt(t.trans / 1000, 1)} kW, větrání ${fmt(t.vent / 1000, 1)} kW`;
  }
  $("timeLabel").textContent = fmtTime(r.t_h[i]);
}
function renderRooms() {
  const r = S.result, i = S.idx, tb = $("roomsTable");
  if (!r) return;
  $("roomsWhen").textContent = `v čase ${fmtTime(r.t_h[i])}`;
  const h = `<thead><tr><th></th><th class="grp" colspan="5">Teď</th><th class="grp" colspan="2">Ustáleně</th></tr>
    <tr><th>Místnost</th><th>Vzduch</th><th>Podlaha</th><th>Zeď ven</th><th>${esc(tempWallShort())}</th><th>Vnitřní zeď</th><th>Vzduch</th><th>Podlaha</th></tr></thead>`;
  let rows = "";
  for (const z of S.info.zones) {
    const d = r.zones[z.id], ss = r.steady.zones[z.id] || {};
    rows += `<tr data-zone="${esc(z.id)}" class="${z.id === S.zone ? "sel" : ""}"><td>${esc(z.label)}</td>
      <td>${fmt(d.air[i], 1)}</td><td>${fmt(d.floor?.[i], 1)}</td><td>${fmt(d.wall_out?.[i], 1)}</td><td>${fmt(d.wall_temp?.[i], 1)}</td><td>${fmt(d.wall_int?.[i], 1)}</td>
      <td class="muted">${fmt(ss.air, 1)}</td><td class="muted">${fmt(ss.floor, 1)}</td></tr>`;
  }
  tb.innerHTML = `${h}<tbody>${rows}</tbody>`;
  for (const tr of tb.querySelectorAll("tr[data-zone]")) tr.addEventListener("click", () => selectZone(tr.dataset.zone));
}
function renderCircuits() {
  const tb = $("circTable");
  if (!S.circuits) return;
  const r = S.result, i = S.idx;
  const num = (id) => S.info.zones.find((z) => z.id === id)?.num ?? id;
  $("circWhen").textContent = r ? `výkon a zpátečka v čase ${fmtTime(r.t_h[i])}` : "";
  const h = `<thead><tr><th>Okruh</th><th>Místnosti</th><th>Plocha</th><th>V podlaze</th><th>Přívody</th><th>Celkem</th><th>Voda</th><th>Průtok l/min</th><th>Rychlost</th><th>UA</th><th>Výkon</th><th>Zpátečka</th></tr></thead>`;
  let rows = "";
  const T = { area: 0, len: 0, feed: 0, vol: 0, q: 0 };
  for (const c of S.circuits) {
    const q = r?.circuits?.[c.id]?.Q?.[i], tr = r?.circuits?.[c.id]?.T_return?.[i];
    T.area += c.area; T.len += c.length; T.feed += c.feed; T.vol += c.volume; T.q += q || 0;
    rows += `<tr><td>${esc(c.id)}</td><td>${esc([...new Set(c.zones)].map(num).join(", "))}</td><td>${fmt(c.area, 1)} m²</td><td>${fmt(c.length, 0)} m</td>
      <td>${fmt(c.feed, 0)} m</td><td><b>${fmt(c.length + c.feed, 0)} m</b></td><td>${fmt(c.volume, 1)} l</td>
      <td><input type="number" step="0.1" min="0" data-circ="${esc(c.id)}" value="${esc(c.flow)}" aria-label="Průtok okruhu ${esc(c.id)} v l/min"></td>
      <td>${fmt(c.velocity, 2)} m/s</td><td>${fmt(c.UA, 0)} W/K</td><td>${fmt(q, 0)} W</td><td>${tr === null || tr === undefined ? "–" : `${fmt(tr, 1)} °C`}</td></tr>`;
  }
  rows += `<tr><td><b>Celkem</b></td><td></td><td>${fmt(T.area, 1)} m²</td><td>${fmt(T.len, 0)} m</td><td>${fmt(T.feed, 0)} m</td><td><b>${fmt(T.len + T.feed, 0)} m</b></td><td>${fmt(T.vol, 0)} l</td><td></td><td></td><td></td><td><b>${fmt(T.q, 0)} W</b></td><td></td></tr>`;
  tb.innerHTML = `${h}<tbody>${rows}</tbody>`;
  for (const inp of tb.querySelectorAll("input[data-circ]")) {
    inp.addEventListener("change", () => {
      const v = parseFloat(inp.value);
      if (Number.isFinite(v) && v >= 0) {
        if (Math.abs(v - S.params.flow_lpm) < 1e-9) delete S.flows[inp.dataset.circ]; else S.flows[inp.dataset.circ] = v;
        paramsChanged();
      }
    });
  }
}
function renderRadiators() {
  $("radCard").hidden = !hasRads();
  const r = S.result, i = S.idx;
  if (!hasRads() || !r) return;
  $("radWhen").textContent = `v čase ${fmtTime(r.t_h[i])}`;
  const own = S.scenUsed?.rad_mode === "own";
  const Tin = r.heating[i] ? (own ? S.scenUsed.T_rad : r.T_supply[i]) : null;
  const h = "<thead><tr><th>Místnost</th><th>Radiátor</th><th>Katalog 75/65/20</th><th>Voda</th><th>Výkon</th><th>Zpátečka</th></tr></thead>";
  let rows = "", tot = 0;
  for (const rd of S.info.radiators) {
    const z = S.info.zones.find((zz) => zz.id === rd.zone);
    const q = r.radiators[rd.id]?.Q?.[i], tr = r.radiators[rd.id]?.T_return?.[i];
    tot += q || 0;
    rows += `<tr data-zone="${esc(rd.zone)}"><td>${esc(z ? z.label : rd.zone)}</td><td>${esc(rd.label)}</td><td>${fmt(rd.Q_n, 0)} W</td>
      <td>${Tin === null ? "–" : `${fmt(Tin, 0)} °C`}</td><td>${fmt(q, 0)} W</td><td>${tr === null || tr === undefined ? "–" : `${fmt(tr, 1)} °C`}</td></tr>`;
  }
  rows += `<tr><td><b>Celkem</b></td><td></td><td></td><td></td><td><b>${fmt(tot, 0)} W</b></td><td></td></tr>`;
  $("radTable").innerHTML = `${h}<tbody>${rows}</tbody>`;
  for (const tr of $("radTable").querySelectorAll("tr[data-zone]")) tr.addEventListener("click", () => selectZone(tr.dataset.zone));
}
function drawBars(el, items, unit = "W") {
  items = items.filter(([, v]) => Math.abs(v) >= 0.5).sort((a, b) => b[1] - a[1]);
  const tot = items.reduce((a, [, v]) => a + v, 0);
  const max = Math.max(...items.map(([, v]) => Math.abs(v)), 1);
  el.replaceChildren();
  for (const [k, v] of items) {
    const a = Object.assign(document.createElement("span"), { className: "k", textContent: k });
    const bar = document.createElement("div");
    bar.className = "bar";
    bar.style.width = `${(Math.abs(v) / max) * 100}%`;
    const b = Object.assign(document.createElement("span"), { className: "v", textContent: `${fmt(v, 0)} ${unit} · ${fmt((100 * v) / tot, 0)} %` });
    el.append(a, bar, b);
  }
  el.append(Object.assign(document.createElement("b"), { textContent: "Celkem" }), document.createElement("span"),
    Object.assign(document.createElement("b"), { className: "v", textContent: `${fmt(tot, 0)} ${unit}` }));
}
function renderLosses() {
  const r = S.result, i = S.idx;
  $("lossWhen").textContent = `v čase ${fmtTime(r.t_h[i])}`;
  drawBars($("lossBars"), Object.entries(r.losses).map(([k, v]) => [LOSS_NAMES[k] || k, v[i]]));
}
const NOT_TRANS = new Set(["ventilation", "thermal_bridge", "rooms"]);
function designTotals() {
  const t = { total: 0, trans: 0, vent: 0, tb: 0, rooms: 0, byKind: {} };
  for (const q of Object.values(S.design.zones)) {
    for (const [k, v] of Object.entries(q)) {
      t.byKind[k] = (t.byKind[k] || 0) + v;
      t.total += v;
      if (k === "ventilation") t.vent += v; else if (k === "rooms") t.rooms += v; else t.trans += v;
      if (k === "thermal_bridge") t.tb += v;
    }
  }
  return t;
}
function renderDesign() {
  if (!S.design) return;
  const t = designTotals();
  $("dTotal").textContent = `${fmt(t.total / 1000, 1)} kW`;
  $("dSplit").textContent = `prostup ${fmt(t.trans / 1000, 1)} kW (z toho tepelné mosty ${fmt(t.tb / 1000, 1)} kW), větrání ${fmt(t.vent / 1000, 1)} kW`;
  drawBars($("designBars"), Object.entries(t.byKind).filter(([k]) => k !== "rooms").map(([k, v]) => [LOSS_NAMES[k] || k, v]));
  const tb = $("designTable");
  const focused = document.activeElement?.dataset?.tint;
  let rows = "";
  const tot = { tr: 0, v: 0, all: 0 };
  for (const z of S.info.zones) {
    const q = S.design.zones[z.id] || {};
    let tr = 0, v = 0, all = 0;
    for (const [k, x] of Object.entries(q)) { all += x; if (k === "ventilation") v += x; else if (k !== "rooms") tr += x; }
    tot.tr += tr; tot.v += v; tot.all += all;
    const Ti = S.Tint[z.id] ?? S.TintAll;
    rows += `<tr><td>${esc(z.label)}</td>
      <td><input type="number" step="1" data-tint="${esc(z.id)}" value="${esc(Ti)}" aria-label="Teplota v místnosti ${esc(z.label)} °C"></td>
      <td>${fmt(tr, 0)}</td><td>${fmt(v, 0)}</td><td>${fmt(q.rooms || 0, 0)}</td><td><b>${fmt(all, 0)}</b></td>
      <td class="muted">${z.floor_area ? fmt(all / z.floor_area, 0) : "–"}</td></tr>`;
  }
  rows += `<tr><td><b>Celkem</b></td><td></td><td><b>${fmt(tot.tr, 0)}</b></td><td><b>${fmt(tot.v, 0)}</b></td><td></td><td><b>${fmt(tot.all, 0)}</b></td><td></td></tr>`;
  tb.innerHTML = `<thead><tr><th>Místnost</th><th>Uvnitř °C</th><th>Prostup W</th><th>Větrání W</th><th>Do místností W</th><th>Celkem W</th><th>W/m²</th></tr></thead><tbody>${rows}</tbody>`;
  for (const inp of tb.querySelectorAll("input[data-tint]")) {
    inp.addEventListener("change", () => {
      const v = parseFloat(inp.value);
      if (!Number.isFinite(v)) return;
      if (v === S.TintAll) delete S.Tint[inp.dataset.tint]; else S.Tint[inp.dataset.tint] = v;
      save();
      refreshDesign();
    });
    if (inp.dataset.tint === focused) inp.focus();
  }
}
function tempWallLabel() {
  const ids = S.info.wall_boundaries.filter((b) => b !== "outdoor");
  const bs = S.info.boundaries.filter((b) => ids.includes(b.id));
  return bs.length === 1 && bs[0].wall_label ? bs[0].wall_label : "Zeď k temperovanému prostoru";
}
const tempWallShort = () => (tempWallLabel().length > 16 ? "Zeď k temper." : tempWallLabel());
function renderAll() {
  if (!S.result) return;
  renderTiles(); renderPlans(); renderCharts(); renderRooms(); renderCircuits(); renderRadiators(); renderLosses(); renderDesign();
}
function setIdx(i) {
  if (!S.result) return;
  S.idx = Math.max(0, Math.min(i, S.result.t_h.length - 1));
  $("timeSlider").value = String(S.idx);
  renderTiles(); renderPlans(); renderRooms(); renderCircuits(); renderRadiators(); renderLosses();
  chartT.draw(); chartQ.draw();
}
function selectZone(z) { S.zone = z; save(); renderPlans(); renderCharts(); renderRooms(); }

// ------------------------------------------------------------------ boot
async function loadSpec(text, origin) {
  S.specText = text;
  S.info = await call("load", text);
  S.defaults = { ...Object.fromEntries(Object.entries(S.info.params).map(([k, p]) => [k, p.value])), ...Object.fromEntries(Object.entries(EXTRA_PARAMS).map(([k, p]) => [k, p.value])), doors: {} };
  const saved = origin === "reset" ? null : loadSaved();
  S.params = { ...S.defaults };
  S.flows = {};
  if (saved && saved.params) {
    for (const k of Object.keys(S.defaults)) if (saved.params[k] !== undefined) S.params[k] = saved.params[k];
    for (const [k, v] of Object.entries(saved.flows || {})) if (S.info.circuits.some((c) => c.id === k) && v >= 0) S.flows[k] = Number(v);
  }
  if (saved?.zone && S.info.zones.some((z) => z.id === saved.zone)) S.zone = saved.zone;
  else if (!S.info.zones.some((z) => z.id === S.zone)) S.zone = S.info.zones[0].id;
  const doorIds = new Set(S.info.openings.map((o) => o.id));
  S.params.doors = Object.fromEntries(Object.entries(S.params.doors || {}).filter(([k]) => doorIds.has(k)));
  S.q = QTY.some(([k]) => k === saved?.q) ? saved.q : "air";
  S.Te = Number.isFinite(saved?.Te) ? saved.Te : S.info.design?.T_e ?? -15;
  S.TintAll = Number.isFinite(saved?.TintAll) ? saved.TintAll : S.info.design?.T_int ?? 20;
  S.Tint = Object.fromEntries(Object.entries(saved?.Tint || {}).filter(([k, v]) => Number.isFinite(v) && S.info.zones.some((z) => z.id === k)));
  $("d_Te").value = S.Te;
  $("d_Tint").value = S.TintAll;
  $("qtySeg").replaceChildren(...QTY.map(([k, t]) => Object.assign(document.createElement("button"), {
    type: "button", textContent: k === "wall_temp" ? tempWallShort() : t,
  })));
  [...$("qtySeg").children].forEach((b, n) => {
    b.dataset.q = QTY[n][0];
    b.setAttribute("role", "radio");
    b.setAttribute("aria-checked", String(QTY[n][0] === S.q));
  });
  $("houseName").textContent = `${S.info.name} · ${S.info.zones.length} místností, ${S.info.circuits.length} okruhů podlahovky. Výpočet běží přímo v prohlížeči (přepis balíku fancoil).`;
  $("notes").replaceChildren(...S.info.notes.map((n) => Object.assign(document.createElement("li"), { textContent: n })));
  $("specInfo").textContent = origin === "file" ? "Dům je načtený ze souboru a uložený jen v tomto prohlížeči." : "";
  buildScenario(saved?.scen);
  buildParams();
  buildPlans();
  S.circuits = await call("circuits", JSON.stringify(paramsForRun()));
  renderCircuits();
  await refreshDesign();
  $("overlay").hidden = true;
  $("runBtn").disabled = false;
  await run();
}
async function pickSpec(e) {
  const f = e.target.files[0];
  if (!f) return;
  const text = await f.text();
  try { JSON.parse(text); } catch { setStatus("error", "Soubor není platný JSON."); return; }
  try {
    await loadSpec(text, "file");
    try { localStorage.setItem(`${LS}.spec`, text); } catch { /* too big or private mode */ }
  } catch (err) {
    console.error(err);
    setStatus("error", `Soubor nejde načíst: ${String(err.message || err)}`);
  }
}
async function boot() {
  readTheme();
  drawScale();
  chartT = new LineChart($("chartT"), "°C", 1);
  chartQ = new LineChart($("chartQ"), "kW", 2);
  const retheme = () => { readTheme(); drawScale(); renderAll(); };
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", retheme);
  new MutationObserver(retheme).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  for (const k of SCEN_IDS) $(`s_${k}`).addEventListener($(`s_${k}`).tagName === "SELECT" ? "change" : "input", changed);
  $("s_rad_mode").addEventListener("change", syncRadFields);
  $("p_rad_flow_lpm").addEventListener("input", (e) => {
    if (e.target.hasAttribute("aria-invalid")) return;
    S.params.rad_flow_lpm = parseFloat(e.target.value);
    paramsChanged();
  });
  $("p_flow_lpm").addEventListener("input", (e) => {
    if (e.target.hasAttribute("aria-invalid")) return;
    S.params.flow_lpm = parseFloat(e.target.value);
    paramsChanged();
  });
  $("runBtn").addEventListener("click", run);
  $("timeSlider").addEventListener("input", () => setIdx(parseInt($("timeSlider").value, 10)));
  $("qtySeg").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    S.q = b.dataset.q;
    for (const x of $("qtySeg").querySelectorAll("button")) x.setAttribute("aria-checked", String(x === b));
    save(); renderPlans();
  });
  $("playBtn").addEventListener("click", play);
  $("resetBtn").addEventListener("click", async () => {
    if (!S.specText) return;
    SAVED = null;
    try { await loadSpec(S.specText, "reset"); save(); } catch (err) { console.error(err); setStatus("error", String(err.message || err)); }
  });
  $("specFile").addEventListener("change", pickSpec);
  for (const [id, key] of [["d_Te", "Te"], ["d_Tint", "TintAll"]]) {
    $(id).addEventListener("input", () => {
      const v = parseFloat($(id).value);
      if (!Number.isFinite(v)) return;
      S[key] = v;
      save();
      clearTimeout(S.dTimer);
      S.dTimer = setTimeout(refreshDesign, 250);
    });
  }
  $("doorsOpenAll").addEventListener("click", () => setAllDoors(true));
  $("doorsCloseAll").addEventListener("click", () => setAllDoors(false));
  try {
    SAVED = await hotData();
    $("loadText").textContent = "Načítám popis domu…";
    // the house next to the page comes first; a file picked by hand is remembered for when there is none
    let text = null, origin = "site";
    try {
      const r = await fetch("data/dum.json");
      if (r.ok) text = await r.text();
    } catch { /* no house next to the page */ }
    if (!text) {
      try { text = localStorage.getItem(`${LS}.spec`); } catch { /* ignore */ }
      if (text) origin = "file";
    }
    if (!text) {
      const box = document.querySelector("#overlay .overlay-box");
      box.classList.add("error");
      box.innerHTML = "<strong>Popis domu tu není.</strong><span>Načti soubor <code>dum.json</code>. Vyrobí ho <code>python3 tools/thermal_export.py</code> v repozitáři domu; prohlížeč si ho pak pamatuje.</span>"
        + '<label class="file-btn">Vybrat soubor…<input type="file" accept=".json,application/json"></label>';
      box.querySelector("input").addEventListener("change", pickSpec);
      $("runBtn").disabled = true;
      setStatus("error", "Chybí popis domu");
      return;
    }
    try {
      await loadSpec(text, origin);
    } catch (err) {
      if (!loadSaved()) {
        if (origin === "file") { try { localStorage.removeItem(`${LS}.spec`); } catch { /* ignore */ } }
        throw err;
      }
      console.error(err); // what this browser kept from before does not fit: start from the defaults
      SAVED = null;
      try { localStorage.removeItem(LS); } catch { /* ignore */ }
      await loadSpec(text, "reset");
      setStatus("error", "Uložené nastavení nešlo použít, platí výchozí hodnoty.");
    }
    document.body.dataset.ready = "true";
  } catch (err) {
    console.error(err);
    const box = document.querySelector("#overlay .overlay-box");
    box.classList.add("error");
    box.innerHTML = `<strong>Nepodařilo se spustit výpočet.</strong><span>${esc(err.message || err)}</span>`;
    setStatus("error", "Chyba");
  }
}
function hotData() {
  const h = window.claude?.hot;
  if (!h) return Promise.resolve(null);
  try { h.snapshot?.(snapshot); } catch { /* ignore */ }
  return new Promise((res) => {
    const t = setTimeout(() => res(null), 1500);
    const done = (d) => { clearTimeout(t); res(d && d.params ? d : null); };
    try { if (h.ready) h.ready(done); else done(h.data); } catch { done(null); }
  });
}
function play() {
  if (!S.result) return;
  if (S.playing) { S.playing = false; $("playBtn").textContent = "▶"; return; }
  const n = S.result.t_h.length;
  if (S.idx >= n - 1) setIdx(0);
  S.playing = true;
  $("playBtn").textContent = "❚❚";
  const dur = reducedMotion ? 0 : 8000, start = performance.now(), i0 = S.idx;
  const step = (now) => {
    if (!S.playing) return;
    const f = dur ? Math.min(1, (now - start) / dur) : 1;
    setIdx(Math.round(i0 + f * (n - 1 - i0)));
    if (f < 1) requestAnimationFrame(step); else { S.playing = false; $("playBtn").textContent = "▶"; }
  };
  requestAnimationFrame(step);
}
boot();
