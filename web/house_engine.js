// The house model in plain JavaScript: a line-by-line port of fancoil.building and
// web/house_web.py, so that the house page needs nothing from outside its own files
// (no Pyodide). The Python package stays the reference: tests/test_house_engine.py runs
// both on the same house and compares the results. See the docstring of
// fancoil/building.py for the model and its simplifications.
//
// API (JSON text in, JSON text out, as house_web.py):
//   load(spec)              -> zones, parameters, circuits, plan for drawing
//   circuits(params)        -> derived pipe data (lengths, UA, ...)
//   design(params, design)  -> design heat loss of every room (EN 12831, simplified)
//   run(params, scenario)   -> time series of every room, circuit and heat loss

const RHO_C_AIR = 1.2 * 1006.0; // [J/(m3 K)]
const H_RAD = 5.13; // [W/(m2 K)]
const DT_LM_NOMINAL = (75.0 - 65.0) / Math.log((75.0 - 20.0) / (65.0 - 20.0)); // 49.83 K, EN 442
const H_WALL = 2.5, H_UP = 5.0, H_DOWN = 0.7;
const H_FLOOR_EN1264 = 8.92 * 7.0 ** 0.1 - H_RAD;
const R_SI = 1.0 / (H_WALL + H_RAD);

// ---------------------------------------------------------------- materials
const mat = (name, k, rho, c) => ({ name, k, rho, c });
const MATERIALS = {
  // fancoil/floor.py
  "cement screed": mat("cement screed", 1.2, 2000.0, 1000.0),
  "anhydrite screed": mat("anhydrite screed", 1.6, 2100.0, 1000.0),
  concrete: mat("concrete", 2.0, 2400.0, 1000.0),
  EPS: mat("EPS", 0.035, 20.0, 1450.0),
  XPS: mat("XPS", 0.034, 35.0, 1450.0),
  PIR: mat("PIR", 0.022, 32.0, 1400.0),
  "mineral wool": mat("mineral wool", 0.038, 150.0, 840.0),
  ceramic: mat("ceramic", 1.3, 2300.0, 840.0),
  "tile adhesive": mat("tile adhesive", 0.8, 1500.0, 1000.0),
  stone: mat("stone", 2.3, 2600.0, 800.0),
  PVC: mat("PVC", 0.17, 1400.0, 1000.0),
  laminate: mat("laminate", 0.17, 850.0, 1700.0),
  underlay: mat("underlay", 0.04, 100.0, 1500.0),
  oak: mat("oak", 0.18, 700.0, 1600.0),
  carpet: mat("carpet", 0.06, 200.0, 1300.0),
  // fancoil/building.py
  "solid brick": mat("solid brick", 0.80, 1700.0, 900.0),
  plaster: mat("plaster", 0.88, 1800.0, 840.0),
  "gypsum board": mat("gypsum board", 0.22, 750.0, 1060.0),
  "gypsum fibre board": mat("gypsum fibre board", 0.32, 1150.0, 1100.0),
  "mineral wool light": mat("mineral wool light", 0.038, 40.0, 840.0),
  softwood: mat("softwood", 0.15, 500.0, 1600.0),
  OSB: mat("OSB", 0.13, 650.0, 1700.0),
  soil: mat("soil", 1.5, 2000.0, 1500.0),
  terrazzo: mat("terrazzo", 1.6, 2300.0, 900.0),
};
const layer = (material, thickness, nStates = null) => ({ material, thickness, nStates });
const M_ = MATERIALS;
const COVERINGS = {
  none: [],
  "ceramic tiles": [layer(M_.ceramic, 0.010), layer(M_["tile adhesive"], 0.004)],
  stone: [layer(M_.stone, 0.020), layer(M_["tile adhesive"], 0.005)],
  vinyl: [layer(M_.PVC, 0.004)],
  laminate: [layer(M_.laminate, 0.008), layer(M_.underlay, 0.002)],
  "engineered wood": [layer(M_.oak, 0.014)],
  carpet: [layer(M_.carpet, 0.008)],
  terrazzo: [layer(M_.terrazzo, 0.02)],
};

const DEFAULT_PARAMS = {
  spacing: 0.15, pipe_d: 0.016, pipe_wall: 0.002, pipe_k: 0.35,
  screed: "anhydrite screed", screed_k: null, screed_thickness: 0.06, pipe_cover: 0.0425,
  flow_lpm: 1.5, flows: {}, air_change: 0.3, air_factor: 1.0, h_floor: H_FLOOR_EN1264,
  doors_open: true, dT_door: 1.0, door_U: 2.0, doors: {}, dU_tb: 0.0,
  state_factor: 1.0, strips: 1, rad_flow_lpm: 0.5, rad_T_lin: 35.0,
  cp_water: 4180.0, rho_water: 994.0, mu_water: 7.2e-4, k_water: 0.623,
};

const num = (x) => {
  const v = Number(x);
  if (x === null || x === undefined || x === "" || Number.isNaN(v)) throw new Error(`not a number: ${x}`);
  return v;
};
const lookup = (obj, key, what) => {
  if (!Object.prototype.hasOwnProperty.call(obj, key)) throw new Error(`unknown ${what}: ${key}`);
  return obj[key];
};

// ---------------------------------------------------------------- conduction (core/conduction.py)
const layerR = (l) => l.thickness / l.material.k;
const layerC = (l) => l.thickness * l.material.rho * l.material.c;
const massive = (l) => layerC(l) > 0.0;
function layerStates(l) {
  if (!massive(l)) return 0;
  if (l.nStates !== null && l.nStates !== undefined) return Math.trunc(l.nStates);
  const m = l.material;
  return Math.max(1, Math.ceil(3 * l.thickness * Math.sqrt(m.c * m.rho / m.k) / 331.4));
}

function singleLayer(R, C, nSta, sa, sb) {
  const n = Math.max(nSta, sa || sb ? 2 : 1);
  const nR = n + 1;
  const r = [], m = [];
  if (sa && sb) {
    if (n === 2) {
      for (let i = 1; i <= nR; i++) r.push(i === 1 || i === nR ? 0.0 : R / (n - 1));
      for (let i = 1; i <= n; i++) m.push(1.0 / (2 * (n - 1)));
    } else {
      for (let i = 1; i <= nR; i++) r.push(i === 1 || i === nR ? 0.0 : i === 2 || i === nR - 1 ? R / (2 * (n - 2)) : R / (n - 2));
      for (let i = 1; i <= n; i++) {
        if (n === 3) m.push(i === 1 || i === n ? 1.0 / (2 * (n - 1)) : 1.0 / (n - 1));
        else m.push(i === 1 || i === 2 || i === n - 1 || i === n ? 1.0 / (2 * (n - 2)) : 1.0 / (n - 2));
      }
    }
  } else if (sa) {
    for (let i = 1; i <= nR; i++) r.push(i === 1 ? 0.0 : i === 2 || i === nR ? R / (2 * (n - 1)) : R / (n - 1));
    for (let i = 1; i <= n; i++) m.push(i === 1 || i === 2 ? 1.0 / (2 * (n - 1)) : 1.0 / (n - 1));
  } else if (sb) {
    for (let i = 1; i <= nR; i++) r.push(i === nR ? 0.0 : i === 1 || i === nR - 1 ? R / (2 * (n - 1)) : R / (n - 1));
    for (let i = 1; i <= n; i++) m.push(i === n || i === n - 1 ? 1.0 / (2 * (n - 1)) : 1.0 / (n - 1));
  } else {
    for (let i = 1; i <= nR; i++) r.push(i === 1 || i === nR ? R / (2 * n) : R / n);
    for (let i = 1; i <= n; i++) m.push(1.0 / n);
  }
  return [r, m.map((f) => C * f)];
}

function stack(layers, area, sa = true, sb = true) {
  const caps = [], res = [0.0];
  layers.forEach((lay, i) => {
    const R = layerR(lay) / area;
    if (!massive(lay)) { res[res.length - 1] += R; return; }
    const [r, c] = singleLayer(R, layerC(lay) * area, layerStates(lay), sa && i === 0, sb && i === layers.length - 1);
    res[res.length - 1] += r[0];
    for (let j = 1; j < r.length; j++) res.push(r[j]);
    caps.push(...c);
  });
  if (sa && layers.length && !massive(layers[0])) throw new Error("a state at surface a needs a massive first layer");
  if (sb && layers.length && !massive(layers[layers.length - 1])) throw new Error("a state at surface b needs a massive last layer");
  return { capacities: caps, resistances: res };
}

function nStates(material, thickness, factor) {
  if (material.rho * material.c <= 0) return 0;
  const piMat = thickness * Math.sqrt(material.c * material.rho / material.k);
  return Math.max(1, Math.ceil(factor * 3 * piMat / 331.4));
}

function doorConductance(width, height, dT, Cd = 0.6, T = 293.15) {
  const v = Cd / 3.0 * width * Math.sqrt(9.81 * height ** 3 * Math.max(dT, 1e-3) / T);
  return RHO_C_AIR * v;
}

// ---------------------------------------------------------------- pipes (floor.py)
function fictitiousResistance(spacing, dOut, k, kIns, dIns) {
  const alpha = kIns / dIns;
  const a = alpha / k * spacing;
  let sum = 0.0;
  for (let s = 1; s <= 100; s++) {
    sum += (a - 2 * Math.PI * s) / (a + 2 * Math.PI * s) * Math.exp(-4 * Math.PI * s * dIns / spacing) / s;
  }
  return spacing * (Math.log(spacing / Math.PI / dOut) - sum) / (2 * Math.PI * k);
}

function pipeNusselt(re, pr, dOverL = 0.0) {
  re = Math.max(re, 1e-9);
  const lam = (r) => {
    const nu1 = 3.66, nu2 = 1.615 * Math.cbrt(r * pr * dOverL);
    return nu2 > 0.7 ? Math.cbrt(nu1 ** 3 + 0.7 ** 3 + (nu2 - 0.7) ** 3) : Math.cbrt(nu1 ** 3 + 0.7 ** 3);
  };
  const turb = (r) => {
    const xi = (1.8 * Math.log10(r) - 1.5) ** -2;
    return (xi / 8) * (r - 1000) * pr / (1 + 12.7 * Math.sqrt(xi / 8) * (pr ** (2 / 3) - 1)) * (1 + dOverL ** (2 / 3));
  };
  if (re <= 2300) return lam(re);
  if (re >= 1e4) return turb(re);
  const g = (re - 2300) / (1e4 - 2300);
  return (1 - g) * lam(2300) + g * turb(1e4);
}

// ---------------------------------------------------------------- dense linear algebra (row-major Float64Array)
function matmul(A, B, n, k, m) { // (n x k) @ (k x m); four rows and four terms at a time, zero blocks skipped
  const C = new Float64Array(n * m);
  let i = 0;
  for (; i + 3 < n; i += 4) {
    const c0 = i * m, c1 = c0 + m, c2 = c1 + m, c3 = c2 + m;
    const a0 = i * k, a1 = a0 + k, a2 = a1 + k, a3 = a2 + k;
    let p = 0;
    for (; p + 3 < k; p += 4) {
      const x0 = A[a0 + p], x1 = A[a1 + p], x2 = A[a2 + p], x3 = A[a3 + p];
      const y0 = A[a0 + p + 1], y1 = A[a1 + p + 1], y2 = A[a2 + p + 1], y3 = A[a3 + p + 1];
      const z0 = A[a0 + p + 2], z1 = A[a1 + p + 2], z2 = A[a2 + p + 2], z3 = A[a3 + p + 2];
      const w0 = A[a0 + p + 3], w1 = A[a1 + p + 3], w2 = A[a2 + p + 3], w3 = A[a3 + p + 3];
      if (x0 === 0 && x1 === 0 && x2 === 0 && x3 === 0 && y0 === 0 && y1 === 0 && y2 === 0 && y3 === 0
        && z0 === 0 && z1 === 0 && z2 === 0 && z3 === 0 && w0 === 0 && w1 === 0 && w2 === 0 && w3 === 0) continue;
      const bp = p * m, bq = bp + m, br = bq + m, bs = br + m;
      for (let j = 0; j < m; j++) {
        const b = B[bp + j], d = B[bq + j], e = B[br + j], f = B[bs + j];
        C[c0 + j] += x0 * b + y0 * d + z0 * e + w0 * f;
        C[c1 + j] += x1 * b + y1 * d + z1 * e + w1 * f;
        C[c2 + j] += x2 * b + y2 * d + z2 * e + w2 * f;
        C[c3 + j] += x3 * b + y3 * d + z3 * e + w3 * f;
      }
    }
    for (; p < k; p++) {
      const x0 = A[a0 + p], x1 = A[a1 + p], x2 = A[a2 + p], x3 = A[a3 + p];
      if (x0 === 0 && x1 === 0 && x2 === 0 && x3 === 0) continue;
      const bp = p * m;
      for (let j = 0; j < m; j++) {
        const b = B[bp + j];
        C[c0 + j] += x0 * b; C[c1 + j] += x1 * b; C[c2 + j] += x2 * b; C[c3 + j] += x3 * b;
      }
    }
  }
  for (; i < n; i++) {
    const ci = i * m, ai = i * k;
    for (let p = 0; p < k; p++) {
      const a = A[ai + p];
      if (a === 0) continue;
      const bp = p * m;
      for (let j = 0; j < m; j++) C[ci + j] += a * B[bp + j];
    }
  }
  return C;
}

// X[i,:] -= sum over k in [k0, k1) of a[i,k] X[k,:], four terms at a time
function rowUpdate(X, r, a, n, i, k0, k1) {
  const xi = i * r, ai = i * n;
  let k = k0;
  for (; k + 3 < k1; k += 4) {
    const f0 = a[ai + k], f1 = a[ai + k + 1], f2 = a[ai + k + 2], f3 = a[ai + k + 3];
    if (f0 === 0 && f1 === 0 && f2 === 0 && f3 === 0) continue;
    const x0 = k * r, x1 = x0 + r, x2 = x1 + r, x3 = x2 + r;
    for (let j = 0; j < r; j++) X[xi + j] -= f0 * X[x0 + j] + f1 * X[x1 + j] + f2 * X[x2 + j] + f3 * X[x3 + j];
  }
  for (; k < k1; k++) {
    const f = a[ai + k];
    if (f === 0) continue;
    const xk = k * r;
    for (let j = 0; j < r; j++) X[xi + j] -= f * X[xk + j];
  }
}

function luFactor(A, n) { // partial pivoting; returns {a, piv, n}
  const a = Float64Array.from(A), piv = new Int32Array(n);
  for (let k = 0; k < n; k++) {
    let p = k, mx = Math.abs(a[k * n + k]);
    for (let i = k + 1; i < n; i++) { const v = Math.abs(a[i * n + k]); if (v > mx) { mx = v; p = i; } }
    if (mx === 0) throw new Error("singular matrix");
    piv[k] = p;
    if (p !== k) for (let j = 0; j < n; j++) { const t = a[k * n + j]; a[k * n + j] = a[p * n + j]; a[p * n + j] = t; }
    const akk = a[k * n + k];
    for (let i = k + 1; i < n; i++) {
      const f = a[i * n + k] / akk;
      a[i * n + k] = f;
      if (f === 0) continue;
      for (let j = k + 1; j < n; j++) a[i * n + j] -= f * a[k * n + j];
    }
  }
  return { a, piv, n };
}

function luSolve(lu, B, r) { // solves A X = B for B (n x r); returns X
  const { a, piv, n } = lu;
  const X = Float64Array.from(B);
  for (let k = 0; k < n; k++) {
    const p = piv[k];
    if (p !== k) for (let j = 0; j < r; j++) { const t = X[k * r + j]; X[k * r + j] = X[p * r + j]; X[p * r + j] = t; }
  }
  for (let i = 1; i < n; i++) rowUpdate(X, r, a, n, i, 0, i);
  for (let i = n - 1; i >= 0; i--) {
    rowUpdate(X, r, a, n, i, i + 1, n);
    const d = a[i * n + i], xi = i * r;
    for (let j = 0; j < r; j++) X[xi + j] /= d;
  }
  return X;
}
const solve = (A, n, B, r) => luSolve(luFactor(A, n), B, r);

// Matrix exponential: scaling and squaring with a degree-13 Padé approximant (core/expm.py).
const B13 = [64764752532480000.0, 32382376266240000.0, 7771770303897600.0, 1187353796428800.0, 129060195264000.0,
  10559470521600.0, 670442572800.0, 33522128640.0, 1323241920.0, 40840800.0, 960960.0, 16380.0, 182.0, 1.0];
const THETA13 = 5.371920351148152;
function expm(A, n) {
  let norm1 = 0.0;
  for (let j = 0; j < n; j++) {
    let s = 0.0;
    for (let i = 0; i < n; i++) s += Math.abs(A[i * n + j]);
    if (s > norm1) norm1 = s;
  }
  let s = 0;
  let a = A;
  if (norm1 > THETA13) {
    s = Math.ceil(Math.log2(norm1 / THETA13));
    const f = 2.0 ** -s;
    a = A.map((v) => v * f);
  }
  const b = B13, nn = n * n;
  const a2 = matmul(a, a, n, n, n), a4 = matmul(a2, a2, n, n, n), a6 = matmul(a2, a4, n, n, n);
  const t1 = new Float64Array(nn), t2 = new Float64Array(nn), t3 = new Float64Array(nn), t4 = new Float64Array(nn);
  for (let i = 0; i < nn; i++) {
    t1[i] = b[13] * a6[i] + b[11] * a4[i] + b[9] * a2[i];
    t2[i] = b[7] * a6[i] + b[5] * a4[i] + b[3] * a2[i];
    t3[i] = b[12] * a6[i] + b[10] * a4[i] + b[8] * a2[i];
    t4[i] = b[6] * a6[i] + b[4] * a4[i] + b[2] * a2[i];
  }
  for (let i = 0; i < n; i++) { t2[i * n + i] += b[1]; t4[i * n + i] += b[0]; }
  const inner = matmul(a6, t1, n, n, n);
  for (let i = 0; i < nn; i++) inner[i] += t2[i];
  const u = matmul(a, inner, n, n, n);
  const v = matmul(a6, t3, n, n, n);
  for (let i = 0; i < nn; i++) v[i] += t4[i];
  const vmu = new Float64Array(nn), vpu = new Float64Array(nn);
  for (let i = 0; i < nn; i++) { vmu[i] = v[i] - u[i]; vpu[i] = v[i] + u[i]; }
  let x = solve(vmu, n, vpu, n);
  for (let k = 0; k < s; k++) x = matmul(x, x, n, n, n);
  return x;
}

// ---------------------------------------------------------------- network
class Network {
  constructor(inputs) {
    this.inputs = [...inputs];
    this.k = new Map(this.inputs.map((n, i) => [n, i]));
    this.names = [];
    this.C = [];
    this.K = new Map(); // "i,j" -> value
    this.L = new Map();
    this.tags = new Map(); // tag -> [[node, input, G]]
  }
  node(name, C = 0.0) { this.names.push(name); this.C.push(Number(C)); return this.C.length - 1; }
  _add(d, i, j, v) {
    if (!Number.isInteger(i) || !Number.isInteger(j)) throw new Error(`no such node: ${i}, ${j} (a zone, or a layer without mass, missing)`);
    const key = `${i},${j}`;
    d.set(key, (d.get(key) || 0.0) + v);
  }
  inp(name) { if (!this.k.has(name)) throw new Error(`unknown input: ${name}`); return this.k.get(name); }
  link(i, j, G) {
    if (!(G > 0) || i === j) return;
    this._add(this.K, i, i, -G); this._add(this.K, j, j, -G);
    this._add(this.K, i, j, G); this._add(this.K, j, i, G);
  }
  bound(i, inp, G, tag = "other") {
    if (!(G > 0)) return;
    this._add(this.K, i, i, -G);
    this._add(this.L, i, this.inp(inp), G);
    if (!this.tags.has(tag)) this.tags.set(tag, []);
    this.tags.get(tag).push([i, inp, G]);
  }
  gain(i, inp, f = 1.0) { this._add(this.L, i, this.inp(inp), f); }
  termX(i, j, coeff) { this._add(this.K, i, j, coeff); }
  termU(i, inp, coeff) { this._add(this.L, i, this.inp(inp), coeff); }
  matrices() {
    const n = this.C.length, m = this.inputs.length;
    const K = new Float64Array(n * n), L = new Float64Array(n * m);
    for (const [key, v] of this.K) { const [i, j] = key.split(",").map(Number); K[i * n + j] += v; }
    for (const [key, v] of this.L) { const [i, j] = key.split(",").map(Number); L[i * m + j] += v; }
    return { C: Float64Array.from(this.C), K, L, n, m };
  }
}

// x' = A x + B u for the nodes with mass; a massless node is T = P x + Q u.
function reduce({ C, K, L, n, m }) {
  const dyn = [], sta = [];
  for (let i = 0; i < n; i++) (C[i] > 0 ? dyn : sta).push(i);
  const nd = dyn.length, ns = sta.length;
  const pick = (rows, cols, M, w) => {
    const out = new Float64Array(rows.length * cols.length);
    rows.forEach((r, a) => cols.forEach((c, b) => { out[a * cols.length + b] = M[r * w + c]; }));
    return out;
  };
  const all = Array.from({ length: m }, (_, j) => j);
  const Kdd = pick(dyn, dyn, K, n);
  const Ld = pick(dyn, all, L, m);
  let P = new Float64Array(0), Q = new Float64Array(0);
  if (ns) {
    const Kss = pick(sta, sta, K, n), Ksd = pick(sta, dyn, K, n), Kds = pick(dyn, sta, K, n), Ls = pick(sta, all, L, m);
    const lu = luFactor(Kss, ns);
    P = luSolve(lu, Ksd, nd).map((v) => -v);
    Q = luSolve(lu, Ls, m).map((v) => -v);
    const KP = matmul(Kds, P, nd, ns, nd), KQ = matmul(Kds, Q, nd, ns, m);
    for (let i = 0; i < Kdd.length; i++) Kdd[i] += KP[i];
    for (let i = 0; i < Ld.length; i++) Ld[i] += KQ[i];
  }
  const c = Float64Array.from(dyn, (i) => C[i]);
  for (let i = 0; i < nd; i++) {
    for (let j = 0; j < nd; j++) Kdd[i * nd + j] /= c[i];
    for (let j = 0; j < m; j++) Ld[i * m + j] /= c[i];
  }
  const posDyn = new Int32Array(n).fill(-1), posSta = new Int32Array(n).fill(-1);
  dyn.forEach((node, i) => { posDyn[node] = i; });
  sta.forEach((node, i) => { posSta[node] = i; });
  return { A: Kdd, B: Ld, nd, m, c, dyn, P, Q, posDyn, posSta };
}

function discretize(A, B, n, m, dt) { // exact zero-order hold: [Phi, Gam]
  const N = n + m, M = new Float64Array(N * N);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) M[i * N + j] = A[i * n + j] * dt;
    for (let j = 0; j < m; j++) M[i * N + n + j] = B[i * m + j] * dt;
  }
  const E = expm(M, N);
  const Phi = new Float64Array(n * n), Gam = new Float64Array(n * m);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) Phi[i * n + j] = E[i * N + j];
    for (let j = 0; j < m; j++) Gam[i * m + j] = E[i * N + n + j];
  }
  return [Phi, Gam];
}

// ---------------------------------------------------------------- building
class Building {
  constructor(spec, params) {
    this.spec = spec;
    const p = { ...DEFAULT_PARAMS };
    for (const [k, v] of Object.entries(spec.params || {})) {
      p[k] = v && typeof v === "object" && !Array.isArray(v) && "value" in v ? v.value : v;
    }
    Object.assign(p, params || {});
    this.p = p;
    this.zones = spec.zones.map((z) => z.id);
    this.zone = Object.fromEntries(spec.zones.map((z) => [z.id, z]));
    this.boundaries = spec.boundaries.map((b) => b.id);
    this.specBoundaries = Object.fromEntries(spec.boundaries.map((b) => [b.id, b]));
    this.materials = { ...MATERIALS };
    for (const [name, m] of Object.entries(spec.materials || {})) this.materials[name] = mat(name, num(m.k), num(m.rho), num(m.c));
    this.gains = (spec.gains || []).map((g) => g.id);
    this.inputs = [...this.boundaries, "supply", "supply_rad", ...this.gains];
    this.circuits = this._circuitInfo();
    this.radiators = this._radiatorInfo();
    this._models = new Map();
    this._disc = new Map();
  }

  get on() { if (!this._models.has(true)) this._models.set(true, this._model(true)); return this._models.get(true); }
  get off() { if (!this._models.has(false)) this._models.set(false, this._model(false)); return this._models.get(false); }

  // ------------------------------------------------------------ helpers
  v(x) {
    if (typeof x === "string" && x.startsWith("$")) return lookup(this.p, x.slice(1), "parameter");
    return x;
  }

  mat(name) {
    const p = this.p;
    if (name === "screed") name = p.screed;
    let m = lookup(this.materials, name, "material");
    if (name === p.screed && p.screed_k) m = mat(m.name, num(p.screed_k), m.rho, m.c);
    return m;
  }

  layers(items) {
    items = this.v(items);
    if (items === null || items === undefined) return [];
    if (typeof items === "string") return [...lookup(COVERINGS, items, "covering")];
    const out = [];
    for (let it of items) {
      it = this.v(it);
      if (typeof it === "string") { out.push(...lookup(COVERINGS, this.v(it), "covering")); continue; }
      const name = this.v(it[0]), t = num(this.v(it[1]));
      if (t <= 0) continue;
      if (name === "R") out.push(layer(mat("resistance", 1.0, 0.0, 0.0), t));
      else out.push(layer(this.mat(name), t, it.length > 2 ? Math.trunc(num(it[2])) : null));
    }
    return out;
  }

  _chain(net, layers, area, prefix, sa = true, sb = false) {
    const f = num(this.p.state_factor);
    layers = layers.map((l) => (l.nStates ? l : layer(l.material, l.thickness, nStates(l.material, l.thickness, f) || null)));
    const st = stack(layers, area, sa, sb);
    const nodes = st.capacities.map((c, i) => net.node(`${prefix}.${i}`, c));
    for (let i = 0; i < nodes.length - 1; i++) net.link(nodes[i], nodes[i + 1], 1.0 / st.resistances[i + 1]);
    return [nodes, st.resistances[0], st.resistances[st.resistances.length - 1]];
  }

  _surface(net, node, zone, area, hc) {
    net.link(node, this._air[zone], hc * area);
    net.link(node, this._star[zone], H_RAD * area);
  }

  boundaryKind(b) {
    const k = lookup(this.specBoundaries, b, "boundary").kind;
    return k !== undefined && k !== null ? k : b === "outdoor" ? "outdoor" : "tempered";
  }

  doorOpen(d) {
    if (d.always_open) return true;
    const doors = this.p.doors || {};
    const s = d.id !== undefined && Object.prototype.hasOwnProperty.call(doors, d.id) ? doors[d.id] : this.p.doors_open;
    return Boolean(s);
  }

  _rOut(to, item) {
    if ("R_out" in item) return num(this.v(item.R_out));
    const b = this.spec.boundaries.find((x) => x.id === to);
    if (!b) throw new Error(`unknown boundary: ${to}`);
    return num(b.R_s ?? 0.0);
  }

  _mergedWalls() {
    const out = new Map();
    for (const w of this.spec.walls || []) {
      const area = num(this.v(w.area)) - num(this.v(w.area_minus ?? 0.0));
      const key = JSON.stringify([w.zone, w.other ?? null, w.to ?? null, w.construction, w.position ?? "wall",
        "R_out" in w ? num(this.v(w.R_out)) : null]);
      if (out.has(key)) out.get(key).area += area;
      else out.set(key, { ...w, area });
    }
    return [...out.values()];
  }

  envelopeArea() {
    const out = {};
    for (const w of this._mergedWalls()) {
      if ("to" in w && this.boundaryKind(w.to) === "outdoor" && w.area > 0) out[w.zone] = (out[w.zone] || 0.0) + w.area;
    }
    for (const o of this.spec.windows || []) {
      if (this.boundaryKind(o.to ?? "outdoor") === "outdoor") out[o.zone] = (out[o.zone] || 0.0) + Math.max(num(this.v(o.area)), 0.0);
    }
    return out;
  }

  designHeatLoss(T_e = -15.0, T_int = 20.0, T = null) {
    const p = this.p, spec = this.spec;
    T = { ...(T || {}) };
    const Tb = {};
    for (const b of this.boundaries) {
      if (this.boundaryKind(b) === "outdoor") Tb[b] = num(T_e);
      else Tb[b] = b in T ? num(T[b]) : num(this.specBoundaries[b].default ?? T_e);
    }
    const Ti = {};
    for (const z of this.zones) Ti[z] = num(T_int && typeof T_int === "object" ? T_int[z] : T_int);
    const out = Object.fromEntries(this.zones.map((z) => [z, {}]));
    const add = (z, tag, q) => { out[z][tag] = (out[z][tag] || 0.0) + q; };
    const between = (a, b, G) => {
      if (G > 0 && Ti[a] !== Ti[b]) { add(a, "rooms", G * (Ti[a] - Ti[b])); add(b, "rooms", G * (Ti[b] - Ti[a])); }
    };
    const rSi = { wall: 1.0 / (H_WALL + H_RAD), roof: 1.0 / (H_UP + H_RAD), ceiling: 1.0 / (H_UP + H_RAD), floor: 1.0 / (H_DOWN + H_RAD) };
    const sumR = (ls) => ls.reduce((s, l) => s + layerR(l), 0.0);
    for (const w of this._mergedWalls()) {
      if (w.area <= 0) continue;
      const pos = w.position ?? "wall";
      const r = sumR(this.layers(lookup(spec.constructions, w.construction, "construction")));
      if ("other" in w) between(w.zone, w.other, w.area / (2 * rSi[pos] + r));
      else {
        const U = 1.0 / (rSi[pos] + r + this._rOut(w.to, w));
        add(w.zone, w.tag ?? w.construction, U * w.area * (Ti[w.zone] - Tb[w.to]));
      }
    }
    for (const o of spec.windows || []) {
      const area = num(this.v(o.area)), U = num(this.v(o.U ?? 1.0));
      if (area > 0 && U > 0) add(o.zone, o.kind === "door" ? "door" : "window", U * area * (Ti[o.zone] - Tb[o.to ?? "outdoor"]));
    }
    for (const fl of spec.floors || []) {
      const area = num(this.v(fl.area));
      const [above, below] = this.floorLayers(fl);
      const r = sumR(above) + sumR(below);
      const to = fl.to;
      if (to && typeof to === "object") {
        const tot = Object.values(to).reduce((s, x) => s + x, 0);
        for (const [z2, frac] of Object.entries(to)) between(fl.zone, z2, area * frac / tot / (rSi.floor + r + rSi.ceiling));
      } else {
        const U = 1.0 / (rSi.floor + r + this._rOut(to, fl));
        add(fl.zone, `floor_${to}`, U * area * (Ti[fl.zone] - Tb[to]));
      }
    }
    const dU = num(p.dU_tb);
    if (dU > 0) for (const [z, a] of Object.entries(this.envelopeArea())) add(z, "thermal_bridge", dU * a * (Ti[z] - num(T_e)));
    const toV = spec.ventilation_to ?? "outdoor";
    for (const z of this.zones) {
      add(z, "ventilation", RHO_C_AIR * num(p.air_change) * num(this.zone[z].volume) / 3600.0 * (Ti[z] - Tb[toV]));
    }
    for (const d of spec.openings || []) {
      const W = num(d.width), H = num(d.height);
      between(d.a, d.b, this.doorOpen(d) ? doorConductance(W, H, num(p.dT_door)) : num(p.door_U) * W * H);
    }
    for (const l of spec.air_links || []) between(l.a, l.b, num(this.v(l.G)));
    return out;
  }

  // ------------------------------------------------------------ pipes
  pipeGeometry() {
    const dO = num(this.p.pipe_d);
    return [dO, dO - 2 * num(this.p.pipe_wall)];
  }

  floorLayers(fl) {
    const [dO] = this.pipeGeometry();
    const t = num(this.v(fl.screed_thickness ?? "$screed_thickness"));
    const tAbove = Math.min(t, num(this.p.pipe_cover) + dO / 2);
    const scr = this.mat("screed");
    const above = this.layers(fl.covering ?? null);
    let below = [];
    if (tAbove > 1e-3) above.push(layer(scr, tAbove));
    if (t - tAbove > 1e-3) below.push(layer(scr, t - tAbove));
    if (fl.insulation) below = below.concat(this.layers([fl.insulation]));
    below = below.concat(this.layers(fl.below ?? null));
    if (!above.length || !massive(above[above.length - 1])) {
      const first = below.shift();
      above.push(layer(first.material, first.thickness / 2));
      below.unshift(layer(first.material, first.thickness / 2));
    }
    return [above, below];
  }

  Rx(fl) {
    const [dO] = this.pipeGeometry();
    const [above, below] = this.floorLayers(fl);
    const k = above[above.length - 1].material.k;
    let r = 0.0, d = 0.0;
    for (const lay of below.slice(0, 2)) {
      r += layerR(lay);
      d += lay.thickness;
      if (lay.material.k < 0.1) break;
    }
    if (r <= 0) { r = 1.0; d = 0.05; }
    return fictitiousResistance(num(this.p.spacing), dO, k, d / r, d);
  }

  _circuitInfo() {
    const p = this.p;
    const [dO, dI] = this.pipeGeometry();
    const sp = num(p.spacing);
    const floors = Object.fromEntries((this.spec.floors || []).map((f) => [f.zone, f]));
    const out = [];
    for (const c of this.spec.circuits || []) {
      const flows = p.flows || {};
      const lpm = num(Object.prototype.hasOwnProperty.call(flows, c.id) ? flows[c.id] : p.flow_lpm);
      const m = lpm / 60.0 * p.rho_water / 1000.0;
      const area = c.segments.reduce((s, x) => s + num(x.area), 0.0);
      const length = area / sp;
      const feed = num(c.feed ?? 0.0);
      const vol = Math.PI * dI ** 2 / 4 * (length + feed) * 1000.0;
      const vel = m > 0 ? m / p.rho_water / (Math.PI * dI ** 2 / 4) : 0.0;
      const re = m > 0 ? 4 * m / (Math.PI * dI * p.mu_water) : 0.0;
      const pr = p.cp_water * p.mu_water / p.k_water;
      const hI = pipeNusselt(re, pr, dI / Math.max(length + feed, 1e-6)) * p.k_water / dI;
      const W = m * p.cp_water;
      const segs = [];
      let uaTot = 0.0;
      for (const s of c.segments) {
        const a = num(s.area), L = a / sp;
        const r = 1.0 / (hI * Math.PI * dI * L) + Math.log(dO / dI) / (2 * Math.PI * p.pipe_k * L)
          + this.Rx(lookup(floors, s.zone, "floor of zone")) / a;
        const ua = 1.0 / r;
        uaTot += ua;
        segs.push([s.zone, a, ua, W > 0 ? 1.0 - Math.exp(-ua / W) : 0.0]);
      }
      out.push({
        id: c.id, label: c.label ?? c.id, zones: c.segments.map((s) => s.zone), area, length, feed, flow_lpm: lpm,
        water_volume: vol, velocity: vel, reynolds: re, h_inside: hI, UA: uaTot, NTU: W > 0 ? uaTot / W : Infinity, segments: segs,
      });
    }
    return out;
  }

  // radiators with UA from the EN 442 curve linearised at rad_T_lin, the room at 20 degC
  _radiatorInfo() {
    const p = this.p;
    const W = num(p.rad_flow_lpm) / 60.0 * p.rho_water / 1000.0 * p.cp_water;
    const dT = Math.max(num(p.rad_T_lin) - 20.0, 1.0);
    const effOf = (ua) => (W > 0 ? 1.0 - Math.exp(-ua / W) : 0.0);
    return (this.spec.radiators || []).map((r) => {
      const Qn = num(r.Q_n), n = num(r.n);
      const k = Qn / DT_LM_NOMINAL ** n;
      let ua = k * dT ** n / dT; // start from dT_ln = dT
      for (let it = 0; it < 50; it++) {
        const q = W * effOf(ua) * dT;
        const uaNew = k * (q > 0 ? q / ua : dT) ** (n - 1.0);
        if (Math.abs(uaNew - ua) < 1e-9 * ua) break;
        ua = uaNew;
      }
      const eps = effOf(ua);
      return { id: r.id, zone: r.zone, label: r.label ?? r.id, Q_n: Qn, n, convective: num(r.convective ?? 0.65), W, UA: ua, eps, Q_lin: W * eps * dT };
    });
  }

  // ------------------------------------------------------------ assembly
  _model(heating) {
    const p = this.p, spec = this.spec;
    const net = new Network(this.inputs);
    this._air = {};
    this._star = {};
    for (const z of spec.zones) {
      const V = num(z.volume);
      this._air[z.id] = net.node(`${z.id}.air`, RHO_C_AIR * V * num(p.air_factor));
      this._star[z.id] = net.node(`${z.id}.rad`, 0.0);
      net.bound(this._air[z.id], spec.ventilation_to ?? "outdoor", RHO_C_AIR * num(p.air_change) * V / 3600.0, "ventilation");
    }
    const wallSurf = Object.fromEntries(this.zones.map((z) => [z, []])); // [node, area, kind]
    const ceilSurf = Object.fromEntries(this.zones.map((z) => [z, []]));
    this._mergedWalls().forEach((w, nW) => {
      const area = w.area;
      if (area <= 0) return;
      const zid = w.zone, pos = w.position ?? "wall";
      const hc = lookup({ wall: H_WALL, roof: H_UP, ceiling: H_UP }, pos, "wall position");
      const lay = this.layers(lookup(spec.constructions, w.construction, "construction"));
      if ("other" in w) {
        const [nodes] = this._chain(net, lay, area, `w${nW}`, true, true);
        this._surface(net, nodes[0], zid, area, hc);
        this._surface(net, nodes[nodes.length - 1], w.other, area, hc);
        wallSurf[zid].push([nodes[0], area, "int"]);
        wallSurf[w.other].push([nodes[nodes.length - 1], area, "int"]);
      } else {
        const to = w.to;
        const [nodes, , rEnd] = this._chain(net, lay, area, `w${nW}`, true, false);
        this._surface(net, nodes[0], zid, area, hc);
        net.bound(nodes[nodes.length - 1], to, 1.0 / (rEnd + this._rOut(to, w) / area), w.tag ?? w.construction);
        const kind = this.boundaryKind(to) === "outdoor" ? "out" : "temp";
        (pos === "roof" ? ceilSurf : wallSurf)[zid].push([nodes[0], area, pos === "wall" ? kind : pos]);
      }
    });
    (spec.windows || []).forEach((o, nO) => {
      const area = num(this.v(o.area)), U = num(this.v(o.U ?? 1.0));
      if (area <= 0 || U <= 0) return;
      const s = net.node(`o${nO}`, 0.0);
      this._surface(net, s, o.zone, area, H_WALL);
      net.bound(s, o.to ?? "outdoor", area / Math.max(1.0 / U - R_SI, 1e-3), o.kind === "door" ? "door" : "window");
    });
    if (num(p.dU_tb) > 0) {
      for (const [zid, aEnv] of Object.entries(this.envelopeArea())) net.bound(this._air[zid], "outdoor", num(p.dU_tb) * aEnv, "thermal_bridge");
    }
    for (const d of spec.openings || []) {
      const a = this._air[d.a], b = this._air[d.b];
      const W = num(d.width), H = num(d.height);
      net.link(a, b, this.doorOpen(d) ? doorConductance(W, H, num(p.dT_door)) : num(p.door_U) * W * H);
    }
    for (const l of spec.air_links || []) net.link(this._air[l.a], this._air[l.b], num(this.v(l.G)));
    // floors; with strips > 1 (meander) each circuit segment gets its own strips of floor in series
    const heated = new Set((spec.circuits || []).flatMap((c) => c.segments.map((s) => s.zone)));
    const strips = Math.max(1, Math.trunc(num(p.strips)));
    const segByZone = {};
    for (const c of this.circuits) {
      c.segments.forEach((sg, si) => { (segByZone[sg[0]] ||= []).push([c.id, si, sg[1]]); });
    }
    const ppOf = new Map(); // "circuit|segment" -> pipe-plane nodes in flow order
    const floorTop = {}, floorPp = {};
    (spec.floors || []).forEach((fl, nF) => {
      const zid = fl.zone;
      const area = num(this.v(fl.area));
      const parts = []; // [area, key]: null = no pipes, "all" = every segment of the zone
      if (strips > 1 && zid in segByZone) {
        let used = 0.0;
        for (const [cid, si, aS] of segByZone[zid]) {
          for (let k = 0; k < strips; k++) parts.push([aS / strips, `${cid}|${si}`]);
          used += aS;
        }
        if (area - used > 0.01) parts.push([area - used, null]);
      } else parts.push([area, "all"]);
      const [above, below] = this.floorLayers(fl);
      const hc = heating && heated.has(zid) ? num(p.h_floor) : H_DOWN;
      const to = fl.to;
      parts.forEach(([aP, key], nP) => {
        const tag = `f${nF}.${nP}`;
        const [top] = this._chain(net, above, aP, tag + "a", true, true);
        this._surface(net, top[0], zid, aP, hc);
        const pp = top[top.length - 1];
        (floorTop[zid] ||= []).push([top[0], aP, "floor"]);
        (floorPp[zid] ||= []).push([pp, aP, "floor"]);
        if (key === "all") for (const [cid, si] of segByZone[zid] || []) ppOf.set(`${cid}|${si}`, [pp]);
        else if (key !== null) { if (!ppOf.has(key)) ppOf.set(key, []); ppOf.get(key).push(pp); }
        if (to && typeof to === "object") { // a ceiling of the zones below
          const [nodes, r0] = this._chain(net, below, aP, tag + "b", false, true);
          net.link(pp, nodes[0], 1.0 / r0);
          const tot = Object.values(to).reduce((s, x) => s + x, 0);
          for (const [z2, frac] of Object.entries(to)) {
            this._surface(net, nodes[nodes.length - 1], z2, aP * frac / tot, H_WALL);
            ceilSurf[z2].push([nodes[nodes.length - 1], aP * frac / tot, "ceiling"]);
          }
        } else {
          const [nodes, r0, rEnd] = this._chain(net, below, aP, tag + "b", false, false);
          net.link(pp, nodes[0], 1.0 / r0);
          net.bound(nodes[nodes.length - 1], to, 1.0 / (rEnd + this._rOut(to, fl) / aP), `floor_${to}`);
        }
      });
    });
    // floor-heating circuits: water through the segments (and strips) in series
    const circRows = new Map();
    const addTo = (mp, key, v) => mp.set(key, (mp.get(key) || 0.0) + v);
    for (const c of this.circuits) {
      const W = c.flow_lpm / 60.0 * p.rho_water / 1000.0 * p.cp_water;
      const qRow = new Map(); // "x:node" or "u:input" -> coefficient of the circuit heat
      let tIn = new Map([["u:supply", 1.0]]);
      c.segments.forEach(([, , ua, eps], si) => {
        const key = `${c.id}|${si}`;
        if (!ppOf.has(key)) throw new Error(`no floor for circuit ${c.id} segment ${si}`);
        const nodes = ppOf.get(key);
        if (!(heating && W > 0)) return;
        for (const node of nodes) {
          const e = nodes.length === 1 ? eps : 1.0 - Math.exp(-ua / nodes.length / W);
          const g = W * e;
          for (const [ref, coef] of tIn) {
            const [kind, name] = [ref[0], ref.slice(2)];
            if (kind === "x") net.termX(node, Number(name), g * coef);
            else net.termU(node, name, g * coef);
            addTo(qRow, ref, g * coef);
          }
          net.termX(node, node, -g);
          addTo(qRow, `x:${node}`, -g);
          const next = new Map();
          for (const [ref, v] of tIn) next.set(ref, (1 - e) * v);
          addTo(next, `x:${node}`, e);
          tIn = next;
        }
      });
      circRows.set(c.id, [qRow, heating && W > 0 ? tIn : null]);
    }
    // radiators: Q = g (T_in - c T_air - (1 - c) T_star), shared c : 1 - c between air and star
    const radRows = new Map();
    for (const r of this.radiators) {
      const g = r.W * r.eps, c = r.convective;
      if (!(heating && g > 0) || !(r.zone in this._air)) { radRows.set(r.id, null); continue; }
      const a = this._air[r.zone], st = this._star[r.zone];
      for (const [node, f] of [[a, c], [st, 1.0 - c]]) {
        net.termU(node, "supply_rad", f * g);
        net.termX(node, a, -f * g * c);
        net.termX(node, st, -f * g * (1.0 - c));
      }
      radRows.set(r.id, [g, c, r.eps, a, st]);
    }
    for (const g of spec.gains || []) {
      const zid = this.v(g.zone);
      if (zid in this._air) {
        const conv = num(g.convective ?? 0.5);
        net.gain(this._air[zid], g.id, conv);
        net.gain(this._star[zid], g.id, 1.0 - conv);
      }
    }
    const mats = net.matrices();
    const red = reduce(mats);
    const nFull = mats.n, m = mats.m, nd = red.nd;

    // outputs as rows over the dynamic nodes (Cy) and the inputs (Dy)
    const names = [], rows = [];
    const add = (name, weights, inputs = null) => { names.push(name); rows.push([weights, inputs || new Map()]); };
    const mean = (items) => {
      const tot = items.reduce((s, x) => s + x[1], 0.0);
      return tot > 0 ? new Map(items.map(([n, a]) => [n, a / tot])) : new Map();
    };
    for (const zid of this.zones) {
      add(`${zid}.air`, new Map([[this._air[zid], 1.0]]));
      add(`${zid}.rad`, new Map([[this._star[zid], 1.0]]));
      add(`${zid}.op`, new Map([[this._air[zid], 0.5], [this._star[zid], 0.5]]));
      if (zid in floorTop) {
        add(`${zid}.floor`, mean(floorTop[zid]));
        add(`${zid}.pipe_plane`, mean(floorPp[zid]));
      }
      const byKind = {};
      for (const k of ["out", "temp", "int"]) byKind[k] = wallSurf[zid].filter((s) => s[2] === k);
      for (const [k, items] of Object.entries(byKind)) if (items.length) add(`${zid}.wall_${k}`, mean(items));
      const main = byKind.out.length ? byKind.out : byKind.temp.length ? byKind.temp : byKind.int;
      if (main.length) add(`${zid}.wall`, mean(main));
      if (ceilSurf[zid].length) add(`${zid}.ceiling`, mean(ceilSurf[zid]));
    }
    const split = (mp) => {
      const wq = new Map(), uq = new Map();
      for (const [ref, v] of mp) (ref[0] === "x" ? wq : uq).set(ref[0] === "x" ? Number(ref.slice(2)) : ref.slice(2), v);
      return [wq, uq];
    };
    const totalQ = new Map(), totalU = new Map();
    for (const [cid, [qRow, tOut]] of circRows) {
      const [wq, uq] = split(qRow);
      add(`${cid}.Q`, wq, uq);
      for (const [k, v] of wq) addTo(totalQ, k, v);
      for (const [k, v] of uq) addTo(totalU, k, v);
      if (tOut !== null) add(`${cid}.T_return`, ...split(tOut));
      else add(`${cid}.T_return`, new Map(), new Map());
    }
    add("Q_floor", totalQ, totalU);
    const rq = new Map(), ru = new Map();
    for (const [rid, row] of radRows) {
      if (row === null) { add(`${rid}.Q`, new Map(), new Map()); add(`${rid}.T_return`, new Map(), new Map()); continue; }
      const [g, c, e, a, st] = row;
      const wq = new Map([[a, -g * c]]);
      addTo(wq, st, -g * (1.0 - c));
      add(`${rid}.Q`, wq, new Map([["supply_rad", g]]));
      const tr = new Map([[a, e * c]]);
      addTo(tr, st, e * (1.0 - c));
      add(`${rid}.T_return`, tr, new Map([["supply_rad", 1.0 - e]]));
      for (const [k, v] of wq) addTo(rq, k, v);
      addTo(ru, "supply_rad", g);
    }
    add("Q_rad", rq, ru);
    for (const tag of [...net.tags.keys()].sort()) { // heat lost to the boundaries, by kind
      const wq = new Map(), uq = new Map();
      for (const [node, inp, G] of net.tags.get(tag)) { addTo(wq, node, G); addTo(uq, inp, -G); }
      add(`loss.${tag}`, wq, uq);
    }
    const nOut = names.length;
    const Cy = new Float64Array(nOut * nd), Dy = new Float64Array(nOut * m);
    rows.forEach(([weights, inputs], r) => {
      for (const [node, w] of weights) {
        const d = red.posDyn[node];
        if (d >= 0) { Cy[r * nd + d] += w; continue; }
        const s = red.posSta[node];
        for (let j = 0; j < nd; j++) Cy[r * nd + j] += w * red.P[s * nd + j];
        for (let j = 0; j < m; j++) Dy[r * m + j] += w * red.Q[s * m + j];
      }
      for (const [inp, w] of inputs) Dy[r * m + net.inp(inp)] += w;
    });
    return {
      red, names, Cy, Dy, n: nd, nFull, nOut,
      air: Int32Array.from(this.zones, (z) => red.posDyn[this._air[z]]),
    };
  }

  // ------------------------------------------------------------ results
  get nStates() { return this.on.n; }

  // the radiators get the floor supply unless supplyRad is given
  u(T, supply = 0.0, gains = null, supplyRad = null) {
    const u = new Float64Array(this.inputs.length);
    this.boundaries.forEach((b, i) => {
      if (b in T) u[i] = num(T[b]);
      else if ("default" in this.specBoundaries[b]) u[i] = num(this.specBoundaries[b].default);
      else throw new Error(`no temperature for boundary ${b}`);
    });
    const nb = this.boundaries.length;
    u[nb] = supply;
    u[nb + 1] = supplyRad === null ? supply : supplyRad;
    this.gains.forEach((g, j) => { u[nb + 2 + j] = num((gains || {})[g] ?? 0.0); });
    return u;
  }

  steady(u, heating = true) {
    const { A, B, nd, m } = (heating ? this.on : this.off).red;
    const rhs = new Float64Array(nd);
    for (let i = 0; i < nd; i++) { let s = 0.0; for (let j = 0; j < m; j++) s += B[i * m + j] * u[j]; rhs[i] = -s; }
    return solve(A, nd, rhs, 1);
  }

  steadyAir(u, T_air, heating = false) {
    const mdl = heating ? this.on : this.off;
    const { A, B, nd, m, c } = mdl.red;
    const ia = [...mdl.air];
    const isAir = new Uint8Array(nd);
    ia.forEach((i) => { isAir[i] = 1; });
    const ir = [];
    for (let i = 0; i < nd; i++) if (!isAir[i]) ir.push(i);
    const xa = ia.map((_, k) => (typeof T_air === "number" ? T_air : num(T_air[k])));
    const rhs = new Float64Array(nd);
    for (let i = 0; i < nd; i++) { let s = 0.0; for (let j = 0; j < m; j++) s += B[i * m + j] * u[j]; rhs[i] = s; }
    const nr = ir.length, Arr = new Float64Array(nr * nr), b = new Float64Array(nr);
    ir.forEach((r, a) => {
      ir.forEach((cc, k) => { Arr[a * nr + k] = A[r * nd + cc]; });
      let s = rhs[r];
      ia.forEach((cc, k) => { s += A[r * nd + cc] * xa[k]; });
      b[a] = -s;
    });
    const xr = solve(Arr, nr, b, 1);
    const x = new Float64Array(nd);
    ia.forEach((i, k) => { x[i] = xa[k]; });
    ir.forEach((i, k) => { x[i] = xr[k]; });
    const Q = ia.map((i) => {
      let s = rhs[i];
      for (let j = 0; j < nd; j++) s += A[i * nd + j] * x[j];
      return -c[i] * s;
    });
    return [x, Q];
  }

  outputs(x, u, heating = true) {
    const { Cy, Dy, n, nOut } = heating ? this.on : this.off;
    const m = u.length, y = new Float64Array(nOut);
    for (let r = 0; r < nOut; r++) {
      let s = 0.0;
      const cr = r * n, dr = r * m;
      for (let j = 0; j < n; j++) s += Cy[cr + j] * x[j];
      for (let j = 0; j < m; j++) s += Dy[dr + j] * u[j];
      y[r] = s;
    }
    return y;
  }

  discretized(dt, heating) {
    const key = `${dt}|${heating}`;
    if (!this._disc.has(key)) {
      const red = (heating ? this.on : this.off).red;
      this._disc.set(key, discretize(red.A, red.B, red.nd, red.m, dt));
    }
    return this._disc.get(key);
  }

  // Run a scenario; the outputs are kept only at the steps listed in `keep` (all when null).
  simulate(days, dt, T, T_init, { t_on_h = 0.0, t_off_h = null, supply = [35.0, 0.0, 35.0], gains = null,
    T_out_amp = 0.0, init = "steady", out_boundary = "outdoor", keep = null, rad_supply = null } = {}) {
    const steps = Math.round(days * 86400.0 / dt);
    T = { ...T };
    const u0 = this.u(T, 0.0, {});
    let x = init === "uniform" ? new Float64Array(this.off.n).fill(num(T_init)) : this.steadyAir(u0, num(T_init), false)[0];
    const T_base = num(T[out_boundary]);
    const [Ts0, rate, Tmax] = supply.map(num);
    const want = keep ? new Set(keep) : null;
    const names = this.on.names;
    const ret = names.map((n) => n.endsWith(".T_return"));
    const out = { t_h: [], names, Y: [], heating: [], U: [], k: [], x_end: null };
    const inputsAt = (tt) => {
      const on = tt >= t_on_h * 3600.0 && (t_off_h === null || tt < t_off_h * 3600.0);
      const Td = { ...T };
      Td[out_boundary] = T_base - T_out_amp * Math.cos(2 * Math.PI * (tt / 86400.0 - 5.0 / 24.0));
      const ts = on ? Math.min(Tmax, Ts0 + rate * Math.max(0.0, tt - t_on_h * 3600.0) / 86400.0) : 0.0;
      return [on, this.u(Td, ts, gains, rad_supply === null ? null : on ? rad_supply : 0.0)];
    };
    const n = x.length, xn = new Float64Array(n);
    for (let k = 0; k <= steps; k++) {
      const t = k * dt;
      if (!want || want.has(k) || k === steps) {
        const [onNow, uNow] = inputsAt(t);
        const y = this.outputs(x, uNow, onNow);
        if (!onNow) ret.forEach((r, i) => { if (r) y[i] = NaN; });
        out.t_h.push(t / 3600.0); out.Y.push(y); out.heating.push(onNow); out.U.push(uNow); out.k.push(k);
      }
      if (k === steps) break;
      const [on, u] = inputsAt(t + 0.5 * dt); // inputs held over the step at their mid-step value
      const [Phi, Gam] = this.discretized(dt, on);
      const mm = u.length;
      for (let i = 0; i < n; i++) {
        let s = 0.0;
        const pi = i * n, gi = i * mm;
        for (let j = 0; j < n; j++) s += Phi[pi + j] * x[j];
        for (let j = 0; j < mm; j++) s += Gam[gi + j] * u[j];
        xn[i] = s;
      }
      x.set(xn);
    }
    out.x_end = x;
    return out;
  }
}

// ---------------------------------------------------------------- page API (house_web.py)
let SPEC = null;
const cache = { key: null, b: null };
const DT = 600.0; // step [s]
const MAX_POINTS = 1500;
const ZONE_OUT = ["air", "op", "floor", "wall_out", "wall_temp", "wall_int", "ceiling"];

const rnd = (v, d) => { const f = 10 ** d; return Math.round(v * f) / f; };
const r_ = (a, d = 2) => Array.from(a, (v) => (Number.isFinite(v) ? rnd(v, d) : null));
const pickKeys = (o, keys) => Object.fromEntries(keys.map((k) => [k, o[k] ?? null]));

export function load(specJson) {
  SPEC = JSON.parse(specJson);
  cache.key = null; cache.b = null;
  const wb = new Set((SPEC.walls || []).filter((w) => "to" in w && (w.position ?? "wall") === "wall").map((w) => w.to));
  return JSON.stringify({
    name: SPEC.name ?? "",
    zones: SPEC.zones,
    params: SPEC.params || {},
    boundaries: SPEC.boundaries,
    gains: SPEC.gains || [],
    circuits: (SPEC.circuits || []).map((c) => ({ id: c.id, label: c.label ?? c.id, zones: c.segments.map((s) => s.zone) })),
    plan: SPEC.plan || {},
    openings: (SPEC.openings || []).map((o) => pickKeys(o, ["id", "a", "b", "label", "width", "always_open"])),
    design: SPEC.design || {},
    wall_boundaries: [...wb].sort(),
    notes: SPEC.notes || [],
    manifolds: SPEC.manifolds || {},
    radiators: (SPEC.radiators || []).map((r) => pickKeys(r, ["id", "zone", "label", "Q_n", "n"])),
  });
}

function building(paramsJson) {
  if (cache.key !== paramsJson) {
    cache.b = new Building(SPEC, JSON.parse(paramsJson));
    cache.key = paramsJson;
  }
  return cache.b;
}

export function circuits(paramsJson) {
  const b = new Building(SPEC, JSON.parse(paramsJson));
  return JSON.stringify(b.circuits.map((c) => ({
    id: c.id, label: c.label, zones: c.zones, area: c.area, length: c.length, feed: c.feed,
    flow: c.flow_lpm, volume: c.water_volume, velocity: c.velocity, reynolds: c.reynolds,
    UA: c.UA, NTU: Number.isFinite(c.NTU) ? c.NTU : null,
  })));
}

export function design(paramsJson, designJson) {
  const b = new Building(SPEC, JSON.parse(paramsJson));
  const d = JSON.parse(designJson);
  const zones = b.designHeatLoss(num(d.T_e ?? -15.0), d.T_int ?? 20.0, d.T || {});
  const area = b.envelopeArea();
  const r1 = (o, k) => Object.fromEntries(Object.entries(o).map(([z, v]) => [z, rnd(v, k)]));
  return JSON.stringify({
    zones: Object.fromEntries(Object.entries(zones).map(([z, q]) => [z, r1(q, 1)])),
    envelope: r1(area, 2),
  });
}

export function run(paramsJson, scenarioJson) {
  const s = JSON.parse(scenarioJson);
  const radSupply = s.rad_mode === "own" ? num(s.T_rad) : null;
  // the radiators' EN 442 curve is linearised at the temperature they mostly see
  const T_lin = radSupply !== null ? radSupply : num(num(s.ramp ?? 0.0) > 0 ? s.T_max ?? s.T_supply : s.T_supply);
  const b = building(JSON.stringify({ ...JSON.parse(paramsJson), rad_T_lin: T_lin }));
  const T = Object.fromEntries(SPEC.boundaries.map((bd) => [bd.id, num(s.T[bd.id] ?? bd.default ?? 0.0)]));
  const gains = Object.fromEntries(b.gains.map((g) => [g, num((s.gains || {})[g] ?? 0.0)]));
  const steps = Math.round(num(s.days) * 86400.0 / DT);
  const n = steps + 1;
  const stride = Math.max(1, Math.ceil(n / MAX_POINTS));
  const idx = [];
  for (let k = 0; k < n; k += stride) idx.push(k);
  if (idx[idx.length - 1] !== n - 1) idx.push(n - 1);
  const r = b.simulate(num(s.days), DT, T, num(s.T_init), {
    t_on_h: num(s.t_on),
    t_off_h: s.t_off === null || s.t_off === undefined || s.t_off === "" ? null : num(s.t_off),
    supply: [num(s.T_supply), num(s.ramp ?? 0.0), num(s.T_max ?? s.T_supply)],
    gains, T_out_amp: num(s.T_out_amp ?? 0.0), init: s.init ?? "steady", keep: idx, rad_supply: radSupply,
  });
  const names = r.names;
  const col = new Map(names.map((k, i) => [k, i]));
  const series = (name, d = 2) => r_(r.Y.map((y) => y[col.get(name)]), d);
  const zones = {};
  for (const z of b.zones) {
    zones[z] = {};
    for (const k of ZONE_OUT) if (col.has(`${z}.${k}`)) zones[z][k] = series(`${z}.${k}`);
  }
  const circ = {};
  for (const c of b.circuits) circ[c.id] = { Q: series(`${c.id}.Q`, 0), T_return: series(`${c.id}.T_return`) };
  const rads = {};
  for (const rd of b.radiators) rads[rd.id] = { Q: series(`${rd.id}.Q`, 0), T_return: series(`${rd.id}.T_return`) };
  const lossCols = names.map((k, i) => [k, i]).filter(([k]) => k.startsWith("loss."));
  const losses = Object.fromEntries(lossCols.map(([k]) => [k.slice(5), series(k, 0)]));
  const iS = b.boundaries.length;
  const iOut = b.boundaries.indexOf("outdoor");
  // steady state if the last inputs stayed forever
  const uEnd = r.U[r.U.length - 1], onEnd = r.heating[r.heating.length - 1];
  const yss = b.outputs(b.steady(uEnd, onEnd), uEnd, onEnd);
  const ss = {};
  for (const z of b.zones) {
    ss[z] = {};
    for (const k of ZONE_OUT) if (col.has(`${z}.${k}`)) ss[z][k] = rnd(yss[col.get(`${z}.${k}`)], 2);
  }
  return JSON.stringify({
    t_h: r_(r.t_h, 3),
    heating: r.heating.map(Boolean),
    T_out: r_(r.U.map((u) => u[iOut >= 0 ? iOut : 0])),
    T_supply: r_(r.U.map((u, i) => (r.heating[i] ? u[iS] : NaN))),
    zones,
    circuits: circ,
    Q_floor: series("Q_floor", 0),
    radiators: rads,
    Q_rad: series("Q_rad", 0),
    Q_loss: r_(r.Y.map((y) => lossCols.reduce((acc, [, i]) => acc + y[i], 0.0)), 0),
    losses,
    steady: {
      zones: ss,
      Q_floor: Math.round(yss[col.get("Q_floor")]),
      Q_rad: Math.round(yss[col.get("Q_rad")]),
      Q_loss: Math.round(lossCols.reduce((acc, [, i]) => acc + yss[i], 0.0)),
    },
    states: b.nStates,
    dt: DT * stride,
  });
}

export { Building };
