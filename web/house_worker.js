// Runs Pyodide and fancoil off the main thread, so the page stays responsive while it computes.
const PYODIDE_VERSION = "314.0.8";
const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
let mod = null;

const progress = (text) => self.postMessage({ progress: text });

async function boot() {
  progress("Načítám Python…");
  const { loadPyodide } = await import(PYODIDE_URL + "pyodide.mjs");
  const py = await loadPyodide({ indexURL: PYODIDE_URL });
  progress("Načítám NumPy…");
  await py.loadPackage("numpy");
  progress("Načítám fancoil…");
  const base = new URL(".", self.location.href);
  const manifest = await (await fetch(new URL("py/manifest.json", base))).json();
  const root = "/home/pyodide/fcweb";
  py.FS.mkdirTree(`${root}/fancoil`);
  await Promise.all(manifest.files.map(async (f) => {
    const r = await fetch(new URL(`py/${f}`, base));
    if (!r.ok) throw new Error(`nelze stáhnout py/${f} (${r.status})`);
    py.FS.mkdirTree(`${root}/${f.split("/").slice(0, -1).join("/")}`);
    py.FS.writeFile(`${root}/${f}`, await r.text());
  }));
  py.runPython(`import sys\nif "${root}" not in sys.path: sys.path.insert(0, "${root}")`);
  mod = py.pyimport("house_web");
}

let booting = null;
self.onmessage = async (e) => {
  const { id, cmd, args } = e.data;
  try {
    if (!booting) booting = boot();
    await booting;
    const t0 = performance.now();
    const out = cmd === "boot" ? "null" : mod[cmd](...(args || []));
    self.postMessage({ id, ok: true, data: out, ms: performance.now() - t0 });
  } catch (err) {
    self.postMessage({ id, ok: false, error: String((err && err.message) || err) });
  }
};
