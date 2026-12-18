// Runs the house model (house_engine.js) off the main thread, so the page stays responsive while it computes.
import * as engine from "./house_engine.js";

const COMMANDS = new Set(["load", "circuits", "design", "run"]);

self.onmessage = (e) => {
  const { id, cmd, args } = e.data;
  try {
    const t0 = performance.now();
    let out = "null";
    if (cmd !== "boot") {
      if (!COMMANDS.has(cmd)) throw new Error(`unknown command: ${cmd}`);
      out = engine[cmd](...(args || []));
    }
    self.postMessage({ id, ok: true, data: out, ms: performance.now() - t0 });
  } catch (err) {
    self.postMessage({ id, ok: false, error: String((err && err.message) || err) });
  }
};
