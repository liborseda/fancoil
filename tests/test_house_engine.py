"""The house page computes in JavaScript (web/house_engine.js), a port of fancoil.building
and web/house_web.py, so that it needs nothing from outside its own files. Both run here
on the same house and must agree."""

import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from test_building import two_rooms

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")

sys.path.insert(0, str(ROOT / "web"))
import house_web  # noqa: E402

DRIVER = """
import * as e from %s;
let s = "";
process.stdin.on("data", (d) => { s += d; }).on("end", () => {
  const out = JSON.parse(s).map(([cmd, ...args]) => JSON.parse(e[cmd](...args)));
  process.stdout.write(JSON.stringify(out));
});
"""


def _js(calls, tmp_path):
    eng = tmp_path / "house_engine.mjs"  # .mjs: an ES module whatever the node version
    eng.write_text((ROOT / "web" / "house_engine.js").read_text())
    r = subprocess.run([NODE, "--input-type=module", "-e", DRIVER % json.dumps(eng.as_uri())],
                       input=json.dumps(calls), capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _py(calls):
    return [json.loads(getattr(house_web, cmd)(*args)) for cmd, *args in calls]


def _close(a, b, path=""):
    """Equal structure; numbers equal up to the rounding of the last digit."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), f"{path}: keys {sorted(set(a) ^ set(b))}"
        for k in a:
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), f"{path}: length"
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]")
    elif isinstance(a, bool) or a is None or isinstance(a, str):
        assert a == b, f"{path}: {a!r} != {b!r}"
    else:
        assert isinstance(b, (int, float)) and not isinstance(b, bool), f"{path}: {b!r}"
        assert math.isclose(a, b, rel_tol=1e-7, abs_tol=1.0001 * _ulp(a, b)), f"{path}: {a} != {b}"


def _ulp(a, b):
    """The unit of the last rounded digit: results are rounded to 0 to 3 decimals, and the
    two languages may round a value that lies near a half differently."""
    for d in range(4):
        if all(abs(round(v, d) - v) < 1e-9 for v in (a, b)):
            return 10.0**-d
    return 0.0  # not rounded: only the relative tolerance


SCEN = {"days": 2, "T": {"outdoor": -5.0, "ground": 8.0, "neighbour": 10.0}, "T_init": 17.0, "t_on": 6, "t_off": 30,
        "T_supply": 30.0, "ramp": 4.0, "T_max": 36.0, "T_out_amp": 3.0, "gains": {"stove": 300.0}, "init": "steady"}


@pytest.mark.parametrize("params, scen", [
    ({}, SCEN),
    ({"strips": 3, "doors": {"d1": False}, "dU_tb": 0.1, "state_factor": 0.5, "flows": {"c1": 2.0},
      "screed_k": 1.2, "air_change": 0.5, "rad_flow_lpm": 0.8},
     {**SCEN, "init": "uniform", "t_on": 0, "t_off": None, "days": 1, "rad_mode": "own", "T_rad": 55.0}),
])
def test_js_engine_matches_python(params, scen, tmp_path):
    spec = two_rooms(openings=[{"id": "d1", "a": "a", "b": "b", "width": 0.8, "height": 1.97, "label": "a–b"}],
                     radiators=[{"id": "r1", "zone": "b", "label": "towel", "Q_n": 626.0, "n": 1.2589, "convective": 0.6}])
    p = json.dumps(params)
    design = json.dumps({"T_e": -15.0, "T_int": {"a": 20.0, "b": 24.0}, "T": {"neighbour": 8.0}})
    calls = [["load", json.dumps(spec)], ["circuits", p], ["design", p, design], ["run", p, json.dumps(scen)]]
    py = _py(calls)
    js = _js(calls, tmp_path)
    for name, a, b in zip(("load", "circuits", "design", "run"), py, js):
        _close(a, b, name)
    assert py[3]["states"] > 20 and any(v for v in py[3]["Q_floor"] if v) and any(v for v in py[3]["Q_rad"] if v)


def test_single_file_page_is_self_contained(tmp_path):
    """The one-file page (build_site.py --single) must not refer to the files next to it."""
    spec, out = tmp_path / "house.json", tmp_path / "house.html"
    spec.write_text(json.dumps(two_rooms(name="</script><b>")))
    subprocess.run([sys.executable, "web/build_site.py", "--single", out, spec], check=True, cwd=Path(__file__).parents[1])
    html = out.read_text()
    assert html.count("</script>") == 1
    assert not re.search(r'house_(worker|engine)\.js"|data/dum\.json"\)|href="[a-z]+\.css"', html)
