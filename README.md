# fancoil

Dynamic simulation of water heat emitters (fan coils, panel radiators, floor
heating) with the **convection-oriented heat exchanger model**: the water is a
train of well-mixed parcels ("sausages") moving through a fixed mesh of body
cells, so temperature fronts travel at the water velocity without numerical
diffusion, even with a handful of parcels.

**Try it in the browser: <https://liborseda.github.io/fancoil/>**. The page runs
this package through Pyodide; no install needed.

![The browser simulator: hot water reaching a cold coil](web/screenshot.png)

Status: early development. Working: the dry fan coil (with the browser
simulator), panel radiators with the Korado RADIK catalogue, and floor-heating
circuits, all on one core and checked against the Modelica Buildings Library.
Planned: wet coil (condensation).

## Origin

The model was published by Jiří Dostál and Vladimír Havlena (Czech Technical
University / Honeywell Prague Laboratory):

- J. Dostál, V. Havlena, *Convection Oriented Heat Exchanger Model*, IEEE ICCA 2016,
  doi:10.1109/ICCA.2016.7505301
- J. Dostál, V. Prajzner, V. Havlena, *Convection Oriented Heat Exchanger Model –
  Identification*, CLIMA 2016, Aalborg
- J. Dostál, V. Havlena, *Mixed Mesh Finite Volume Method for 1D Hyperbolic Systems
  with Application to Plug-Flow Heat Exchangers*, Mathematics 9(20) 2609, 2021,
  doi:10.3390/math9202609 — MATLAB code: <https://github.com/dostaji4/MMFVM-HX-Model>

This package is an independent Python implementation. The discretisation,
the steady-state correction and the default fan-coil parameters follow the
MIT-licensed MATLAB code (see `LICENSE`).

Differences from the original:

- the parcel-train phase is part of the state, so steps can end anywhere
  between two parcel shifts and zero water flow needs no fallback model;
- the entering parcel fills from the inlet and the exiting parcel drains at
  the outlet face, so the outlet temperature is continuous in time and stays
  right while the valve is closed;
- the published air-side polynomial is used unchanged between 250 and
  450 m³/h and extended outside it (air capacity limit at low flow, free
  convection at fan off, a V^0.6 power law above), because the raw
  polynomial rises again below its minimum at 257 m³/h;
- optional second-order Magnus integration of each segment;
- plain NumPy (no SciPy), so the engine can run in the browser via Pyodide.

## Quick start

```python
import numpy as np
import fancoil as fc

params = fc.dostal2021_fcu()
coil = fc.ParcelCoil(params, n_parcels=20)
coil.reset(T_water=30.0)

t = np.arange(0, 300.0, 1.0)
res = fc.simulate(coil, t, m_w=100/3600, V_a=450/3600, T_wi=np.where(t < 100, 60.0, 70.0), T_ai=30.0)
print(res.Q[-1], res.T_wo[-1])
```

## Package layout

| Module | What it is |
|---|---|
| `fancoil.core` | The device-independent moving-parcel exchanger: water parcels over M body cells, each cell a small thermal network of K nodes, heat to S sinks, the exact steady state, layer discretisation. Depends on NumPy only and imports nothing else from the package, so it can become a package of its own. |
| `fancoil.engine`, `params`, `steady`, `simulate` | The fan coil of the papers (`ParcelCoil`, `dostal2021_fcu`). |
| `fancoil.radiator` | Panel radiators (`Radiator`, `RadiatorSpec`, `korado`). |
| `fancoil.floor` | Floor-heating circuits (`FloorLoop`, `FloorSpec`, material, covering and pipe presets). |
| `fancoil.building` | A linear multi-zone house with floor heating (`Building`), described by a JSON spec. |
| `fancoil.reference` | A finite-volume fan-coil model for comparison. |
| `fancoil.modelica` | Python ports of Modelica Buildings Library models and a reader for its reference results, for cross-checking. |

## Radiators

```python
import fancoil as fc

spec = fc.korado(22, 600, 1000)          # Korado RADIK VK 22/600/1000: Q_N 1679 W, n 1.3353
rad = fc.Radiator(spec)
st = rad.reset_steady(m_w=0.03, T_supply=55.0, T_air=20.0)
step = rad.advance(60.0, m_w=0.03, T_supply=55.0, T_air=20.0)   # Q, Q_conv, Q_rad, T_return
```

The water runs through M strips of steel; each strip gives heat to the room
air and to the mean radiant temperature with the EN 442 law applied locally,
as in `RadiatorEN442_2` of the Modelica Buildings Library. The coefficient is
calibrated so that the model gives the catalogue output at 75/65/20 °C; at
other temperatures it stays within 2 % of the catalogue's EN 442 figures.

`fc.korado(type, height, length, line=...)` covers all 53 product lines of
Korado's RADIK output calculator (1505 type/height ratings, types 10 to 33;
`fc.korado_lines()` lists them). The data, the nominal output per metre and
the exponent *n*, were extracted from Korado's freely distributed calculator
workbook with `dev/extract_korado.py` (the workbook itself is not in this
repository); the vertical radiators have no output data there. Water content,
steel mass and radiant fraction are not in the calculator: they are estimated
from the panel construction and flagged in `spec.info["estimated"]`; pass the
data-sheet values to override them, e.g. `fc.korado(22, 600, 1000,
water_volume=5.8, mass=28.0)`.

## Floor heating

```python
import fancoil as fc

spec = fc.FloorSpec(
    area=15.0,                     # m2 served by the circuit
    pipe="PE-Xa 16x2",             # or fc.Pipe(name, d_out, wall, k)
    spacing=0.15,                  # m
    screed="cement screed",        # or "anhydrite screed", or fc.core.Material(...)
    screed_thickness=0.065,        # m, the pipes lie at its bottom
    covering="ceramic tiles",      # "none", "stone", "vinyl", "laminate", "engineered wood", "carpet", or layers
    insulation="EPS",              # "XPS", "PIR", "mineral wool", or a Material
    insulation_thickness=0.05,     # m
)
loop = fc.FloorLoop(spec)
print(loop.steady_state(m_w=0.05, T_supply=35.0, T_air=20.0).Q / spec.area, "W/m2")
```

The pipe length defaults to area / spacing (`pipe_length` overrides it); a
structure below the insulation (`below`) and the boundary under it (`R_below`,
or a room below with `below_surface=True`) can be added. Water to pipe plane:
convection in the pipe (laminar to turbulent), the pipe wall and the
"fictitious" resistance of the active layer (ISO 11855 / TRNSYS Type 56). The
layers are discretised as in the Modelica Buildings Library. The surface
gives heat to the room with the EN 1264 base characteristic, split into a
convective and a radiative part, or with free convection and radiation
(`surface="detailed"`). Meander and spiral layouts give the same model: heat
flow along the floor between neighbouring pipe runs is neglected.

## A whole house

`fancoil.building` simulates a house room by room: each room is an air node
and a radiant node, walls, roofs and floors are layered RC chains, windows and
doors are U values, open doorways and the stairwell exchange air, and the
floor-heating circuits run through the rooms in series. With the water flows
fixed the model is linear, so it is discretised once, exactly (one matrix
exponential), and a 10-minute step is one matrix-vector product: a week of a
15-room house with about 500 temperatures takes a fraction of a second.

```python
import json
import fancoil as fc

b = fc.Building(json.load(open("house.json")), {"spacing": 0.10, "flow_lpm": 2.0})
r = b.simulate(days=7, dt=600, T={"outdoor": -5.0, "ground": 8.0}, T_init=12.0,
               supply=(35.0, 0.0, 35.0))      # start, ramp K/day, maximum
print(r["names"][:5], r["Y"][-1, :5])
```

The spec lists zones, walls (layers or a named construction), windows,
openings, floors (layers above and below the pipe plane), circuits (segments
through the zones) and boundaries; any number in it can be written as
`"$name"` and is then taken from the parameters (pipe spacing and diameter,
screed, coverings, insulation thicknesses, flows, ...). The module docstring
lists the simplifications. Checked against `FloorLoop`: a slab split into 10
strips in series gives the same heat within 0.1 %, and the surface warms up
within about 0.1 K (`tests/test_building.py`). One isothermal slab per room
(a spiral layout, the default) gives about 10 % less heat than a meander.

`web/house.html` is a Czech page for it: scenario (outdoor and initial
temperatures, when the heating starts, supply temperature and ramp, flows per
circuit), the house parameters, floor plans coloured by air, floor, wall or
ceiling temperature over time, charts per room, clickable doors, and the
design heat loss of every room (EN 12831, simplified: `design_heat_loss`,
with ventilation and a thermal-bridge surcharge). The page computes in
JavaScript, with `web/house_engine.js`, a port of `fancoil.building` that
`tests/test_house_engine.py` checks against the Python (needs node), so it
loads nothing from other sites. It is not on the public site, since a house
description is private: `python web/build_site.py --house DIR house.json`
writes it with the house into DIR, to host where only its owner can open it
(without house.json the page asks for the file and keeps it in the browser).
`python web/build_site.py --single house.html house.json` writes the same page as
one file that opens from a disk, offline.

## Validation

- `notebooks/01_dry_coil_validation.ipynb`: the fan coil against the
  published results and a finite-volume model.
- `notebooks/02_radiator_and_floor.ipynb`: radiators against the Korado
  catalogue; the radiator and a heated slab against the Modelica Buildings
  Library (Dymola reference results of `RadiatorEN442_2` and of
  `RadiantSlabs.Examples.StepResponseFiniteDifference`): the slab's outlet
  water within 0.02 K, heat to the room within 1.5 W of 152 W.
- `tests/`: steady states as fixed points, energy balances, all catalogue
  radiators, and the Modelica comparisons.

The Modelica reference results in `validation/modelica_buildings/` are copies
from the [Modelica Buildings Library](https://github.com/lbl-srg/modelica-buildings)
(BSD-style licence, reproduced there). The radiator law, the active-layer
resistance, the layer discretisation and the free-convection correlations
follow that library.

## Browser simulator

A bar above the coil starts, pauses and resets the run (to the coil at air
temperature, or to the exact steady state), sets the speed up to "Max", and shows
the simulated time and what is running. Nothing moves until you press Start, and
scenarios stop at their end. *What happens if…* runs a step test: from steady
state one input steps at 10 s, the run stops once heat output and outlet
temperatures have settled within 2 %, and a table reports when each reached 10 %
and 63 % of its change, when it settled, any overshoot, and a first-order fit
(gain, time constant, dead time) of the heat output. Earlier tests stay listed for
comparison.

The page also lets you set inputs as clean steps (typed values, slider moves applied on
release, fan-speed buttons), start from the exact steady state, see the temperature
profile along the tube against the exact steady-state profile, and run a second
model alongside (more or fewer parcels, correction off, or a finite-volume grid).
The heat-transfer coefficients can be changed too: the water-side UA as a power law
in water flow, the air-side UA as the published curve rescaled or as a power law,
plus free convection with the fan off. Both UA curves are plotted against the
published ones, with the current operating point marked.

`web/` holds the page. `web/build_site.py` assembles it with the package sources
into `_site/`, and the `Pages` workflow publishes that to GitHub Pages on every
push to `main`. To preview locally:

```bash
python web/build_site.py && python -m http.server -d _site 8000
```

then open <http://localhost:8000>. Pyodide is loaded from cdn.jsdelivr.net.

## Development

```bash
uv venv && uv pip install -e ".[dev]"
pytest
```

`dev/extract_korado.py` (needs `openpyxl`) rebuilds
`src/fancoil/data/korado_radik.json` from Korado's calculator workbook.
