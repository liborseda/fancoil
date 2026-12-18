# fancoil

Dynamic simulation of fan-coil (water-to-air) heat exchangers with the
**convection-oriented heat exchanger model**: the water is a train of
well-mixed parcels ("sausages") moving through a fixed mesh of tube-and-fin
cells, so temperature fronts travel at the water velocity without numerical
diffusion, even with a handful of parcels.

**Try it in the browser: <https://liborseda.github.io/fancoil/>**. The page runs
this package through Pyodide; no install needed.

![The browser simulator: hot water reaching a cold coil](web/screenshot.png)

Status: early development. The dry-coil engine and the browser simulator work;
wet coil (condensation) is planned.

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
