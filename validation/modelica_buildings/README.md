# Reference results from the Modelica Buildings Library

These files are copies of regression results that the Modelica Buildings
Library keeps for its own examples (simulated with Dymola), taken from
https://github.com/lbl-srg/modelica-buildings at commit
1a17eb2381d930f954f36fa9a9f2548a2d64fb5d
(`Buildings/Resources/ReferenceResults/Dymola/`). They are redistributed
under the library's licence, reproduced in [LICENSE.txt](LICENSE.txt).

| File | Example model |
|---|---|
| `Buildings_Fluid_HeatExchangers_Radiators_Examples_RadiatorEN442_2.txt` | `Buildings.Fluid.HeatExchangers.Radiators.Examples.RadiatorEN442_2`: a 500 W radiator (40/30/20 °C) starts cold at 20 °C with nominal flow of 40 °C water; after one hour the flow stops. |
| `Buildings_Fluid_HeatExchangers_RadiantSlabs_Examples_StepResponseFiniteDifference.txt` | `Buildings.Fluid.HeatExchangers.RadiantSlabs.Examples.StepResponseFiniteDifference`: a 10 m² slab with pipes at 0.2 m spacing, at 20 °C; after 12 h, 0.167 kg/s of 25 °C water flows for 12 h. |
| `Buildings_Fluid_HeatExchangers_RadiantSlabs_Examples_StepResponseEpsilonNTU.txt` | the same with the epsilon-NTU pipe model |

Each file stores the start and end time and 101 equidistant samples per
variable (temperatures in K, heat flows in W, positive into the component).
`fancoil.modelica.read_reference()` reads them; the notebook
`notebooks/02_radiator_and_floor.ipynb` and `tests/test_emitters.py` compare
this package's models with them.
