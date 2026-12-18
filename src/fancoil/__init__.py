"""fancoil: dynamic simulation of water-to-air heat emitters.

A Python implementation of the convection-oriented ("moving parcel") heat
exchanger model of J. Dostal and V. Havlena (ICCA 2016, CLIMA 2016,
Mathematics 2021), with three devices on one core:

* fan coils (`ParcelCoil`), as in the papers;
* panel radiators (`Radiator`), with the Korado RADIK catalogue (`korado`);
* floor-heating circuits (`FloorLoop`, `FloorSpec`);

and a linear multi-zone house model with floor heating (`Building`), fast
enough to run in a browser.

`fancoil.core` holds the device-independent exchanger and depends on NumPy
only. `fancoil.modelica` holds ports of Modelica Buildings Library models used
for cross-checking.
"""

from ._expm import expm
from .building import Building
from .engine import ParcelCoil, StepResult
from .floor import COVERINGS, MATERIALS, PIPES, FloorLoop, FloorSpec, Pipe
from .params import CoilParams, ConstantUA, ExtendedAirUA, PolynomialUA, PowerLawUA, dostal2021_fcu
from .radiator import Radiator, RadiatorSpec, en442_output, korado, korado_catalogue, korado_lines
from .reference import FVMCoil
from .simulate import Result, simulate
from .steady import SteadyState, steady_state

__all__ = [
    "Building",
    "COVERINGS",
    "CoilParams",
    "ConstantUA",
    "ExtendedAirUA",
    "FVMCoil",
    "FloorLoop",
    "FloorSpec",
    "MATERIALS",
    "PIPES",
    "ParcelCoil",
    "Pipe",
    "PolynomialUA",
    "PowerLawUA",
    "Radiator",
    "RadiatorSpec",
    "Result",
    "StepResult",
    "SteadyState",
    "dostal2021_fcu",
    "en442_output",
    "expm",
    "korado",
    "korado_catalogue",
    "korado_lines",
    "simulate",
    "steady_state",
]

__version__ = "0.1.0.dev0"
