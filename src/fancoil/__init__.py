"""fancoil: dynamic simulation of fan-coil water-to-air heat exchangers.

A Python implementation of the convection-oriented heat exchanger model of
J. Dostal and V. Havlena (ICCA 2016, CLIMA 2016, Mathematics 2021).
"""

from ._expm import expm
from .engine import ParcelCoil, StepResult
from .params import CoilParams, ConstantUA, ExtendedAirUA, PolynomialUA, PowerLawUA, dostal2021_fcu
from .reference import FVMCoil
from .simulate import Result, simulate
from .steady import SteadyState, steady_state

__all__ = [
    "CoilParams",
    "ConstantUA",
    "ExtendedAirUA",
    "FVMCoil",
    "ParcelCoil",
    "PolynomialUA",
    "PowerLawUA",
    "Result",
    "StepResult",
    "SteadyState",
    "dostal2021_fcu",
    "expm",
    "simulate",
    "steady_state",
]

__version__ = "0.1.0.dev0"
