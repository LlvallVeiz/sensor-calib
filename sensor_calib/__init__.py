"""sensor-calib: sensor calibration and signal conditioning (stdlib only)."""

__version__ = "1.0.0"

from .calibration import (
    CalibrationProfile,
    LinearCalibration,
    QuadraticCalibration,
    TwoPointCalibration,
    temperature_compensate,
)
from .filters import (
    exponential_smoothing,
    hampel_filter,
    median_filter,
    moving_average,
)
from .units import convert

__all__ = [
    "__version__",
    "CalibrationProfile",
    "LinearCalibration",
    "QuadraticCalibration",
    "TwoPointCalibration",
    "temperature_compensate",
    "moving_average",
    "median_filter",
    "exponential_smoothing",
    "hampel_filter",
    "convert",
]
