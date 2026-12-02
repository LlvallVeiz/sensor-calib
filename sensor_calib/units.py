"""Unit conversions relevant to sensors, with exact constants.

* Temperature: ``K = degC + 273.15`` (exact by SI definition),
  ``degF = degC * 9/5 + 32``.
* Pressure: ``1 hPa = 100 Pa``, ``1 kPa = 1000 Pa`` (exact SI prefixes).
* Voltage: ``1 V = 1000 mV``.
* Concentration: ``1 % = 10_000 ppm`` (percent = parts per hundred,
  ppm = parts per million, ratio = 10^6 / 10^2 = 10^4).
"""

from __future__ import annotations

KELVIN_OFFSET = 273.15

# Linear (scale-only) groups: unit -> factor to the group's base unit.
_LINEAR_GROUPS = {
    "pressure": {"Pa": 1.0, "hPa": 100.0, "kPa": 1000.0},
    "voltage": {"V": 1.0, "mV": 0.001},
    "concentration": {"ppm": 1.0, "%": 10000.0},
}

_TEMPERATURE_UNITS = {"C", "F", "K"}

# Accepted spellings -> canonical unit name.
_ALIASES = {
    "c": "C", "celsius": "C", "°c": "C", "degc": "C",
    "f": "F", "fahrenheit": "F", "°f": "F", "degf": "F",
    "k": "K", "kelvin": "K",
    "pa": "Pa", "pascal": "Pa",
    "hpa": "hPa", "kpa": "kPa",
    "v": "V", "volt": "V", "volts": "V",
    "mv": "mV", "millivolt": "mV", "millivolts": "mV",
    "ppm": "ppm",
    "%": "%", "percent": "%", "pct": "%",
}


def normalize_unit(unit: str) -> str:
    key = unit.strip().lower()
    if key in _ALIASES:
        return _ALIASES[key]
    # Preserve exact case for already-canonical units.
    for group in _LINEAR_GROUPS.values():
        if unit in group:
            return unit
    if unit in _TEMPERATURE_UNITS:
        return unit
    raise ValueError(f"unknown unit: {unit!r}")


def _to_celsius(value: float, unit: str) -> float:
    if unit == "C":
        return value
    if unit == "F":
        return (value - 32.0) * 5.0 / 9.0
    if unit == "K":
        return value - KELVIN_OFFSET
    raise ValueError(f"not a temperature unit: {unit!r}")


def _from_celsius(value: float, unit: str) -> float:
    if unit == "C":
        return value
    if unit == "F":
        return value * 9.0 / 5.0 + 32.0
    if unit == "K":
        return value + KELVIN_OFFSET
    raise ValueError(f"not a temperature unit: {unit!r}")


def convert(value: float, from_unit: str, to_unit: str) -> float:
    """Convert ``value`` between two units of the same quantity."""
    src = normalize_unit(from_unit)
    dst = normalize_unit(to_unit)
    if src == dst:
        return float(value)
    if src in _TEMPERATURE_UNITS and dst in _TEMPERATURE_UNITS:
        return _from_celsius(_to_celsius(float(value), src), dst)
    for group in _LINEAR_GROUPS.values():
        if src in group and dst in group:
            return float(value) * group[src] / group[dst]
    raise ValueError(f"cannot convert from {from_unit!r} to {to_unit!r}")


def supported_units() -> list[str]:
    units = sorted(_TEMPERATURE_UNITS)
    for group in _LINEAR_GROUPS.values():
        units.extend(sorted(group))
    return units
