"""CSV input/output for sensor readings.

Input format (header required)::

    timestamp,raw,temp
    2026-12-02T09:00:00,512.3,24.8
    ...

``timestamp`` and ``raw`` are required; ``temp`` (ambient/sensor
temperature, degC) is optional and enables temperature compensation.
Output adds a ``calibrated`` column (and keeps the input columns).
"""

from __future__ import annotations

import csv


def read_readings(path) -> list[dict]:
    """Read a readings CSV into a list of dicts.

    Each row: ``{"timestamp": str, "raw": float, "temp": float|None}``
    plus any extra columns preserved as strings.
    """
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError("CSV file is empty (no header row)")
        fields = [f.strip() for f in reader.fieldnames]
        if "raw" not in fields:
            raise ValueError("CSV must have a 'raw' column")
        for line_no, row in enumerate(reader, start=2):
            if row.get("raw") in (None, ""):
                continue  # skip blank lines
            try:
                raw = float(row["raw"])
            except ValueError:
                raise ValueError(f"line {line_no}: raw value {row['raw']!r} is not a number")
            temp = None
            if row.get("temp") not in (None, ""):
                try:
                    temp = float(row["temp"])
                except ValueError:
                    raise ValueError(f"line {line_no}: temp value {row['temp']!r} is not a number")
            entry = dict(row)
            entry["timestamp"] = row.get("timestamp", "")
            entry["raw"] = raw
            entry["temp"] = temp
            rows.append(entry)
    return rows


def read_reference_pairs(path) -> tuple[list[float], list[float]]:
    """Read a calibration CSV with ``raw`` and ``ref`` columns."""
    xs, ys = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or "raw" not in reader.fieldnames or "ref" not in reader.fieldnames:
            raise ValueError("reference CSV must have 'raw' and 'ref' columns")
        for line_no, row in enumerate(reader, start=2):
            if row.get("raw") in (None, ""):
                continue
            try:
                xs.append(float(row["raw"]))
                ys.append(float(row["ref"]))
            except ValueError:
                raise ValueError(f"line {line_no}: non-numeric raw/ref value")
    if not xs:
        raise ValueError("reference CSV contains no data rows")
    return xs, ys


def write_calibrated(path, rows) -> None:
    """Write rows (dicts with timestamp/raw/temp/calibrated) to CSV."""
    fieldnames = ["timestamp", "raw", "temp", "calibrated"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "timestamp": row.get("timestamp", ""),
                "raw": row["raw"],
                "temp": "" if row.get("temp") is None else row["temp"],
                "calibrated": row["calibrated"],
            })


def write_column(path, rows, column: str, values) -> None:
    """Write rows back with one numeric column replaced by ``values``."""
    if len(rows) != len(values):
        raise ValueError("values length must match rows length")
    fieldnames = ["timestamp", "raw", "temp", column] if column != "raw" else ["timestamp", "raw", "temp"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row, value in zip(rows, values):
            out = {
                "timestamp": row.get("timestamp", ""),
                "raw": value if column == "raw" else row["raw"],
                "temp": "" if row.get("temp") is None else row["temp"],
            }
            if column != "raw":
                out[column] = value
            writer.writerow(out)
