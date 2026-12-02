"""Command-line interface: ``python3 -m sensor_calib <command> ...``

Subcommands: ``calibrate``, ``apply``, ``filter``, ``convert``, ``demo``.
"""

from __future__ import annotations

import argparse
import math
import random
import sys

from . import __version__
from .calibration import (
    CalibrationProfile,
    LinearCalibration,
    QuadraticCalibration,
    TwoPointCalibration,
)
from .filters import apply_filter
from .io_csv import read_readings, read_reference_pairs, write_calibrated, write_column
from .units import convert as convert_unit


# ---------------------------------------------------------------------------
# calibrate
# ---------------------------------------------------------------------------

def _parse_pairs(text: str):
    xs, ys = [], []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        raw_s, sep, ref_s = chunk.partition(":")
        if not sep:
            raise ValueError(f"bad pair {chunk!r}; expected raw:ref")
        xs.append(float(raw_s))
        ys.append(float(ref_s))
    if not xs:
        raise ValueError("no reference pairs given")
    return xs, ys


def cmd_calibrate(args) -> int:
    if args.pairs:
        xs, ys = _parse_pairs(args.pairs)
    elif args.file:
        xs, ys = read_reference_pairs(args.file)
    else:
        print("error: provide --pairs or --file", file=sys.stderr)
        return 2

    model = args.model
    if model == "auto":
        model = "two_point" if len(xs) == 2 else "linear"

    if model == "two_point":
        if len(xs) != 2:
            print("error: two-point model needs exactly 2 pairs", file=sys.stderr)
            return 2
        cal = TwoPointCalibration.from_points(xs[0], ys[0], xs[1], ys[1])
        profile = CalibrationProfile.from_two_point(cal, units=args.units)
        print(f"two-point: gain={cal.gain:.6g} offset={cal.offset:.6g}")
    elif model == "linear":
        cal = LinearCalibration.fit(xs, ys)
        profile = CalibrationProfile.from_linear(cal, units=args.units)
        print(f"linear: slope={cal.slope:.6g} intercept={cal.intercept:.6g} "
              f"R^2={cal.r_squared:.6f} RSE={cal.residual_std_error:.6g} n={cal.n}")
    elif model == "quadratic":
        cal = QuadraticCalibration.fit(xs, ys)
        profile = CalibrationProfile.from_quadratic(cal, units=args.units)
        print(f"quadratic: a={cal.a:.6g} b={cal.b:.6g} c={cal.c:.6g} "
              f"R^2={cal.r_squared:.6f} RSE={cal.residual_std_error:.6g} n={cal.n}")
    else:  # pragma: no cover - argparse restricts choices
        print(f"error: unknown model {model!r}", file=sys.stderr)
        return 2

    profile.temp_alpha = args.temp_alpha
    profile.temp_ref = args.temp_ref
    profile.save(args.out)
    print(f"profile saved to {args.out}")
    return 0


# ---------------------------------------------------------------------------
# apply
# ---------------------------------------------------------------------------

def _filter_kwargs(args) -> dict:
    kwargs = {}
    if args.filter in ("moving-average", "median", "hampel"):
        kwargs["window"] = args.window
    if args.filter == "exponential":
        kwargs["alpha"] = args.alpha
    if args.filter == "hampel":
        kwargs["k"] = args.k
    return kwargs


def cmd_apply(args) -> int:
    profile = CalibrationProfile.load(args.profile)
    if args.temp_alpha is not None:
        profile.temp_alpha = args.temp_alpha
    if args.temp_ref is not None:
        profile.temp_ref = args.temp_ref

    rows = read_readings(args.input)
    raws = [r["raw"] for r in rows]
    flags = None
    if args.filter:
        raws, flags = apply_filter(args.filter, raws, **_filter_kwargs(args))

    out_rows = []
    for row, raw in zip(rows, raws):
        calibrated = profile.apply(raw, temperature=row.get("temp"))
        out_rows.append({"timestamp": row.get("timestamp", ""), "raw": raw,
                         "temp": row.get("temp"), "calibrated": calibrated})
    write_calibrated(args.output, out_rows)
    msg = f"wrote {len(out_rows)} calibrated rows to {args.output}"
    if flags is not None:
        msg += f" (hampel replaced {sum(flags)} outlier(s))"
    print(msg)
    return 0


# ---------------------------------------------------------------------------
# filter
# ---------------------------------------------------------------------------

def cmd_filter(args) -> int:
    rows = read_readings(args.input)
    values = [r[args.column] if args.column == "raw" else float(r[args.column]) for r in rows]
    filtered, flags = apply_filter(args.type, values, **_filter_kwargs_filter(args))
    write_column(args.output, rows, args.column, filtered)
    msg = f"applied {args.type} to column {args.column!r}: {len(filtered)} rows -> {args.output}"
    if flags is not None:
        msg += f" (hampel replaced {sum(flags)} outlier(s))"
    print(msg)
    return 0


def _filter_kwargs_filter(args) -> dict:
    kwargs = {}
    if args.type in ("moving-average", "median", "hampel"):
        kwargs["window"] = args.window
    if args.type == "exponential":
        kwargs["alpha"] = args.alpha
    if args.type == "hampel":
        kwargs["k"] = args.k
    return kwargs


# ---------------------------------------------------------------------------
# convert
# ---------------------------------------------------------------------------

def cmd_convert(args) -> int:
    result = convert_unit(args.value, args.from_unit, args.to_unit)
    print(f"{args.value:g} {args.from_unit} = {result:g} {args.to_unit}")
    return 0


# ---------------------------------------------------------------------------
# demo
# ---------------------------------------------------------------------------

def run_demo(seed: int = 42, n_ref: int = 12, n_test: int = 200) -> dict:
    """Synthetic sensor with known ground truth; calibrate and score.

    Ground truth: engineering value ``y = 0.5 * raw + 2``. Reference
    pairs and test readings are generated from it with Gaussian noise
    (sigma = 0.05 engineering units). Reports RMSE treating raw as
    engineering units (before) vs calibrated output (after).
    """
    rng = random.Random(seed)
    true_slope, true_intercept = 0.5, 2.0
    noise_sigma = 0.05

    ref_raws = [i * 10.0 for i in range(n_ref)]  # 0..110 raw counts
    ref_vals = [true_slope * x + true_intercept + rng.gauss(0, noise_sigma)
                for x in ref_raws]
    cal = LinearCalibration.fit(ref_raws, ref_vals)

    test_raws = [rng.uniform(0, 110) for _ in range(n_test)]
    truths = [true_slope * x + true_intercept for x in test_raws]
    measured = [t + rng.gauss(0, noise_sigma) for t in truths]

    def rmse(preds, actuals):
        return math.sqrt(sum((p - a) ** 2 for p, a in zip(preds, actuals)) / len(actuals))

    # "Before": use the raw reading as if it were already calibrated.
    # The measured engineering truth relates to raw via the true model,
    # so compare raw directly against truth for the uncalibrated error.
    before = rmse(test_raws, truths)
    # "After": apply fitted calibration to noisy raw-equivalent readings.
    noisy_raws = [(m - true_intercept) / true_slope for m in measured]
    after = rmse([cal.apply(x) for x in noisy_raws], truths)

    return {
        "true_slope": true_slope, "true_intercept": true_intercept,
        "fitted_slope": cal.slope, "fitted_intercept": cal.intercept,
        "r_squared": cal.r_squared, "residual_std_error": cal.residual_std_error,
        "rmse_before": before, "rmse_after": after,
        "n_ref": n_ref, "n_test": n_test, "noise_sigma": noise_sigma,
    }


def cmd_demo(args) -> int:
    r = run_demo(seed=args.seed)
    print("sensor-calib demo -- synthetic sensor, known ground truth")
    print(f"  true model:      y = {r['true_slope']}*raw + {r['true_intercept']}")
    print(f"  fitted model:    y = {r['fitted_slope']:.6f}*raw + {r['fitted_intercept']:.6f}")
    print(f"  reference pairs: {r['n_ref']}   test samples: {r['n_test']}   "
          f"noise sigma: {r['noise_sigma']}")
    print(f"  fit quality:     R^2 = {r['r_squared']:.6f}, "
          f"residual std error = {r['residual_std_error']:.4f}")
    print(f"  RMSE before calibration (raw used as-is): {r['rmse_before']:.4f}")
    print(f"  RMSE after calibration:                   {r['rmse_after']:.4f}")
    improvement = r["rmse_before"] / r["rmse_after"] if r["rmse_after"] else float("inf")
    print(f"  improvement: {improvement:.1f}x lower error after calibration")
    return 0


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sensor-calib",
        description="Sensor calibration and signal conditioning toolkit (stdlib only).")
    parser.add_argument("--version", action="version", version=f"sensor-calib {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("calibrate", help="fit a calibration from reference pairs")
    p.add_argument("--pairs", help='reference pairs as "raw:ref,raw:ref,..."')
    p.add_argument("--file", help="CSV file with raw,ref columns")
    p.add_argument("--model", choices=["auto", "two_point", "linear", "quadratic"],
                   default="auto", help="calibration model (default: auto)")
    p.add_argument("--units", default="", help="engineering units label, e.g. degC")
    p.add_argument("--temp-alpha", type=float, default=0.0,
                   help="temperature coefficient per degC (default 0 = off)")
    p.add_argument("--temp-ref", type=float, default=25.0,
                   help="reference temperature in degC (default 25)")
    p.add_argument("--out", default="profile.json", help="output profile JSON path")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("apply", help="apply a profile to a readings CSV")
    p.add_argument("--profile", required=True, help="calibration profile JSON")
    p.add_argument("--input", required=True, help="input CSV (timestamp,raw[,temp])")
    p.add_argument("--output", required=True, help="output CSV path")
    p.add_argument("--filter", choices=["moving-average", "median", "exponential", "hampel"],
                   help="optional filter applied to raw values before calibration")
    p.add_argument("--window", type=int, default=5, help="filter window (default 5)")
    p.add_argument("--alpha", type=float, default=0.3, help="exponential smoothing alpha")
    p.add_argument("--k", type=float, default=3.0, help="Hampel threshold k (default 3)")
    p.add_argument("--temp-alpha", type=float, default=None,
                   help="override profile temperature coefficient")
    p.add_argument("--temp-ref", type=float, default=None,
                   help="override profile reference temperature")
    p.set_defaults(func=cmd_apply)

    p = sub.add_parser("filter", help="apply a filter to a CSV column")
    p.add_argument("--input", required=True, help="input CSV")
    p.add_argument("--output", required=True, help="output CSV path")
    p.add_argument("--type", required=True,
                   choices=["moving-average", "median", "exponential", "hampel"],
                   help="filter type")
    p.add_argument("--column", default="raw", help="column to filter (default raw)")
    p.add_argument("--window", type=int, default=5, help="filter window (default 5)")
    p.add_argument("--alpha", type=float, default=0.3, help="exponential smoothing alpha")
    p.add_argument("--k", type=float, default=3.0, help="Hampel threshold k (default 3)")
    p.set_defaults(func=cmd_filter)

    p = sub.add_parser("convert", help="convert between sensor units")
    p.add_argument("value", type=float, help="value to convert")
    p.add_argument("from_unit", help="source unit (C/F/K, Pa/hPa/kPa, mV/V, ppm/%%)")
    p.add_argument("to_unit", help="target unit")
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("demo", help="synthetic sensor demo with ground-truth scoring")
    p.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    p.set_defaults(func=cmd_demo)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
