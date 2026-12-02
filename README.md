# sensor-calib

A sensor calibration and signal conditioning toolkit written in pure
Python (standard library only — no numpy, no third-party packages).
It fits calibration models from reference measurements, applies them
to raw sensor readings in CSV files, conditions noisy signals with
classic filters, compensates for temperature drift, and converts
between common sensor units.

## Why calibrate?

A raw sensor output (ADC counts, millivolts, pulse widths) is rarely
the physical quantity you care about. Calibration maps raw readings
`x` to engineering units `y` (degC, kPa, %, ...) using reference
points measured against a trusted standard. Good calibration removes
offset and gain error; signal conditioning then removes noise and
spikes so the calibrated values are stable and trustworthy.

## Features

- **Three calibration models**
  - Two-point calibration (offset + gain from two reference points)
  - Linear regression (ordinary least squares) with R² and residual
    standard error
  - Quadratic least-squares fit for nonlinear sensors, solved via
    normal equations with a hand-written Gaussian elimination
- **Inverse conversion** (engineering units → raw) where invertible
- **Signal conditioning filters**: moving average, median filter,
  exponential smoothing, Hampel outlier detection/replacement
- **Temperature compensation** with a linear tempco model
- **Unit conversions**: °C/°F/K, Pa/hPa/kPa, mV/V, ppm/%
- **CSV I/O** for readings, **JSON** calibration profiles
- **CLI** with `calibrate`, `apply`, `filter`, `convert`, `demo`
  subcommands

## The math

### Two-point calibration

Given two reference points `(x1, y1)` and `(x2, y2)`:

```
gain   = (y2 - y1) / (x2 - x1)
offset = y1 - gain * x1
y      = gain * x + offset
```

This is exact at both reference points and is the standard field
procedure for sensors with a known linear response (e.g. calibrating
a temperature probe in ice water and boiling water).

### Linear regression (ordinary least squares)

For `N` reference pairs, OLS minimises the sum of squared residuals
`Σ (y_i − (m·x_i + b))²`. Setting the partial derivatives to zero
gives the closed form:

```
m = (N·Σxy − Σx·Σy) / (N·Σx² − (Σx)²)
b = (Σy − m·Σx) / N
```

Fit quality is reported as:

- **R²** = `1 − SS_res / SS_tot`, where `SS_res = Σ(y_i − ŷ_i)²` and
  `SS_tot = Σ(y_i − ȳ)²`. R² = 1 means a perfect fit.
- **Residual standard error** = `sqrt(SS_res / (N − 2))` — the
  typical magnitude of the fit error, in engineering units (two
  degrees of freedom are spent on `m` and `b`).

### Quadratic fit

Many sensors are mildly nonlinear (thermistors, some pressure and
gas sensors). The model `y = a·x² + b·x + c` is fitted by least
squares through the **normal equations** `(XᵀX)·[a b c]ᵀ = Xᵀy`,
where each row of `X` is `[x², x, 1]`. The resulting 3×3 system

```
[s4 s3 s2] [a]   [t2]
[s3 s2 s1] [b] = [t1]      s_p = Σ x^p ,  t_p = Σ y·x^p
[s2 s1 s0] [c]   [t0]
```

is solved with Gaussian elimination with partial pivoting,
implemented from scratch in `calibration.solve_linear_system`.

### Inverse conversion

Linear models invert directly: `x = (y − b) / m`. The quadratic
inverse solves `a·x² + b·x + (c − y) = 0` with the quadratic
formula; since a parabola is only invertible on a monotonic branch,
the non-negative root is preferred (raw readings are typically
≥ 0). Temperature compensation is not inverted.

### Filters

- **Moving average** (trailing/causal): `y[i] = mean(x[i−w+1 .. i])`.
  Simple noise reduction; smears edges and lags step changes.
- **Median filter** (centered): `y[i] = median` of the window around
  `i`. Removes impulse noise (single-sample spikes) while preserving
  edges.
- **Exponential smoothing**: `y[i] = α·x[i] + (1−α)·y[i−1]`, with
  `α ∈ (0, 1]`. A one-pole IIR filter: small α = smooth but laggy,
  α = 1 = no filtering.
- **Hampel filter**: for each sample, compute the window median `m`
  and the median absolute deviation `MAD = median(|x_j − m|)`. The
  robust scale estimate is `σ = 1.4826 · MAD` (1.4826 is the
  consistency constant making MAD estimate the standard deviation
  for normal data). Samples with `|x_i − m| > k·σ` (default
  `k = 3`) are flagged as outliers and replaced by `m`. Unlike a
  mean/std test, the Hampel filter is not fooled by the outliers
  themselves because the median and MAD are robust statistics.

### Temperature compensation

Sensor span and offset drift with temperature. The linear tempco
model used here is:

```
value_corrected = value · (1 + α · (T − T_ref))
```

where `α` is the fractional temperature coefficient per °C (e.g.
`α = 0.0002` is 200 ppm/°C, a typical span-tempco order of
magnitude for piezoresistive pressure sensors) and `T_ref` is the
temperature at which the sensor was calibrated (default 25 °C).

### Unit conversions (exact constants)

- `K = °C + 273.15` (exact by SI definition), `°F = °C · 9/5 + 32`
- `1 hPa = 100 Pa`, `1 kPa = 1000 Pa` (SI prefixes)
- `1 V = 1000 mV`
- `1 % = 10 000 ppm` (10⁶/10²)

## Usage

Requires Python 3.10+. No installation needed — run from the repo
root.

### Calibrate from reference pairs

```bash
# Two-point (ice point / boiling point style), model auto-detected
python3 -m sensor_calib calibrate --pairs "100:0,900:80" --units degC --out profile.json

# Linear regression from a CSV of reference measurements
python3 -m sensor_calib calibrate --file examples/reference_pairs.csv \
    --model linear --units degC --out profile.json

# Quadratic fit for a nonlinear sensor
python3 -m sensor_calib calibrate --pairs "0:1,10:3.1,20:9.2,30:19.1,40:33" \
    --model quadratic --out profile.json
```

The command prints the fitted coefficients and fit statistics
(R², residual standard error) and saves a JSON profile. Add
`--temp-alpha 0.0002 --temp-ref 25` to bake temperature compensation
into the profile.

### Apply a profile to readings

```bash
python3 -m sensor_calib apply --profile profile.json \
    --input examples/raw_readings.csv --output calibrated.csv

# With Hampel despiking before calibration
python3 -m sensor_calib apply --profile profile.json \
    --input examples/raw_readings.csv --output calibrated.csv \
    --filter hampel --window 7 --k 3
```

Input CSV format: `timestamp,raw,temp` (`temp` optional, enables
temperature compensation when the profile has a tempco). Output adds
a `calibrated` column.

### Filter a CSV column

```bash
python3 -m sensor_calib filter --input examples/raw_readings.csv \
    --output filtered.csv --type median --window 5
```

### Convert units

```bash
python3 -m sensor_calib convert 36.6 C F        # 36.6 C = 97.88 F
python3 -m sensor_calib convert 101325 Pa kPa   # 101325 Pa = 101.325 kPa
python3 -m sensor_calib convert 400 ppm %       # 400 ppm = 0.04 %
```

### Demo

```bash
python3 -m sensor_calib demo
```

Generates a synthetic sensor with known ground truth
(`y = 0.5·raw + 2`, Gaussian noise σ = 0.05), fits a linear
calibration from 12 reference pairs, and reports the RMSE before
(raw used as-is) vs after calibration over 200 test samples.

### Use as a library

```python
from sensor_calib import LinearCalibration, hampel_filter, convert

cal = LinearCalibration.fit([0, 100, 200], [2.0, 52.0, 102.0])
print(cal.slope, cal.intercept, cal.r_squared)
print(cal.apply(150))          # raw -> engineering units
print(cal.invert(77.0))        # engineering units -> raw

clean, flags = hampel_filter([10, 10, 500, 10, 10], window=5)
print(convert(3300, "mV", "V"))  # 3.3
```

## Project layout

```
sensor-calib/
├── sensor_calib/
│   ├── __init__.py      # public API
│   ├── __main__.py      # python3 -m sensor_calib
│   ├── calibration.py   # two-point / linear / quadratic, tempco, profiles
│   ├── filters.py       # moving average, median, exponential, Hampel
│   ├── units.py         # unit conversions with exact constants
│   ├── io_csv.py        # readings/reference CSV I/O
│   └── cli.py           # argparse CLI (calibrate/apply/filter/convert/demo)
├── tests/               # unittest suite
├── examples/            # sample reference pairs + raw readings CSVs
├── README.md
├── LICENSE              # MIT
└── .gitignore
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The suite covers two-point exactness, OLS recovery of known
slope/intercept (R² ≈ 1 on perfect data), quadratic coefficient
recovery, Gaussian elimination, all four filters (including Hampel
flagging an injected spike while leaving clean data untouched),
temperature compensation, unit-conversion round-trips, CSV
round-trips, JSON profile round-trips, and CLI smoke tests
(calibrate → apply, filter, convert, demo).

## License

MIT — see [LICENSE](LICENSE).
