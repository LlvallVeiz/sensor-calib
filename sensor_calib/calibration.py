"""Sensor calibration models.

A calibration maps a raw sensor reading ``x`` (e.g. ADC counts, mV)
to an engineering value ``y`` (e.g. degC, kPa). Three models are
provided:

* **Two-point** -- exact line through two reference points:
  ``gain = (y2 - y1) / (x2 - x1)``, ``offset = y1 - gain * x1``,
  so ``y = gain * x + offset``.
* **Linear regression** -- ordinary least squares (OLS) line through
  ``N`` reference pairs, with R-squared and residual standard error.
* **Quadratic** -- ``y = a*x^2 + b*x + c`` fitted by least squares
  through the normal equations, solved with Gaussian elimination.

Temperature compensation uses the linear tempco model documented in
:func:`temperature_compensate`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field


# ---------------------------------------------------------------------------
# Two-point calibration
# ---------------------------------------------------------------------------

@dataclass
class TwoPointCalibration:
    """Exact line through two reference points (x1, y1) and (x2, y2)."""

    gain: float
    offset: float

    @classmethod
    def from_points(cls, x1: float, y1: float, x2: float, y2: float) -> "TwoPointCalibration":
        if x1 == x2:
            raise ValueError("two-point calibration requires x1 != x2")
        gain = (y2 - y1) / (x2 - x1)
        offset = y1 - gain * x1
        return cls(gain=gain, offset=offset)

    def apply(self, x: float) -> float:
        return self.gain * x + self.offset

    def invert(self, y: float) -> float:
        if self.gain == 0:
            raise ValueError("cannot invert a calibration with zero gain")
        return (y - self.offset) / self.gain


# ---------------------------------------------------------------------------
# Linear regression calibration (ordinary least squares)
# ---------------------------------------------------------------------------

@dataclass
class LinearCalibration:
    """OLS line ``y = slope * x + intercept`` with fit statistics.

    Least squares minimises ``sum((y_i - (m*x_i + b))^2)``. Setting the
    partial derivatives to zero gives the closed form::

        m = (N*sum(x*y) - sum(x)*sum(y)) / (N*sum(x^2) - sum(x)^2)
        b = (sum(y) - m*sum(x)) / N

    ``r_squared`` is ``1 - SS_res / SS_tot`` and ``residual_std_error``
    is ``sqrt(SS_res / (N - 2))`` (two fitted parameters consume two
    degrees of freedom); it is 0.0 when ``N <= 2``.
    """

    slope: float
    intercept: float
    r_squared: float = 1.0
    residual_std_error: float = 0.0
    n: int = 0

    @classmethod
    def fit(cls, xs, ys) -> "LinearCalibration":
        xs = [float(x) for x in xs]
        ys = [float(y) for y in ys]
        if len(xs) != len(ys):
            raise ValueError("xs and ys must have the same length")
        n = len(xs)
        if n < 2:
            raise ValueError("linear regression needs at least 2 points")
        sum_x = sum(xs)
        sum_y = sum(ys)
        sum_xx = sum(x * x for x in xs)
        sum_xy = sum(x * y for x, y in zip(xs, ys))
        denom = n * sum_xx - sum_x * sum_x
        if denom == 0:
            raise ValueError("all x values are identical; slope is undefined")
        slope = (n * sum_xy - sum_x * sum_y) / denom
        intercept = (sum_y - slope * sum_x) / n

        y_mean = sum_y / n
        ss_tot = sum((y - y_mean) ** 2 for y in ys)
        ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
        # Perfect constant-y data: ss_tot == 0; define R^2 as 1 when fit is exact.
        r_squared = 1.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot
        rse = math.sqrt(ss_res / (n - 2)) if n > 2 else 0.0
        return cls(slope=slope, intercept=intercept, r_squared=r_squared,
                   residual_std_error=rse, n=n)

    def apply(self, x: float) -> float:
        return self.slope * x + self.intercept

    def invert(self, y: float) -> float:
        if self.slope == 0:
            raise ValueError("cannot invert a calibration with zero slope")
        return (y - self.intercept) / self.slope


# ---------------------------------------------------------------------------
# Quadratic calibration via normal equations + Gaussian elimination
# ---------------------------------------------------------------------------

def solve_linear_system(matrix, vector):
    """Solve ``A z = v`` by Gaussian elimination with partial pivoting.

    ``matrix`` is a list of row lists, ``vector`` the right-hand side.
    Returns the solution list. Raises ``ValueError`` if singular.
    """
    n = len(vector)
    # Augmented matrix copy (inputs are not mutated).
    aug = [list(matrix[i]) + [float(vector[i])] for i in range(n)]

    for col in range(n):
        # Partial pivoting: swap in the row with the largest |pivot|.
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-14:
            raise ValueError("singular matrix in Gaussian elimination")
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        for row in range(col + 1, n):
            factor = aug[row][col] / pivot
            if factor == 0:
                continue
            for k in range(col, n + 1):
                aug[row][k] -= factor * aug[col][k]

    # Back substitution.
    z = [0.0] * n
    for i in range(n - 1, -1, -1):
        residual = aug[i][n] - sum(aug[i][j] * z[j] for j in range(i + 1, n))
        z[i] = residual / aug[i][i]
    return z


@dataclass
class QuadraticCalibration:
    """Quadratic ``y = a*x^2 + b*x + c`` fitted by least squares.

    Minimising ``sum((y_i - (a*x_i^2 + b*x_i + c))^2)`` leads to the
    normal equations ``(X^T X) [a b c]^T = X^T y`` where each row of
    ``X`` is ``[x^2, x, 1]``. The 3x3 system is solved with
    :func:`solve_linear_system`.
    """

    a: float
    b: float
    c: float
    r_squared: float = 1.0
    residual_std_error: float = 0.0
    n: int = 0

    @classmethod
    def fit(cls, xs, ys) -> "QuadraticCalibration":
        xs = [float(x) for x in xs]
        ys = [float(y) for y in ys]
        if len(xs) != len(ys):
            raise ValueError("xs and ys must have the same length")
        n = len(xs)
        if n < 3:
            raise ValueError("quadratic fit needs at least 3 points")
        # Power sums for X^T X and X^T y.
        s = [sum(x ** p for x in xs) for p in range(5)]          # s0..s4
        t = [sum(y * x ** p for x, y in zip(xs, ys)) for p in range(3)]  # t0..t2
        # Rows correspond to basis [x^2, x, 1]:
        #   [s4 s3 s2] [a]   [t2]
        #   [s3 s2 s1] [b] = [t1]
        #   [s2 s1 s0] [c]   [t0]
        matrix = [[s[4], s[3], s[2]], [s[3], s[2], s[1]], [s[2], s[1], s[0]]]
        a, b, c = solve_linear_system(matrix, [t[2], t[1], t[0]])

        y_mean = sum(ys) / n
        ss_tot = sum((y - y_mean) ** 2 for y in ys)
        ss_res = sum((y - (a * x * x + b * x + c)) ** 2 for x, y in zip(xs, ys))
        r_squared = 1.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot
        rse = math.sqrt(ss_res / (n - 3)) if n > 3 else 0.0
        return cls(a=a, b=b, c=c, r_squared=r_squared, residual_std_error=rse, n=n)

    def apply(self, x: float) -> float:
        return self.a * x * x + self.b * x + self.c

    def invert(self, y: float) -> float:
        """Solve ``a*x^2 + b*x + (c - y) = 0`` for x.

        A quadratic is only invertible on a monotonic branch. When two
        real roots exist the non-negative root is preferred (sensor
        raw readings are typically >= 0); otherwise the larger root
        (``-b + sqrt(disc)) / (2a)`` is returned.
        """
        if self.a == 0:
            if self.b == 0:
                raise ValueError("cannot invert a constant calibration")
            return (y - self.c) / self.b
        disc = self.b * self.b - 4 * self.a * (self.c - y)
        if disc < 0:
            raise ValueError("no real raw value maps to this engineering value")
        sqrt_disc = math.sqrt(disc)
        roots = [(-self.b + sqrt_disc) / (2 * self.a),
                 (-self.b - sqrt_disc) / (2 * self.a)]
        non_negative = [r for r in roots if r >= 0]
        return non_negative[0] if non_negative else roots[0]


# ---------------------------------------------------------------------------
# Temperature compensation
# ---------------------------------------------------------------------------

def temperature_compensate(value: float, temperature: float,
                           t_ref: float = 25.0, alpha: float = 0.0) -> float:
    """Linear tempco (temperature-coefficient) correction.

    ::

        value_corrected = value * (1 + alpha * (T - T_ref))

    ``alpha`` is the fractional temperature coefficient per degree
    (e.g. ``0.0002`` = 200 ppm/degC, a typical span tempco order of
    magnitude for piezoresistive pressure sensors). At ``T == T_ref``
    the value is unchanged.
    """
    return value * (1.0 + alpha * (temperature - t_ref))


# ---------------------------------------------------------------------------
# Serializable calibration profile
# ---------------------------------------------------------------------------

@dataclass
class CalibrationProfile:
    """A calibration model plus metadata, saved/loaded as JSON."""

    model: str  # "two_point" | "linear" | "quadratic"
    coefficients: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    units: str = ""
    temp_alpha: float = 0.0
    temp_ref: float = 25.0

    # -- constructors -------------------------------------------------------
    @classmethod
    def from_two_point(cls, cal: TwoPointCalibration, units: str = "") -> "CalibrationProfile":
        return cls(model="two_point",
                   coefficients={"gain": cal.gain, "offset": cal.offset},
                   stats={}, units=units)

    @classmethod
    def from_linear(cls, cal: LinearCalibration, units: str = "") -> "CalibrationProfile":
        return cls(model="linear",
                   coefficients={"slope": cal.slope, "intercept": cal.intercept},
                   stats={"r_squared": cal.r_squared,
                          "residual_std_error": cal.residual_std_error, "n": cal.n},
                   units=units)

    @classmethod
    def from_quadratic(cls, cal: QuadraticCalibration, units: str = "") -> "CalibrationProfile":
        return cls(model="quadratic",
                   coefficients={"a": cal.a, "b": cal.b, "c": cal.c},
                   stats={"r_squared": cal.r_squared,
                          "residual_std_error": cal.residual_std_error, "n": cal.n},
                   units=units)

    # -- use ----------------------------------------------------------------
    def _model_obj(self):
        c = self.coefficients
        if self.model == "two_point":
            return TwoPointCalibration(gain=c["gain"], offset=c["offset"])
        if self.model == "linear":
            return LinearCalibration(slope=c["slope"], intercept=c["intercept"])
        if self.model == "quadratic":
            return QuadraticCalibration(a=c["a"], b=c["b"], c=c["c"])
        raise ValueError(f"unknown calibration model: {self.model!r}")

    def apply(self, raw: float, temperature: float | None = None) -> float:
        """Raw -> engineering units, with optional temp compensation."""
        value = self._model_obj().apply(raw)
        if temperature is not None and self.temp_alpha != 0.0:
            value = temperature_compensate(value, temperature,
                                           t_ref=self.temp_ref, alpha=self.temp_alpha)
        return value

    def invert(self, value: float) -> float:
        """Engineering units -> raw (temperature compensation not inverted)."""
        return self._model_obj().invert(value)

    # -- serialization --------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CalibrationProfile":
        return cls(model=data["model"],
                   coefficients=dict(data.get("coefficients", {})),
                   stats=dict(data.get("stats", {})),
                   units=data.get("units", ""),
                   temp_alpha=float(data.get("temp_alpha", 0.0)),
                   temp_ref=float(data.get("temp_ref", 25.0)))

    def save(self, path) -> None:
        import json
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
            fh.write("\n")

    @classmethod
    def load(cls, path) -> "CalibrationProfile":
        import json
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))
