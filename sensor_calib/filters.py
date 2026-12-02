"""Signal conditioning filters for sensor time series.

All filters take and return plain ``list[float]`` and preserve length,
so they can be chained and applied column-wise to CSV data.
"""

from __future__ import annotations

import statistics


def moving_average(data, window: int = 3) -> list[float]:
    """Trailing (causal) moving average.

    ``y[i] = mean(x[max(0, i-window+1) .. i])`` -- the first samples
    average fewer points, so the output has the same length as the
    input. A causal filter is what a real-time sensor pipeline can
    actually compute (no future samples needed).
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    out = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        segment = data[start:i + 1]
        out.append(sum(segment) / len(segment))
    return out


def median_filter(data, window: int = 3) -> list[float]:
    """Centered median filter (window shrinks at the edges).

    Excellent at removing impulse (salt-and-pepper) noise while
    preserving edges, unlike a moving average which smears them.
    """
    if window < 1 or window % 2 == 0:
        raise ValueError("window must be a positive odd integer")
    half = window // 2
    out = []
    for i in range(len(data)):
        start = max(0, i - half)
        end = min(len(data), i + half + 1)
        out.append(float(statistics.median(data[start:end])))
    return out


def exponential_smoothing(data, alpha: float = 0.3) -> list[float]:
    """Exponentially weighted moving average (single-pole IIR).

    ``y[0] = x[0]`` and ``y[i] = alpha*x[i] + (1-alpha)*y[i-1]``.
    ``alpha`` in (0, 1]: 1 means no smoothing, small values smooth
    heavily but lag behind step changes.
    """
    if not (0 < alpha <= 1):
        raise ValueError("alpha must be in (0, 1]")
    if not data:
        return []
    out = [float(data[0])]
    for x in data[1:]:
        out.append(alpha * x + (1 - alpha) * out[-1])
    return out


def hampel_filter(data, window: int = 7, k: float = 3.0):
    """Hampel outlier detection and replacement.

    For each sample, take a centered window, compute its median ``m``
    and the median absolute deviation ``MAD = median(|x_j - m|)``.
    The robust scale estimate is ``sigma = 1.4826 * MAD`` (1.4826 is
    the consistency constant that makes MAD an unbiased estimator of
    the standard deviation for normally distributed data). A sample
    with ``|x_i - m| > k * sigma`` is flagged as an outlier and
    replaced by ``m``. If ``MAD == 0`` any deviation from the median
    is flagged.

    Returns ``(filtered, flags)`` where ``flags[i]`` is True when
    sample ``i`` was replaced.
    """
    if window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd integer >= 3")
    if k <= 0:
        raise ValueError("k must be positive")
    half = window // 2
    filtered = []
    flags = []
    for i in range(len(data)):
        start = max(0, i - half)
        end = min(len(data), i + half + 1)
        segment = data[start:end]
        med = float(statistics.median(segment))
        mad = float(statistics.median([abs(v - med) for v in segment]))
        sigma = 1.4826 * mad
        deviation = abs(data[i] - med)
        is_outlier = deviation > 0 if sigma == 0 else deviation > k * sigma
        if is_outlier:
            filtered.append(med)
            flags.append(True)
        else:
            filtered.append(float(data[i]))
            flags.append(False)
    return filtered, flags


# Registry used by the CLI: name -> (function, needs_flags)
FILTERS = {
    "moving-average": moving_average,
    "median": median_filter,
    "exponential": exponential_smoothing,
    "hampel": hampel_filter,
}


def apply_filter(name: str, data, **kwargs):
    """Apply a named filter; returns (filtered, flags_or_None)."""
    if name not in FILTERS:
        raise ValueError(f"unknown filter {name!r}; choose from {sorted(FILTERS)}")
    if name == "hampel":
        return hampel_filter(data, **kwargs)
    return FILTERS[name](data, **kwargs), None
