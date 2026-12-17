"""Reward-rate functions for turning raw platform counters into bounded rewards.

The bandit model in this repository is defined for a reward with mean
``mu_i(n, t) = L_i + (U_i - L_i) * S(n**alpha - t**beta)``.  Raw counters such
as weekly views or lifetime downloads are not directly comparable across arms
of different sizes.  The helpers here convert counters into per-exposure
engagement rates (or, where no impression count exists, an explicitly
documented rate proxy).

All functions are scalar and stdlib-only so they can be used from cleaning
scripts, SQLite-backed pipelines, or unit tests without NumPy/pandas.
"""

from __future__ import annotations

from typing import Mapping

Count = int | float | None

#: Default weights when several event-count fields are supplied at once.
DEFAULT_WEIGHTS: dict[str, float] = {
    "downloads": 1.0,
    "likes": 1.0,
    "subscribers_gained": 1.0,
    "conversions": 1.0,
}


def _check_nonnegative(name: str, value: float) -> float:
    value = float(value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return value


def compute_reward(
    views: Count,
    *,
    downloads: Count = None,
    likes: Count = None,
    subscribers_gained: Count = None,
    conversions: Count = None,
    hours_viewed: Count = None,
    runtime_hours: Count = None,
    weights: Mapping[str, float] | None = None,
    smoothing: float = 0.0,
    prior_rate: float = 0.0,
    cap: float | None = 1.0,
    floor: float = 0.0,
) -> float | None:
    """Compute a bounded engagement reward rate from counters.

    Parameters
    ----------
    views:
        Exposure denominator (views / impressions / pulls).  Must be >= 0.
    downloads, likes, subscribers_gained, conversions:
        Optional event-count numerators.  Any subset may be supplied; they are
        combined as ``sum(weights[name] * count)``.  Use only counters that are
        measured over the same period and at the same granularity as ``views``.
    hours_viewed, runtime_hours:
        Alternative "completion" mode, used when no event counts are supplied:
        ``hours_viewed / runtime_hours`` is the number of full-view equivalents.
    weights:
        Optional mapping overriding :data:`DEFAULT_WEIGHTS` for event counts.
    smoothing:
        Pseudo-exposure count used to shrink noisy small-denominator rates toward
        ``prior_rate``:
        ``(events + smoothing * prior_rate) / (views + smoothing)``.
        Set to 0 for the raw ratio.  With smoothing > 0 and ``views == 0`` the
        result is ``prior_rate`` (not ``None``).
    prior_rate:
        Central rate for the smoothing prior (e.g. 0.005 for download rate).
    cap:
        Upper clip applied after smoothing.  Defaults to 1.0 because these are
        rates.  Set to ``None`` to keep an unbounded ratio.
    floor:
        Lower clip applied after smoothing.  Defaults to 0.0.

    Returns
    -------
    float or None
        ``None`` when no numerator mode is supplied, ``views`` is missing, or
        the denominator is zero with no smoothing.  Otherwise a float clipped to
        ``[floor, cap]``.

    Notes
    -----
    * Direct event counts take precedence over ``hours_viewed``/``runtime_hours``.
    * Negative counters raise ``ValueError`` rather than being silently hidden.
    * This is the generic entry point; dataset-specific wrappers below set the
      usual arguments and document the exact proxy.
    """
    if views is None:
        return None
    views_f = _check_nonnegative("views", views)
    smoothing_f = _check_nonnegative("smoothing", smoothing)
    prior_f = _check_nonnegative("prior_rate", prior_rate)
    floor_f = float(floor)
    if cap is not None:
        cap_f = float(cap)
        if cap_f < 0:
            raise ValueError(f"cap must be non-negative, got {cap!r}")
        if floor_f > cap_f:
            raise ValueError(f"floor ({floor_f}) must be <= cap ({cap_f})")
    else:
        cap_f = None

    counts = {
        "downloads": downloads,
        "likes": likes,
        "subscribers_gained": subscribers_gained,
        "conversions": conversions,
    }
    active = {k: v for k, v in counts.items() if v is not None}

    numerator: float | None = None
    if active:
        weight_map = dict(DEFAULT_WEIGHTS)
        if weights:
            weight_map.update(weights)
        numerator = 0.0
        for name, value in active.items():
            numerator += float(weight_map[name]) * _check_nonnegative(name, value)
    elif hours_viewed is not None or runtime_hours is not None:
        if hours_viewed is None or runtime_hours is None:
            raise ValueError(
                "completion mode needs both hours_viewed and runtime_hours"
            )
        hours_f = _check_nonnegative("hours_viewed", hours_viewed)
        runtime_f = _check_nonnegative("runtime_hours", runtime_hours)
        if runtime_f == 0:
            return None
        numerator = hours_f / runtime_f

    if numerator is None:
        return None

    denominator = views_f + smoothing_f
    if denominator <= 0:
        return None

    rate = (numerator + smoothing_f * prior_f) / denominator
    if rate < floor_f:
        rate = floor_f
    if cap_f is not None and rate > cap_f:
        rate = cap_f
    return float(rate)


def download_rate(views: Count, downloads: Count, **kwargs) -> float | None:
    """Downloads per view: ``downloads / views`` (e.g. Unsplash)."""
    return compute_reward(views, downloads=downloads, **kwargs)


def like_rate(views: Count, likes: Count, **kwargs) -> float | None:
    """Likes per view: ``likes / views``."""
    return compute_reward(views, likes=likes, **kwargs)


def click_rate(impressions: Count, clicks: Count, **kwargs) -> float | None:
    """Clicks per impression: ``clicks / impressions``."""
    return compute_reward(impressions, conversions=clicks, **kwargs)


def subscriber_conversion_rate(
    views: Count, subscribers_gained: Count, **kwargs
) -> float | None:
    """Subscribers gained per view (creator engagement proxy)."""
    return compute_reward(views, subscribers_gained=subscribers_gained, **kwargs)


def engagement_rate(views: Count, **components: Count) -> float | None:
    """Weighted engagement events per view.

    ``components`` are keyword arguments accepted by :func:`compute_reward`
    (``downloads``, ``likes``, ``subscribers_gained``, ``conversions``).
    Additional keyword arguments such as ``weights``, ``smoothing``,
    ``prior_rate``, ``cap`` and ``floor`` are forwarded too.
    """
    component_names = ("downloads", "likes", "subscribers_gained", "conversions")
    counts = {k: components[k] for k in component_names if k in components}
    kwargs = {k: v for k, v in components.items() if k not in component_names}
    return compute_reward(views, **counts, **kwargs)


def completion_rate(
    views: Count, hours_viewed: Count, runtime_hours: Count, **kwargs
) -> float | None:
    """Average completed fraction: ``hours_viewed / (views * runtime_hours)``."""
    return compute_reward(
        views, hours_viewed=hours_viewed, runtime_hours=runtime_hours, **kwargs
    )


def peak_normalized_rate(
    value: Count,
    reference: Count,
    *,
    cap: float | None = 1.0,
    floor: float = 0.0,
) -> float | None:
    """Scale a per-period response by an arm-level reference (e.g. peak views).

    Used when a true impression denominator is unavailable but a bounded,
    per-arm scale-invariant response is desired.  Because the bandit model has
    arm-specific ceilings ``U_i``, multiplying an arm's reward by a positive
    constant is absorbed into ``(L_i, U_i)`` and does not change ``alpha, beta``.
    """
    if value is None or reference is None:
        return None
    value_f = _check_nonnegative("value", value)
    reference_f = _check_nonnegative("reference", reference)
    if reference_f <= 0:
        return None
    rate = value_f / reference_f
    if rate < floor:
        rate = floor
    if cap is not None and rate > float(cap):
        rate = float(cap)
    return float(rate)


__all__ = [
    "DEFAULT_WEIGHTS",
    "compute_reward",
    "download_rate",
    "click_rate",
    "like_rate",
    "subscriber_conversion_rate",
    "engagement_rate",
    "completion_rate",
    "peak_normalized_rate",
]
