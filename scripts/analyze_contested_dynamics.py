#!/usr/bin/env python3
"""Contested-regime dynamics on the Unsplash Lite search-conversion panel.

Cohort: photos with at least 20 search-driven download conversions in 2025
(11,290 arms; 1,213,151 arm-day rows).  This is the frequently-converted
photo cohort, where daily conversion paths are dense enough to fit.

Panel and reward follow ready.sqlite's Unsplash Lite definition:
  * arm          = photo
  * reward       = daily search conversions / lifetime stats_views (capped [0,1])
  * n_cum        = cumulative 2025 search conversions
  * age          = days since photo_submitted_at
  * time         = days since photo's first conversion day
  * panel rows   = days with at least one conversion

Model fit weights each 8-chunk arm-bin by its number of conversion events
(precision weighting); empirical median curves normalize each arm by its own
weighted mean reward and summarize 12-bin exposure/time progress curves.

Result: fitted shared alpha=0.1461, beta=0.1923 (|alpha-beta|=0.046) -- a
near-diagonal, slightly time-leaning CONTESTED regime, not strongly
attention- or time-dominant.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import statistics
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from model_fit import baseline_mse, fit_ab, fit_arm_stats  # noqa: E402

READY = REPO / "data" / "ready.sqlite"
OUT_JSON = REPO / "figures" / "contested_dynamics.json"


def quantile(vals, p):
    vals = sorted(vals)
    n = len(vals)
    if n == 1:
        return vals[0]
    idx = (n - 1) * p
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (idx - lo)


def curve_summary(vals_by_bin):
    out = []
    for b, vals in enumerate(vals_by_bin, 1):
        vals = sorted(v for v in vals if v is not None and math.isfinite(v))
        if not vals:
            out.append({"bin": b, "n": 0})
        else:
            out.append(
                {
                    "bin": b,
                    "n": len(vals),
                    "median": statistics.median(vals),
                    "q25": quantile(vals, 0.25),
                    "q75": quantile(vals, 0.75),
                }
            )
    return out


def load_panel(min_conversions=20):
    conn = sqlite3.connect(f"file:{READY}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")
    rows = conn.execute(
        """
        SELECT p.arm_key, p.t, p.age, p.n_cum, p.exposure, p.events, p.reward
        FROM panel p JOIN arms a USING(arm_key)
        WHERE a.source='unsplash_lite'
        ORDER BY p.arm_key, p.t
        """
    ).fetchall()
    conn.close()
    by_arm = {}
    for key, t, age, n_cum, exp, ev, rew in rows:
        by_arm.setdefault(key, []).append(
            (
                float(t or 0),
                float(age or 0),
                float(n_cum or 0),
                float(exp or 0),
                float(ev or 0),
                float(rew) if rew is not None else 0.0,
            )
        )
    for key in by_arm:
        by_arm[key].sort(key=lambda r: r[0])
    eligible = []
    for key, rs in by_arm.items():
        total_conv = sum(r[4] for r in rs)
        if total_conv >= min_conversions and len(rs) >= 2:
            eligible.append((key, rs))
    return by_arm, eligible, len(rows)


def analyze(eligible, nbins=12):
    exp_bins = [[] for _ in range(nbins)]
    time_bins = [[] for _ in range(nbins)]
    seconds = []
    for key, rs in eligible:
        weights = [max(r[3], 1.0) for r in rs]  # lifetime views snapshot
        sw = sum(weights)
        base = sum(r[5] * w for r, w in zip(rs, weights)) / sw if sw > 0 else 0.0
        if base <= 0:
            continue
        total_exp = sum(r[3] for r in rs)
        if total_exp <= 0:
            continue
        eb = [[0.0, 0.0] for _ in range(nbins)]
        cum = 0.0
        for r, w in zip(rs, weights):
            frac = (cum + r[3] / 2.0) / total_exp
            b = min(int(frac * nbins), nbins - 1)
            eb[b][0] += r[3]
            eb[b][1] += r[5] * r[3]
            cum += r[3]
        for b in range(nbins):
            if eb[b][0] > 0:
                exp_bins[b].append((eb[b][1] / eb[b][0]) / base)
        tb = [[0.0, 0.0] for _ in range(nbins)]
        for j, r in enumerate(rs):
            b = min(int(j * nbins / len(rs)), nbins - 1)
            tb[b][0] += r[3]
            tb[b][1] += r[5] * r[3]
        for b in range(nbins):
            if tb[b][0] > 0:
                time_bins[b].append((tb[b][1] / tb[b][0]) / base)
    return {
        "series_eligible": len(eligible),
        "series_nonzero": sum(1 for vals in exp_bins[0] if vals is not None),
        "exposure_curve": curve_summary(exp_bins),
        "time_curve": curve_summary(time_bins),
    }


def fit_cohort(eligible, max_bins=8):
    arms = []
    for key, rs in eligible:
        nb = min(max_bins, len(rs))
        fit = []
        cum = 0.0
        first_age = rs[0][1]
        for bi in range(nb):
            lo = bi * len(rs) // nb
            hi = (bi + 1) * len(rs) // nb
            ch = rs[lo:hi]
            if not ch:
                continue
            wts = [max(r[3], 1.0) for r in ch]
            sw = sum(wts)
            if sw <= 0:
                continue
            nbar = sum(r[2] * w for r, w in zip(ch, wts)) / sw
            abar = sum(r[1] * w for r, w in zip(ch, wts)) / sw
            y = sum(r[5] * w for r, w in zip(ch, wts)) / sw
            ev_weight = float(max(1.0, sum(r[4] for r in ch)))  # precision weight
            fit.append(
                (
                    math.log(max(nbar, 1.0)),
                    math.log(max(abar, 1.0)),
                    min(1.0, max(0.0, y)),
                    ev_weight,
                )
            )
        if len(fit) >= 2:
            arms.append({"key": key, "fit": fit})
    t0 = time.time()
    alpha, beta, mse = fit_ab(arms)
    base = baseline_mse(arms)
    Ls = []
    Us = []
    for arm in arms:
        _sse, _w, L, U = fit_arm_stats(arm["fit"], alpha, beta)
        Ls.append(L)
        Us.append(U)
    return {
        "n_photos": len(arms),
        "n_rows": sum(len(a["fit"]) for a in arms),
        "alpha": alpha,
        "beta": beta,
        "L_med": statistics.median(Ls),
        "U_med": statistics.median(Us),
        "mse": mse,
        "baseline_mse": base,
        "improvement_pct": 100.0 * (1.0 - mse / base) if base > 0 else 0.0,
        "alpha_beta_gap": abs(alpha - beta),
        "fit_seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", type=Path, default=OUT_JSON)
    ap.add_argument("--min-conversions", type=int, default=20)
    args = ap.parse_args()
    t0 = time.time()
    _by_arm, eligible, total_rows = load_panel(args.min_conversions)
    print(
        f"Unsplash Lite contested cohort: {len(eligible):,} photos with "
        f">={args.min_conversions} conversions ({total_rows:,} panel rows); "
        f"computing 12-bin curves and fit ...",
        flush=True,
    )
    summary = analyze(eligible)
    fit = fit_cohort(eligible)
    result = {
        "dataset": "Unsplash Lite (search-driven photo conversions)",
        "cohort": f"photos with >= {args.min_conversions} 2025 search conversions",
        "panel": "photo x conversion-day",
        "reward": "daily search conversions / lifetime stats_views (cap [0,1])",
        "caveat": (
            "Panel includes only days with >=1 conversion; exposure denominator "
            "is a lifetime stats_views snapshot (constant per photo); photo age is "
            "days since submission; n_cum is cumulative 2025 search conversions. "
            "Near-diagonal exponents make this a contested-regime cohort, not a "
            "clean recommendation-CTR benchmark."
        ),
        "summary": summary,
        "fit": fit,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"wrote {args.json}\n"
        f"  alpha={fit['alpha']:.4f} beta={fit['beta']:.4f} "
        f"|alpha-beta|={fit['alpha_beta_gap']:.4f} "
        f"gain={fit['improvement_pct']:.2f}% "
        f"L_med={fit['L_med']:.4g} U_med={fit['U_med']:.4g} "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
