#!/usr/bin/env python3
"""Long-form OTT dynamics on ContentWise Impressions (series-week panel).

ContentWise direct-link impressions are recommendation slates with a linked
interaction (so at least one recommended series was interacted with).  Each
slate contains a list of recommended series; we expand it to series-slot
impressions and count a series as engaged when it is among the unique
interacted series for that recommendation_id.  Interactions supply the only
available timestamps (first interaction time is used as the slate time).

Reward = series engagements / series recommendation-slot impressions per
series-week.  n_cum = cumulative series slot impressions.  Age is a
left-censored proxy: weeks since the series' first observed slot + 1.

Caveat: direct-link impressions are conditional on the slate generating an
interaction (non-direct-link impressions have no timestamp); click rates are
therefore biased upward and this is a temporal/engagement dynamics diagnostic,
not an unbiased CTR benchmark.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from model_fit import baseline_mse, fit_ab  # noqa: E402

RAW = REPO / "data" / "raw" / "contentwise"
OUT_JSON = REPO / "figures" / "contentwise_dynamics.json"


def quantile(vals, p):
    vals = sorted(vals)
    n = len(vals)
    if n == 1:
        return vals[0]
    idx = (n - 1) * p
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (idx - lo)


def ratio_summary(vals):
    vals = sorted(v for v in vals if v is not None and math.isfinite(v))
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "median": statistics.median(vals),
        "q25": quantile(vals, 0.25),
        "q75": quantile(vals, 0.75),
        "pct_gt_1": 100.0 * sum(x > 1.0 for x in vals) / len(vals),
    }


def curve_summary(vals_by_bin):
    out = []
    for b, vals in enumerate(vals_by_bin, 1):
        vals = sorted(vals)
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


def load_series_week():
    t0 = time.time()
    imp = {}
    with gzip.open(
        RAW / "impressions-direct-link.csv.gz", "rt", newline="", encoding="utf-8"
    ) as fh:
        for row in csv.DictReader(fh):
            rid = int(row["recommendation_id"])
            s = row["recommended_series_list"].strip()
            if s.startswith("["):
                s = s[1:-1]
            imp[rid] = [int(x) for x in s.split()]
    print(f"impressions: {len(imp):,} slates ({time.time() - t0:.1f}s)", flush=True)

    rec_series = {}
    rec_ts = {}
    with gzip.open(
        RAW / "interactions.csv.gz", "rt", newline="", encoding="utf-8"
    ) as fh:
        for row in csv.DictReader(fh):
            rid = int(row["recommendation_id"])
            if rid == -1:
                continue
            ts = int(row["utc_ts_milliseconds"])
            sid = int(row["series_id"])
            if rid not in rec_ts or ts < rec_ts[rid]:
                rec_ts[rid] = ts
            rec_series.setdefault(rid, set()).add(sid)
    print(
        f"linked interactions: {len(rec_series):,} rec ids ({time.time() - t0:.1f}s)",
        flush=True,
    )

    min_ts = min(rec_ts.values())
    max_ts = max(rec_ts.values())
    sw = defaultdict(lambda: [0, 0])  # impressions, engagements
    total_slots = total_engaged = 0
    for rid, series_list in imp.items():
        ts = rec_ts.get(rid)
        if ts is None:
            continue
        week = int((ts - min_ts) // (7 * 86400000))
        engaged = rec_series.get(rid, set())
        for sid in series_list:
            arr = sw[(sid, week)]
            arr[0] += 1
            total_slots += 1
            if sid in engaged:
                arr[1] += 1
                total_engaged += 1
    by_series = defaultdict(list)
    for (sid, week), (imp_, eng_) in sw.items():
        by_series[sid].append((week, imp_, eng_))
    for sid in by_series:
        by_series[sid].sort()
    range_info = {
        "first_interaction_utc": datetime.fromtimestamp(
            min_ts / 1000, tz=timezone.utc
        ).isoformat(),
        "last_interaction_utc": datetime.fromtimestamp(
            max_ts / 1000, tz=timezone.utc
        ).isoformat(),
        "span_days": (max_ts - min_ts) / 86400000.0,
    }
    return by_series, {
        "n_slates": len(imp),
        "n_series_with_slots": len(by_series),
        "panel_series_week_rows": len(sw),
        "total_slot_impressions": total_slots,
        "total_engaged_slot_impressions": total_engaged,
        "overall_engagement_rate": total_engaged / total_slots if total_slots else 0.0,
        **range_info,
    }


def analyze(by_series, *, min_weeks=2, min_impressions=20, nbins=6):
    eligible = []
    for sid, rows in by_series.items():
        ti = sum(r[1] for r in rows)
        if len(rows) >= min_weeks and ti >= min_impressions:
            eligible.append((sid, rows, ti))
    exp_bins = [[] for _ in range(nbins)]
    time_bins = [[] for _ in range(nbins)]
    ratios_e = []
    ratios_t = []
    n_nonzero = 0
    for sid, rows, ti in eligible:
        total_c = sum(r[2] for r in rows)
        base = total_c / ti if ti > 0 else 0.0
        if base <= 0:
            continue
        n_nonzero += 1
        eb = [[0.0, 0.0] for _ in range(nbins)]
        cum = 0.0
        for r in rows:
            imp = r[1]
            b = min(int(((cum + imp / 2.0) / ti) * nbins), nbins - 1)
            eb[b][0] += imp
            eb[b][1] += r[2]
            cum += imp
        for b in range(nbins):
            if eb[b][0] > 0:
                exp_bins[b].append((eb[b][1] / eb[b][0]) / base)
        tb = [[0.0, 0.0] for _ in range(nbins)]
        for j, r in enumerate(rows):
            b = min(int(j * nbins / len(rows)), nbins - 1)
            tb[b][0] += r[1]
            tb[b][1] += r[2]
        for b in range(nbins):
            if tb[b][0] > 0:
                time_bins[b].append((tb[b][1] / tb[b][0]) / base)
        e0 = [0.0, 0.0]
        e1 = [0.0, 0.0]
        cum = 0.0
        for r in rows:
            if cum < ti / 3.0:
                e0[0] += r[1]
                e0[1] += r[2]
            if cum >= 2.0 * ti / 3.0:
                e1[0] += r[1]
                e1[1] += r[2]
            cum += r[1]
        third = max(1, len(rows) // 3)
        t0s = [0.0, 0.0]
        t1s = [0.0, 0.0]
        for r in rows[:third]:
            t0s[0] += r[1]
            t0s[1] += r[2]
        for r in rows[-third:]:
            t1s[0] += r[1]
            t1s[1] += r[2]
        if e0[0] > 0 and e1[0] > 0 and e0[1] > 0 and e1[1] > 0:
            ratios_e.append((e1[1] / e1[0]) / (e0[1] / e0[0]))
        if t0s[0] > 0 and t1s[0] > 0 and t0s[1] > 0 and t1s[1] > 0:
            ratios_t.append((t1s[1] / t1s[0]) / (t0s[1] / t0s[0]))
    return {
        "series_total": len(by_series),
        "series_eligible": len(eligible),
        "series_nonzero": n_nonzero,
        "min_weeks": min_weeks,
        "min_impressions": min_impressions,
        "exposure_curve": curve_summary(exp_bins),
        "time_curve": curve_summary(time_bins),
        "ratios": {
            "exposure": ratio_summary(ratios_e),
            "time": ratio_summary(ratios_t),
        },
    }, eligible


def fit_panel(eligible, max_bins=8):
    arms = []
    for sid, rows, ti in eligible:
        nb = min(max_bins, len(rows))
        cum = 0.0
        fit = []
        first_week = rows[0][0]
        for bi in range(nb):
            lo = bi * len(rows) // nb
            hi = (bi + 1) * len(rows) // nb
            chunk = rows[lo:hi]
            imp = sum(r[1] for r in chunk)
            eng = sum(r[2] for r in chunk)
            if imp <= 0:
                continue
            cum += imp
            wbar = sum(r[0] * r[1] for r in chunk) / imp
            age = max(wbar - first_week + 1.0, 1.0)
            y = min(1.0, max(0.0, eng / imp))
            fit.append((math.log(max(cum, 1.0)), math.log(age), y, float(imp)))
        if len(fit) >= 2:
            arms.append({"key": sid, "fit": fit})
    t0 = time.time()
    alpha, beta, mse = fit_ab(arms)
    base = baseline_mse(arms)
    return {
        "n_series": len(arms),
        "n_rows": sum(len(a["fit"]) for a in arms),
        "alpha": alpha,
        "beta": beta,
        "mse": mse,
        "baseline_mse": base,
        "improvement_pct": 100.0 * (1.0 - mse / base) if base > 0 else 0.0,
        "alpha_below_beta": alpha < beta,
        "fit_seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit-model", action="store_true")
    ap.add_argument("--json", type=Path, default=OUT_JSON)
    args = ap.parse_args()
    by_series, meta = load_series_week()
    summary, eligible = analyze(by_series)
    result = {
        "dataset": "ContentWise Impressions (long-form OTT movie/TV series)",
        "panel": "series x week",
        "reward": "engaged series-slot impressions / series-slot impressions",
        "caveat": (
            "Direct-link impressions are conditional on the recommendation slate "
            "generating an interaction; non-direct-link impressions have no timestamp. "
            "Series age is a left-censored proxy (weeks since first observed + 1)."
        ),
        "meta": meta,
        "summary": summary,
    }
    if args.fit_model:
        print(f"fitting {len(eligible):,} eligible series ...", flush=True)
        result["fit"] = fit_panel(eligible)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {args.json}")
    print("meta:", meta)
    print(
        f"series eligible {summary['series_eligible']:,}/{summary['series_total']:,}, "
        f"nonzero {summary['series_nonzero']:,}"
    )
    print("exposure curve:", [round(x.get("median", 0), 3) for x in summary["exposure_curve"]])
    print("time curve:    ", [round(x.get("median", 0), 3) for x in summary["time_curve"]])
    for k, r in summary["ratios"].items():
        print(
            f"{k} ratio: median={r.get('median')} q25={r.get('q25')} "
            f"q75={r.get('q75')} pct>1={r.get('pct_gt_1')} n={r.get('n')}"
        )
    if "fit" in result:
        f = result["fit"]
        print(
            f"FIT alpha={f['alpha']:.4f} beta={f['beta']:.4f} "
            f"gain={f['improvement_pct']:.2f}% series={f['n_series']} "
            f"rows={f['n_rows']} fit_s={f['fit_seconds']}"
        )


if __name__ == "__main__":
    main()
