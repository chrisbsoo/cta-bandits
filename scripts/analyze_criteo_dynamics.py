#!/usr/bin/env python3
"""Advertising-recommender dynamics on the Criteo attribution dataset.

Criteo Attribution Modeling for Bidding Dataset: 16.5M ad impressions over
~31 days, 675 campaigns.  Aggregates campaign-day impressions, clicks, and
conversions; reward = clicks / impressions (or conversions / impressions);
n_cum = cumulative campaign impressions; age = days since campaign's first
observed impression (left-censored proxy).

Caveat: conversion is a 30-day-window label, so late impressions have less
follow-up time (right censoring) and mechanically look worse; click rate is
the cleaner per-impression attention reward.  Campaigns also optimize delivery
over time, so rising campaign click rate can reflect campaign learning /
optimization as well as accumulated attention.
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
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from model_fit import baseline_mse, fit_ab  # noqa: E402

RAW = REPO / "data" / "raw" / "criteo" / "criteo_attribution.tsv.gz"
OUT_JSON = REPO / "figures" / "criteo_dynamics.json"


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


def load_campaign_day():
    t0 = time.time()
    cd = defaultdict(lambda: [0, 0, 0])  # impressions, clicks, conversions
    n = 0
    ts_min = ts_max = None
    with gzip.open(RAW, "rt", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            n += 1
            ts = int(row["timestamp"])
            if ts_min is None or ts < ts_min:
                ts_min = ts
            if ts_max is None or ts > ts_max:
                ts_max = ts
            click = int(float(row["click"])) if row["click"] not in ("", "NA") else 0
            conv = int(float(row["conversion"])) if row["conversion"] not in ("", "NA") else 0
            day = ts // 86400
            arr = cd[(row["campaign"], day)]
            arr[0] += 1
            arr[1] += click
            arr[2] += conv
    by_camp = defaultdict(list)
    for (camp, d), (imp, clk, conv) in cd.items():
        by_camp[camp].append((d, imp, clk, conv))
    for c in by_camp:
        by_camp[c].sort()
    print(
        f"parsed {n:,} impressions, {len(by_camp):,} campaigns, "
        f"{len(cd):,} campaign-days ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return by_camp, {
        "impressions": n,
        "campaigns": len(by_camp),
        "campaign_days": len(cd),
        "timestamp_span_days": (ts_max - ts_min) / 86400.0,
    }


def analyze(by_camp, reward, min_days=2, min_imp=100, nbins=6):
    ridx = {"click": 2, "conversion": 3}[reward]
    eligible = []
    for c, rows in by_camp.items():
        ti = sum(r[1] for r in rows)
        if len(rows) >= min_days and ti >= min_imp:
            eligible.append((c, rows, ti))
    exp_bins = [[] for _ in range(nbins)]
    time_bins = [[] for _ in range(nbins)]
    ratios_e, ratios_t = [], []
    total_ev = total_imp = 0.0
    for c, rows, ti in eligible:
        tev = sum(r[ridx] for r in rows)
        total_ev += tev
        total_imp += ti
        base = tev / ti if ti > 0 else 0.0
        if base <= 0:
            continue
        eb = [[0.0, 0.0] for _ in range(nbins)]
        cum = 0.0
        for r in rows:
            imp = r[1]
            b = min(int(((cum + imp / 2.0) / ti) * nbins), nbins - 1)
            eb[b][0] += imp
            eb[b][1] += r[ridx]
            cum += imp
        for b in range(nbins):
            if eb[b][0] > 0:
                exp_bins[b].append((eb[b][1] / eb[b][0]) / base)
        tb = [[0.0, 0.0] for _ in range(nbins)]
        for j, r in enumerate(rows):
            b = min(int(j * nbins / len(rows)), nbins - 1)
            tb[b][0] += r[1]
            tb[b][1] += r[ridx]
        for b in range(nbins):
            if tb[b][0] > 0:
                time_bins[b].append((tb[b][1] / tb[b][0]) / base)
        e0 = [0.0, 0.0]
        e1 = [0.0, 0.0]
        cum = 0.0
        for r in rows:
            if cum < ti / 3.0:
                e0[0] += r[1]
                e0[1] += r[ridx]
            if cum >= 2.0 * ti / 3.0:
                e1[0] += r[1]
                e1[1] += r[ridx]
            cum += r[1]
        third = max(1, len(rows) // 3)
        t0s = [0.0, 0.0]
        t1s = [0.0, 0.0]
        for r in rows[:third]:
            t0s[0] += r[1]
            t0s[1] += r[ridx]
        for r in rows[-third:]:
            t1s[0] += r[1]
            t1s[1] += r[ridx]
        if e0[0] > 0 and e1[0] > 0 and e0[1] > 0 and e1[1] > 0:
            ratios_e.append((e1[1] / e1[0]) / (e0[1] / e0[0]))
        if t0s[0] > 0 and t1s[0] > 0 and t0s[1] > 0 and t1s[1] > 0:
            ratios_t.append((t1s[1] / t1s[0]) / (t0s[1] / t0s[0]))
    return {
        "reward": reward,
        "campaigns_eligible": len(eligible),
        "overall_rate": total_ev / total_imp if total_imp else 0.0,
        "exposure_curve": curve_summary(exp_bins),
        "time_curve": curve_summary(time_bins),
        "ratios": {
            "exposure": ratio_summary(ratios_e),
            "time": ratio_summary(ratios_t),
        },
    }


def fit_campaign(by_camp, reward, min_days=2, min_imp=100, max_bins=8):
    ridx = {"click": 2, "conversion": 3}[reward]
    arms = []
    for c, rows in by_camp.items():
        ti = sum(r[1] for r in rows)
        if len(rows) < min_days or ti < min_imp:
            continue
        nb = min(max_bins, len(rows))
        cum = 0.0
        fit = []
        first_d = rows[0][0]
        for bi in range(nb):
            lo = bi * len(rows) // nb
            hi = (bi + 1) * len(rows) // nb
            chunk = rows[lo:hi]
            imp = sum(r[1] for r in chunk)
            ev = sum(r[ridx] for r in chunk)
            if imp <= 0:
                continue
            cum += imp
            dbar = sum(r[0] * r[1] for r in chunk) / imp
            age = max(dbar - first_d + 1.0, 1.0)
            fit.append((math.log(max(cum, 1.0)), math.log(age), min(1.0, ev / imp), float(imp)))
        if len(fit) >= 2:
            arms.append({"key": c, "fit": fit})
    t0 = time.time()
    alpha, beta, mse = fit_ab(arms)
    base = baseline_mse(arms)
    return {
        "n_campaigns": len(arms),
        "n_rows": sum(len(a["fit"]) for a in arms),
        "alpha": alpha,
        "beta": beta,
        "mse": mse,
        "baseline_mse": base,
        "improvement_pct": 100.0 * (1.0 - mse / base) if base > 0 else 0.0,
        "alpha_above_beta": alpha > beta,
        "fit_seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit-model", action="store_true")
    ap.add_argument("--json", type=Path, default=OUT_JSON)
    args = ap.parse_args()
    by_camp, meta = load_campaign_day()
    summary = {}
    fits = {}
    for reward in ("click", "conversion"):
        summary[reward] = analyze(by_camp, reward)
        if args.fit_model:
            print(f"fitting {reward} ...", flush=True)
            fits[reward] = fit_campaign(by_camp, reward)
    result = {
        "dataset": "Criteo Attribution Modeling for Bidding Dataset",
        "panel": "campaign x day",
        "reward_definitions": {
            "click": "clicks / impressions",
            "conversion": "conversion-window label / impressions (right-censored at end of 31-day window)",
        },
        "caveat": (
            "Campaigns optimize delivery over time, so rising campaign click rate can reflect "
            "campaign learning/targeting optimization as well as accumulated attention. "
            "Conversion has a 30-day follow-up window, so late impressions are right-censored."
        ),
        "meta": meta,
        "summary": summary,
        "fit": fits if fits else None,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {args.json}")
    for reward in ("click", "conversion"):
        s = summary[reward]
        print(
            f"\n{reward.upper()}: campaigns={s['campaigns_eligible']}, "
            f"overall rate={s['overall_rate']:.5g}"
        )
        print("  exposure curve:", [round(x.get("median", 0), 3) for x in s["exposure_curve"]])
        print("  time curve:    ", [round(x.get("median", 0), 3) for x in s["time_curve"]])
        for k, r in s["ratios"].items():
            print(
                f"  {k} ratio: median={r.get('median')} q25={r.get('q25')} "
                f"q75={r.get('q75')} pct>1={r.get('pct_gt_1')} n={r.get('n')}"
            )
        if fits:
            f = fits[reward]
            print(
                f"  FIT alpha={f['alpha']:.4f} beta={f['beta']:.4f} "
                f"gain={f['improvement_pct']:.2f}% campaigns={f['n_campaigns']} "
                f"rows={f['n_rows']} fit_s={f['fit_seconds']}"
            )


if __name__ == "__main__":
    main()
