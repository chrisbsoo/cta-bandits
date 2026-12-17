#!/usr/bin/env python3
"""Exploratory item-level dynamics on MIND-small (news) and RetailRocket.

These are comparison datasets for the KuaiRand short-video author panel:
  * MIND-small: explicit news impression lists -> clicked/not-clicked.
  * RetailRocket: e-commerce view/add-to-cart/transaction events.

For each dataset, items are aggregated to item x time-bin panels; per-item
dynamics are summarized with normalized exposure/time bins and first/last-third
ratios; a pooled S(n^alpha - age^beta) with per-item L,U is fitted on eligible
items.  Raw caches are expected under data/raw/ (git-ignored).
"""

from __future__ import annotations

import argparse
import csv
import datetime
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

RAW = REPO / "data" / "raw"
OUT_JSON = REPO / "figures" / "other_recommenders_dynamics.json"
MIND_DIR = RAW / "mind_small" / "MINDsmall_train"
RR_EVENTS = RAW / "retailrocket" / "events.csv"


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


def summarize_series(by_item, min_bins, min_exposure, nbins=6, value_fn=None):
    """by_item: key -> sorted list of (time_index, exposure, events_or_value)."""
    eligible = []
    total_imp = total_ev = 0.0
    for k, rows in by_item.items():
        ti = sum(r[1] for r in rows)
        if len(rows) >= min_bins and ti >= min_exposure:
            eligible.append((k, rows, ti))
    exp_bins = [[] for _ in range(nbins)]
    time_bins = [[] for _ in range(nbins)]
    ratios_e = []
    ratios_t = []
    n_nonzero = 0
    for k, rows, ti in eligible:
        vals = [r[2] if value_fn is None else value_fn(r) for r in rows]
        tev = sum(vals)
        total_imp += ti
        total_ev += tev
        base = tev / ti
        if base <= 0:
            continue
        n_nonzero += 1
        eb = [[0.0, 0.0] for _ in range(nbins)]
        cum = 0.0
        for r, ev in zip(rows, vals):
            imp = r[1]
            b = min(int(((cum + imp / 2.0) / ti) * nbins), nbins - 1)
            eb[b][0] += imp
            eb[b][1] += ev
            cum += imp
        for b in range(nbins):
            if eb[b][0] > 0:
                exp_bins[b].append((eb[b][1] / eb[b][0]) / base)
        tb = [[0.0, 0.0] for _ in range(nbins)]
        for j, (r, ev) in enumerate(zip(rows, vals)):
            b = min(int(j * nbins / len(rows)), nbins - 1)
            tb[b][0] += r[1]
            tb[b][1] += ev
        for b in range(nbins):
            if tb[b][0] > 0:
                time_bins[b].append((tb[b][1] / tb[b][0]) / base)
        e0 = [0.0, 0.0]
        e1 = [0.0, 0.0]
        cum = 0.0
        for r, ev in zip(rows, vals):
            imp = r[1]
            if cum < ti / 3.0:
                e0[0] += imp
                e0[1] += ev
            if cum >= 2.0 * ti / 3.0:
                e1[0] += imp
                e1[1] += ev
            cum += imp
        third = max(1, len(rows) // 3)
        t0 = [0.0, 0.0]
        t1 = [0.0, 0.0]
        for r, ev in zip(rows[:third], vals[:third]):
            t0[0] += r[1]
            t0[1] += ev
        for r, ev in zip(rows[-third:], vals[-third:]):
            t1[0] += r[1]
            t1[1] += ev
        if e0[0] > 0 and e1[0] > 0 and e0[1] > 0 and e1[1] > 0:
            ratios_e.append((e1[1] / e1[0]) / (e0[1] / e0[0]))
        if t0[0] > 0 and t1[0] > 0 and t0[1] > 0 and t1[1] > 0:
            ratios_t.append((t1[1] / t1[0]) / (t0[1] / t0[0]))
    return {
        "items_total": len(by_item),
        "items_eligible": len(eligible),
        "items_nonzero": n_nonzero,
        "overall_rate": total_ev / total_imp if total_imp else 0.0,
        "exposure_curve": curve_summary(exp_bins),
        "time_curve": curve_summary(time_bins),
        "ratios": {
            "exposure": ratio_summary(ratios_e),
            "time": ratio_summary(ratios_t),
        },
    }, eligible


def fit_item_panel(eligible, max_bins=8):
    arms = []
    for k, rows, ti in eligible:
        nb = min(max_bins, len(rows))
        cum = 0.0
        fit = []
        first_t = rows[0][0]
        for bi in range(nb):
            lo = bi * len(rows) // nb
            hi = (bi + 1) * len(rows) // nb
            chunk = rows[lo:hi]
            imp = sum(r[1] for r in chunk)
            ev = sum(r[2] for r in chunk)
            if imp <= 0:
                continue
            cum += imp
            tbar = sum(r[0] * r[1] for r in chunk) / imp
            age = max(tbar - first_t + 1.0, 1.0)
            y = min(1.0, max(0.0, ev / imp))
            fit.append((math.log(max(cum, 1.0)), math.log(age), y, float(imp)))
        if len(fit) >= 2:
            arms.append({"key": k, "fit": fit})
    t0 = time.time()
    alpha, beta, mse = fit_ab(arms)
    base = baseline_mse(arms)
    return {
        "n_items": len(arms),
        "n_rows": sum(len(a["fit"]) for a in arms),
        "alpha": alpha,
        "beta": beta,
        "mse": mse,
        "baseline_mse": base,
        "improvement_pct": 100.0 * (1.0 - mse / base) if base > 0 else 0.0,
        "alpha_below_beta": alpha < beta,
        "fit_seconds": round(time.time() - t0, 1),
    }


def analyze_mind(fit_model=False):
    t0 = time.time()
    base_epoch = datetime.datetime(2019, 11, 9).timestamp()
    art_bin = defaultdict(lambda: [0, 0])
    with (MIND_DIR / "behaviors.tsv").open(newline="", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            tstr = parts[2]
            imps = parts[4]
            dt = datetime.datetime.strptime(tstr, "%m/%d/%Y %I:%M:%S %p")
            b = int((dt.timestamp() - base_epoch) // (6 * 3600))
            for tok in imps.split():
                if "-" not in tok:
                    continue
                nid, cb = tok.rsplit("-", 1)
                arr = art_bin[(nid, b)]
                arr[0] += 1
                arr[1] += 1 if cb == "1" else 0
    by_item = defaultdict(list)
    for (nid, b), (imp, clk) in art_bin.items():
        by_item[nid].append((b, imp, clk))
    for nid in by_item:
        by_item[nid].sort()
    print(
        f"MIND parsed: {len(by_item):,} articles, {len(art_bin):,} article-6h bins "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )
    summary, eligible = summarize_series(
        by_item, min_bins=2, min_exposure=20, nbins=6
    )
    out = {
        "dataset": "MIND-small (Microsoft News, news recommendation)",
        "panel": "article x 6-hour impression bins",
        "reward": "click rate = clicks / impressions",
        "time_unit": "6-hour bins",
        "criteria": {"min_bins": 2, "min_impressions": 20},
        "summary": summary,
    }
    if fit_model:
        print(
            f"MIND fitting {len(eligible):,} eligible articles ...", flush=True
        )
        out["fit"] = fit_item_panel(eligible)
    return out


def analyze_retailrocket(fit_model=False):
    t0 = time.time()
    item_day = defaultdict(lambda: [0, 0, 0])  # views, cart, transaction
    base_day = None
    with RR_EVENTS.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ts = int(row["timestamp"])
            d = ts // 86400000
            if base_day is None:
                base_day = d
            arr = item_day[(int(row["itemid"]), d - base_day)]
            ev = row["event"]
            if ev == "view":
                arr[0] += 1
            elif ev == "addtocart":
                arr[1] += 1
            elif ev == "transaction":
                arr[2] += 1
    by_item = defaultdict(list)
    for (item, day), (v, c, t) in item_day.items():
        # conversion event count = add-to-cart + transaction
        by_item[item].append((day, v, c + t))
    for item in by_item:
        by_item[item].sort()
    print(
        f"RetailRocket parsed: {len(by_item):,} items, {len(item_day):,} item-days "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )
    summary, eligible = summarize_series(
        by_item, min_bins=5, min_exposure=20, nbins=6
    )
    out = {
        "dataset": "RetailRocket e-commerce recommender events",
        "panel": "item x day view/event bins",
        "reward": "(addtocart + transaction) / views",
        "time_unit": "days",
        "criteria": {"min_bins": 5, "min_impressions": 20},
        "summary": summary,
    }
    if fit_model:
        print(
            f"RetailRocket fitting {len(eligible):,} eligible items ...", flush=True
        )
        out["fit"] = fit_item_panel(eligible)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["mind", "retailrocket", "all"], default="all")
    ap.add_argument("--fit-model", action="store_true")
    ap.add_argument("--json", type=Path, default=OUT_JSON)
    args = ap.parse_args()
    result = {}
    if args.dataset in ("all", "mind"):
        result["mind"] = analyze_mind(args.fit_model)
    if args.dataset in ("all", "retailrocket"):
        result["retailrocket"] = analyze_retailrocket(args.fit_model)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {args.json}")
    for name, res in result.items():
        s = res["summary"]
        print(
            f"\n{name}: items eligible {s['items_eligible']:,}/{s['items_total']:,}, "
            f"nonzero {s['items_nonzero']:,}, rate={s['overall_rate']:.5g}"
        )
        print("  exposure curve:", [round(x.get("median", 0), 3) for x in s["exposure_curve"]])
        print("  time curve:    ", [round(x.get("median", 0), 3) for x in s["time_curve"]])
        for k, r in s["ratios"].items():
            print(
                f"  {k} ratio: median={r.get('median')} q25={r.get('q25')} "
                f"q75={r.get('q75')} pct>1={r.get('pct_gt_1')} n={r.get('n')}"
            )
        if "fit" in res:
            f = res["fit"]
            print(
                f"  FIT alpha={f['alpha']:.4f} beta={f['beta']:.4f} "
                f"gain={f['improvement_pct']:.2f}% items={f['n_items']} "
                f"rows={f['n_rows']} fit_s={f['fit_seconds']}"
            )


if __name__ == "__main__":
    main()
