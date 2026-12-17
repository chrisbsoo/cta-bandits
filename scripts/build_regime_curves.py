#!/usr/bin/env python3
"""Build 12-bin empirical dynamics curves for the five regime-field graphs.

Reads the exploratory raw caches / ready.sqlite plus the existing fitted
parameter summaries and writes figures/regime_curves.json, used by
scripts/plot_regime_graphs.py.

Fields:
  ads         Criteo campaign clicks / impressions (attention-dominant)
  contested   Unsplash Lite frequently-converted searches (contested)
  news        MIND-small article clicks / impressions (time-dominant)
  longform    ContentWise series engagements / slot impressions (time-dominant)
  shortvideo  KuaiRand-Pure standard-feed author clicks / impressions (time-dominant)

Each arm is normalized by its own mean reward; curves summarize the median
(and IQR) across arms in 12 cumulative-exposure-progress bins and 12
elapsed-time-progress bins.  No cross-arm reward averaging is used for the
normalization.
"""

from __future__ import annotations

import csv
import datetime
import gzip
import json
import math
import sqlite3
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
RAW = REPO / "data" / "raw"
FIG = REPO / "figures"
READY = REPO / "data" / "ready.sqlite"
OUT_JSON = FIG / "regime_curves.json"

NBINS = 12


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


def curves_from_arms(by_arm, eligible, *, nbins=NBINS):
    """rows per arm = (time, exposure, events); reward = events / exposure."""
    exp_bins = [[] for _ in range(nbins)]
    time_bins = [[] for _ in range(nbins)]
    for key, rows, total_exp in eligible:
        total_ev = sum(r[2] for r in rows)
        if total_exp <= 0 or total_ev <= 0:
            continue
        base = total_ev / total_exp
        eb = [[0.0, 0.0] for _ in range(nbins)]
        cum = 0.0
        for r in rows:
            imp = r[1]
            if imp <= 0:
                continue
            b = min(int(((cum + imp / 2.0) / total_exp) * nbins), nbins - 1)
            eb[b][0] += imp
            eb[b][1] += r[2]
            cum += imp
        for b in range(nbins):
            if eb[b][0] > 0:
                exp_bins[b].append((eb[b][1] / eb[b][0]) / base)
        tb = [[0.0, 0.0] for _ in range(nbins)]
        for j, r in enumerate(rows):
            if r[1] <= 0:
                continue
            b = min(int(j * nbins / len(rows)), nbins - 1)
            tb[b][0] += r[1]
            tb[b][1] += r[2]
        for b in range(nbins):
            if tb[b][0] > 0:
                time_bins[b].append((tb[b][1] / tb[b][0]) / base)
    return {"exposure": curve_summary(exp_bins), "time": curve_summary(time_bins)}


def load_ads():
    t0 = time.time()
    cd = defaultdict(lambda: [0, 0])  # impressions, clicks
    with gzip.open(RAW / "criteo" / "criteo_attribution.tsv.gz", "rt", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            day = int(row["timestamp"]) // 86400
            click = int(float(row["click"])) if row["click"] not in ("", "NA") else 0
            arr = cd[(row["campaign"], day)]
            arr[0] += 1
            arr[1] += click
    by_arm = defaultdict(list)
    for (camp, day), (imp, clk) in cd.items():
        by_arm[camp].append((day, imp, clk))
    for k in by_arm:
        by_arm[k].sort()
    eligible = []
    for k, rows in by_arm.items():
        ti = sum(r[1] for r in rows)
        if len(rows) >= 2 and ti >= 100:
            eligible.append((k, rows, ti))
    print(f"ads: parsed {len(cd):,} campaign-days, {len(eligible):,} eligible ({time.time()-t0:.1f}s)", flush=True)
    return curves_from_arms(by_arm, eligible)


def load_news():
    t0 = time.time()
    base_epoch = datetime.datetime(2019, 11, 9).timestamp()
    art_bin = defaultdict(lambda: [0, 0])
    with (RAW / "mind_small" / "MINDsmall_train" / "behaviors.tsv").open(newline="", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            dt = datetime.datetime.strptime(parts[2], "%m/%d/%Y %I:%M:%S %p")
            b = int((dt.timestamp() - base_epoch) // (6 * 3600))
            for tok in parts[4].split():
                if "-" not in tok:
                    continue
                nid, cb = tok.rsplit("-", 1)
                arr = art_bin[(nid, b)]
                arr[0] += 1
                arr[1] += 1 if cb == "1" else 0
    by_arm = defaultdict(list)
    for (nid, b), (imp, clk) in art_bin.items():
        by_arm[nid].append((b, imp, clk))
    for k in by_arm:
        by_arm[k].sort()
    eligible = []
    for k, rows in by_arm.items():
        ti = sum(r[1] for r in rows)
        if len(rows) >= 2 and ti >= 20:
            eligible.append((k, rows, ti))
    print(f"news: parsed {len(by_arm):,} articles, {len(eligible):,} eligible ({time.time()-t0:.1f}s)", flush=True)
    return curves_from_arms(by_arm, eligible)


def load_longform():
    t0 = time.time()
    imp = {}
    with gzip.open(RAW / "contentwise" / "impressions-direct-link.csv.gz", "rt", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rid = int(row["recommendation_id"])
            s = row["recommended_series_list"].strip()
            if s.startswith("["):
                s = s[1:-1]
            imp[rid] = [int(x) for x in s.split()]
    rec_series = {}
    rec_ts = {}
    with gzip.open(RAW / "contentwise" / "interactions.csv.gz", "rt", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rid = int(row["recommendation_id"])
            if rid == -1:
                continue
            ts = int(row["utc_ts_milliseconds"])
            sid = int(row["series_id"])
            if rid not in rec_ts or ts < rec_ts[rid]:
                rec_ts[rid] = ts
            rec_series.setdefault(rid, set()).add(sid)
    min_ts = min(rec_ts.values())
    sw = defaultdict(lambda: [0, 0])
    for rid, series_list in imp.items():
        ts = rec_ts.get(rid)
        if ts is None:
            continue
        week = int((ts - min_ts) // (7 * 86400000))
        engaged = rec_series.get(rid, set())
        for sid in series_list:
            arr = sw[(sid, week)]
            arr[0] += 1
            if sid in engaged:
                arr[1] += 1
    by_arm = defaultdict(list)
    for (sid, week), (i, e) in sw.items():
        by_arm[sid].append((week, i, e))
    for k in by_arm:
        by_arm[k].sort()
    eligible = []
    for k, rows in by_arm.items():
        ti = sum(r[1] for r in rows)
        if len(rows) >= 2 and ti >= 20:
            eligible.append((k, rows, ti))
    print(f"longform: parsed {len(by_arm):,} series, {len(eligible):,} eligible ({time.time()-t0:.1f}s)", flush=True)
    return curves_from_arms(by_arm, eligible)


def load_shortvideo():
    t0 = time.time()
    conn = sqlite3.connect(f"file:{READY}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")
    rows = conn.execute(
        """
        SELECT p.arm_key, p.t, p.exposure, p.events
        FROM panel p JOIN arms a USING(arm_key)
        WHERE a.instance_id='kuairand:standard'
        ORDER BY p.arm_key, p.t
        """
    ).fetchall()
    conn.close()
    by_arm = defaultdict(list)
    for key, t, exp, ev in rows:
        by_arm[key].append((float(t or 0), float(exp or 0), float(ev or 0)))
    for k in by_arm:
        by_arm[k].sort()
    eligible = []
    for k, rows in by_arm.items():
        ti = sum(r[1] for r in rows)
        if len(rows) >= 5 and ti >= 10:
            eligible.append((k, rows, ti))
    print(f"shortvideo: parsed {len(by_arm):,} authors, {len(eligible):,} eligible ({time.time()-t0:.1f}s)", flush=True)
    return curves_from_arms(by_arm, eligible)


def main():
    params = json.loads((FIG / "regime_params.json").read_text())
    criteo = json.loads((FIG / "criteo_dynamics.json").read_text())
    others = json.loads((FIG / "other_recommenders_dynamics.json").read_text())
    cw = json.loads((FIG / "contentwise_dynamics.json").read_text())
    kr = json.loads((FIG / "kuairand_author_dynamics.json").read_text())
    contested = json.loads((FIG / "contested_dynamics.json").read_text())

    out = {}
    for key, loader, fit_gain in [
        ("ads", load_ads, criteo["fit"]["click"]["improvement_pct"]),
        ("news", load_news, others["mind"]["fit"]["improvement_pct"]),
        ("longform", load_longform, cw["fit"]["improvement_pct"]),
        ("shortvideo", load_shortvideo, kr["fit"]["standard"]["improvement_pct"]),
    ]:
        p = params[key]
        out[key] = {
            "alpha": p["alpha"],
            "beta": p["beta"],
            "L_med": p["L_med"],
            "U_med": p["U_med"],
            "n_arms": p.get("n_arms"),
            "fit_gain": fit_gain,
            "curves": loader(),
        }
        print(f"  -> {key}: alpha={p['alpha']:.4g} beta={p['beta']:.4g} gain={fit_gain:.1f}%", flush=True)

    cf = contested["fit"]
    out["contested"] = {
        "alpha": cf["alpha"],
        "beta": cf["beta"],
        "L_med": cf["L_med"],
        "U_med": cf["U_med"],
        "n_arms": cf["n_photos"],
        "fit_gain": cf["improvement_pct"],
        "curves": {
            "exposure": contested["summary"]["exposure_curve"],
            "time": contested["summary"]["time_curve"],
        },
    }
    print(f"  -> contested: alpha={cf['alpha']:.4g} beta={cf['beta']:.4g} gain={cf['improvement_pct']:.1f}%")

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
