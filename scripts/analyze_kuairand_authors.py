#!/usr/bin/env python3
"""Author-level dynamics on the full KuaiRand-Pure ready panel.

Reads data/ready.sqlite (source='kuairand'), which contains the complete
KuaiRand-Pure author-day panel: 12,999 arms and 214,581 author-day rows across
the standard-feed and randomized-exposure cohorts.  For each author (arm) we
normalize the click-rate reward by that arm's own mean and summarize:

  * exposure-progress trajectories (6 equal cumulative-exposure bins)
  * elapsed-time trajectories (6 equal-count active-day bins)
  * first-third vs last-third exposure and time contrasts
  * an optional pooled fit of S(n^alpha - age^beta) with per-arm L, U

No cross-author reward average is used for the result: curves are distributions
of per-author normalized values; ratios and example panels are per author.

Usage:
    python3 scripts/analyze_kuairand_authors.py
    python3 scripts/analyze_kuairand_authors.py --fit-model
"""

from __future__ import annotations

import argparse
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
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from svg_panel import Panel, esc, fnum  # noqa: E402

READY = REPO / "data" / "ready.sqlite"
OUT_SVG = REPO / "figures" / "kuairand_author_dynamics.svg"
OUT_JSON = REPO / "figures" / "kuairand_author_dynamics.json"

COLORS = {
    "blue": "#2563eb",
    "orange": "#ea580c",
    "purple": "#7c3aed",
    "green": "#059669",
    "slate": "#334155",
    "gray": "#64748b",
}


# --------------------------------------------------------------------------- #
# data + analysis
# --------------------------------------------------------------------------- #
def load_ready(db_path: Path):
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")
    authors_meta = {}
    for author_id, n_videos in conn.execute(
        "SELECT author_id, n_videos FROM kuairand_authors"
    ):
        authors_meta[int(author_id)] = {"n_videos": int(n_videos)}
    counts = {}
    data = {}
    for group in ("standard", "random"):
        inst = f"kuairand:{group}"
        rows = conn.execute(
            """
            SELECT p.arm_key, p.t, p.age, p.n_cum, p.exposure, p.events,
                   p.reward, a.arm_id
            FROM panel p JOIN arms a USING(arm_key)
            WHERE a.instance_id=?
            ORDER BY p.arm_key, p.t
            """,
            (inst,),
        ).fetchall()
        by_arm = {}
        arm_author = {}
        for k, t, age, n_cum, exp, ev, rew, arm_id in rows:
            by_arm.setdefault(k, []).append(
                (
                    int(t),
                    float(age) if age is not None else 0.0,
                    float(n_cum) if n_cum is not None else 0.0,
                    float(exp) if exp is not None else 0.0,
                    float(ev) if ev is not None else 0.0,
                    float(rew) if rew is not None else 0.0,
                )
            )
            try:
                arm_author[k] = int(str(arm_id).split("::", 1)[0])
            except ValueError:
                arm_author[k] = None
        data[group] = by_arm
        counts[group] = {
            "instance_id": inst,
            "arms": len(by_arm),
            "panel_rows": len(rows),
            "arm_author": arm_author,
        }
    conn.close()
    return data, counts, authors_meta


def quantile(sorted_vals, p):
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    idx = (n - 1) * p
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def summarize_ratio(vals):
    vals = sorted(v for v in vals if v is not None and math.isfinite(v))
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "median": statistics.median(vals),
        "q25": quantile(vals, 0.25),
        "q75": quantile(vals, 0.75),
        "pct_gt_1": 100.0 * sum(1 for v in vals if v > 1.0) / len(vals),
        "pct_gt_1_1": 100.0 * sum(1 for v in vals if v > 1.1) / len(vals),
    }


def curve_summary(vals_by_bin):
    out = []
    for b, vals in enumerate(vals_by_bin, 1):
        vals = sorted(v for v in vals if v is not None)
        if not vals:
            out.append({"bin": b, "n": 0})
            continue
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


def analyze_panel(by_arm, meta, *, min_days=5, min_impressions=10, nbins=6):
    eligible = []
    for k, rows in by_arm.items():
        total_imp = sum(r[3] for r in rows)
        if len(rows) >= min_days and total_imp >= min_impressions:
            eligible.append((k, rows, total_imp))

    exp_vals = [[] for _ in range(nbins)]
    time_vals = [[] for _ in range(nbins)]
    ratios_exp = []
    ratios_time = []
    scatter = []
    example_curves = {}
    subgroups = defaultdict(lambda: {"exp": [], "time": []})

    for k, rows, total_imp in eligible:
        total_clicks = sum(r[4] for r in rows)
        if total_imp <= 0 or total_clicks <= 0:
            continue
        base = total_clicks / total_imp

        # 6 equal-cumulative-exposure progress bins
        eb = [[0.0, 0.0] for _ in range(nbins)]  # imp, clicks
        cum = 0.0
        for _t, _age, _n, exp, ev, _rew in rows:
            frac = (cum + exp / 2.0) / total_imp
            b = min(int(frac * nbins), nbins - 1)
            eb[b][0] += exp
            eb[b][1] += ev
            cum += exp
        norm_curve = []
        for b in range(nbins):
            if eb[b][0] > 0:
                v = (eb[b][1] / eb[b][0]) / base
                exp_vals[b].append(v)
                norm_curve.append(v)
            else:
                norm_curve.append(None)
        example_curves[k] = norm_curve

        # 6 equal-count active-day bins
        tb = [[0.0, 0.0] for _ in range(nbins)]
        for j, (_t, _age, _n, exp, ev, _rew) in enumerate(rows):
            b = min(int(j * nbins / len(rows)), nbins - 1)
            tb[b][0] += exp
            tb[b][1] += ev
        for b in range(nbins):
            if tb[b][0] > 0:
                time_vals[b].append((tb[b][1] / tb[b][0]) / base)

        # first-third vs last-third contrasts
        e0 = [0.0, 0.0]
        e1 = [0.0, 0.0]
        cum = 0.0
        for _t, _age, _n, exp, ev, _rew in rows:
            if cum < total_imp / 3.0:
                e0[0] += exp
                e0[1] += ev
            if cum >= 2.0 * total_imp / 3.0:
                e1[0] += exp
                e1[1] += ev
            cum += exp
        third = max(1, len(rows) // 3)
        t0 = [0.0, 0.0]
        t1 = [0.0, 0.0]
        for _t, _age, _n, exp, ev, _rew in rows[:third]:
            t0[0] += exp
            t0[1] += ev
        for _t, _age, _n, exp, ev, _rew in rows[-third:]:
            t1[0] += exp
            t1[1] += ev
        re = rt = None
        if e0[0] > 0 and e1[0] > 0 and e0[1] > 0 and e1[1] > 0:
            re = (e1[1] / e1[0]) / (e0[1] / e0[0])
            ratios_exp.append(re)
        if t0[0] > 0 and t1[0] > 0 and t0[1] > 0 and t1[1] > 0:
            rt = (t1[1] / t1[0]) / (t0[1] / t0[0])
            ratios_time.append(rt)
        if re is not None and rt is not None:
            scatter.append((k, re, rt))

        # subgroup by number of videos per author (support metadata)
        aid = meta.get("arm_author", {}).get(k)
        ainfo = meta.get("authors_meta", {}).get(aid, {}) if aid is not None else {}
        nvid = ainfo.get("n_videos", 1)
        group_name = "single_video" if nvid == 1 else "multi_video"
        if re is not None:
            subgroups[group_name]["exp"].append(re)
        if rt is not None:
            subgroups[group_name]["time"].append(rt)

    def pearson(pairs):
        n = len(pairs)
        if n < 3:
            return None
        mx = sum(x for x, _ in pairs) / n
        my = sum(y for _, y in pairs) / n
        num = sum((x - mx) * (y - my) for x, y in pairs)
        dx = math.sqrt(sum((x - mx) ** 2 for x, _ in pairs))
        dy = math.sqrt(sum((y - my) ** 2 for _, y in pairs))
        return num / (dx * dy) if dx > 0 and dy > 0 else None

    return {
        "arms_total": len(by_arm),
        "panel_rows_total": sum(len(v) for v in by_arm.values()),
        "arms_eligible": len(eligible),
        "panel_rows_eligible": sum(len(r) for _k, r, _t in eligible),
        "arms_with_multiple_days": sum(1 for r in by_arm.values() if len(r) >= 2),
        "min_days": min_days,
        "min_impressions": min_impressions,
        "exposure_curve": curve_summary(exp_vals),
        "time_curve": curve_summary(time_vals),
        "ratios": {
            "exposure_click": summarize_ratio(ratios_exp),
            "time_click": summarize_ratio(ratios_time),
        },
        "scatter": scatter,
        "scatter_pearson": pearson([(e, t) for _k, e, t in scatter]),
        "subgroups": {
            name: {
                "exposure_click": summarize_ratio(v["exp"]),
                "time_click": summarize_ratio(v["time"]),
            }
            for name, v in sorted(subgroups.items())
        },
        "_eligible": eligible,
        "_curves": example_curves,
    }


def fit_author_model(eligible, max_bins=8):
    """Fit shared (alpha,beta) with per-arm L,U on all eligible arms."""
    from model_fit import baseline_mse, fit_ab

    arms = []
    for k, rows, _ti in eligible:
        nb = min(max_bins, len(rows))
        fit = []
        for bi in range(nb):
            lo = bi * len(rows) // nb
            hi = (bi + 1) * len(rows) // nb
            chunk = rows[lo:hi]
            wexp = sum(r[3] for r in chunk)
            if wexp <= 0:
                continue
            nbar = sum(r[3] * r[2] for r in chunk) / wexp
            abar = sum(r[3] * r[1] for r in chunk) / wexp
            ev = sum(r[4] for r in chunk)
            reward = ev / wexp
            fit.append(
                (
                    math.log(max(nbar, 1.0)),
                    math.log(max(abar, 1.0)),
                    reward,
                    wexp,
                )
            )
        if len(fit) >= 2:
            arms.append({"key": k, "fit": fit})
    alpha, beta, mse = fit_ab(arms)
    base = baseline_mse(arms)
    return {
        "n_arms": len(arms),
        "n_rows": sum(len(a["fit"]) for a in arms),
        "alpha": alpha,
        "beta": beta,
        "mse": mse,
        "baseline_mse": base,
        "improvement_pct": 100.0 * (1.0 - mse / base) if base > 0 else 0.0,
        "alpha_below_beta": alpha < beta,
        "notes": (
            "Shared alpha,beta across all eligible arms of the policy cohort; "
            "per-arm constrained L,U; up to 8 temporal bins per arm; "
            "n = cumulative log impressions, age = proxy age from earliest uploaded video date."
        ),
    }


# --------------------------------------------------------------------------- #
# SVG plot
# --------------------------------------------------------------------------- #
def draw_header(svg, W, H, std, rnd):
    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" '
        'aria-label="KuaiRand-Pure full author-level dynamics">'
    )
    svg.append(
        """
        <style>
          text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI",
                 Helvetica, Arial, sans-serif; }
          .title { font-size: 23px; font-weight: 700; fill: #0f172a; }
          .subtitle { font-size: 12.5px; fill: #4b5563; }
          .panel-title { font-size: 15px; font-weight: 700; fill: #0f172a; }
          .panel-sub { font-size: 11.2px; fill: #64748b; }
          .axis-label { font-size: 11.2px; fill: #334155; font-weight: 600; }
          .tick { font-size: 10px; fill: #64748b; }
          .legend { font-size: 11px; fill: #334155; }
          .note { font-size: 10.7px; fill: #475569; }
          .small-note { font-size: 9.8px; fill: #64748b; }
        </style>
        """
    )
    svg.append(f'<rect width="{W}" height="{H}" fill="#f8fafc"/>')
    svg.append(
        '<text x="50" y="38" class="title">'
        "KuaiRand-Pure (full ready panel): author-level engagement dynamics</text>"
    )
    svg.append(
        '<text x="50" y="62" class="subtitle">'
        f"Full author-day panel: standard {std['arms_total']:,} arms / {std['panel_rows_total']:,} rows; "
        f"random {rnd['arms_total']:,} arms / {rnd['panel_rows_total']:,} rows. "
        "Reward = is_click / impressions (click rate).</text>"
    )
    svg.append(
        '<text x="50" y="80" class="subtitle">'
        "Each author normalized by its own weighted mean click rate; curves show median + IQR across "
        "authors; scatter and examples are individual authors (no cross-author reward average).</text>"
    )


def draw_curve_panel(
    svg, *, x, y, w, h, title, subtitle, xlabel, ylabel, series, clip_id,
    ylim=(0.85, 1.15), yticks=(0.9, 1.0, 1.1),
):
    panel = Panel(
        svg, x=x, y=y, w=w, h=h,
        title=title, subtitle=subtitle,
        xlim=(0.6, 6.4), ylim=ylim,
        xticks=[1, 2, 3, 4, 5, 6],
        yticks=list(yticks),
        xlabel=xlabel, ylabel=ylabel,
        clip_id=clip_id,
    )
    panel.svg.append(
        f'<line x1="{fnum(panel.plot_x)}" y1="{fnum(panel.Y(1.0))}" '
        f'x2="{fnum(panel.plot_x + panel.plot_w)}" y2="{fnum(panel.Y(1.0))}" '
        'stroke="#94a3b8" stroke-dasharray="4 4" stroke-width="1"/>'
    )
    for label, color, curve, dash in series:
        pts = [
            {"x": rec["bin"], "q25": rec["q25"], "q75": rec["q75"], "median": rec["median"]}
            for rec in curve if rec.get("n", 0) > 0
        ]
        if not pts:
            continue
        panel.iqr_band(pts, color=color)
        med = [(p["x"], p["median"]) for p in pts]
        panel.polyline(med, color=color, width=2.6, dash=dash, clip=True)
        panel.dots(med, color=color, radius=3.0)
    for i, (label, color, _curve, dash) in enumerate(series):
        panel.legend_line(
            panel.plot_x + 12,
            panel.plot_y + panel.plot_h - 26 - 18 * (len(series) - 1 - i),
            label, color, dash=dash,
        )


def draw_scatter_panel(svg, *, x, y, w, h, std, rnd, clip_id="clip-scatter"):
    panel = Panel(
        svg, x=x, y=y, w=w, h=h,
        title="Per-author late/early click-rate contrast",
        subtitle=[
            "Each dot = one author: last third / first third of cumulative exposure (y) vs elapsed time (x).",
            "Standard (blue) = feed attention; random (orange) = intervened exposures; dashed = medians.",
        ],
        xlim=(0.35, 2.25), ylim=(0.35, 2.25),
        xticks=[0.5, 0.75, 1.0, 1.5, 2.0],
        yticks=[0.5, 0.75, 1.0, 1.5, 2.0],
        xlabel="time contrast (last third / first third)",
        ylabel="exposure contrast (last third / first third)",
        clip_id=clip_id,
    )
    px, py, pw, ph = panel.plot_x, panel.plot_y, panel.plot_w, panel.plot_h
    panel.polyline([(0.35, 0.35), (2.25, 2.25)], color="#64748b", width=1.2, dash="5 4", opacity=0.9, clip=True)
    for val in (1.0,):
        svg.append(
            f'<line x1="{fnum(px)}" y1="{fnum(panel.Y(val))}" x2="{fnum(px + pw)}" y2="{fnum(panel.Y(val))}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
            f'<line x1="{fnum(panel.X(val))}" y1="{fnum(py)}" x2="{fnum(panel.X(val))}" y2="{fnum(py + ph)}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
    for scatter, color in [(rnd["scatter"], COLORS["orange"]), (std["scatter"], COLORS["blue"])]:
        for _k, er, tr in scatter:
            if not (0.35 <= er <= 2.25 and 0.35 <= tr <= 2.25):
                continue
            cx, cy = panel.X(tr), panel.Y(er)
            svg.append(
                f'<circle cx="{fnum(cx)}" cy="{fnum(cy)}" r="1.8" fill="{color}" fill-opacity="0.24"/>'
            )
    for res, color in [(std, COLORS["blue"]), (rnd, COLORS["orange"])]:
        sc = res["scatter"]
        if not sc:
            continue
        mx = statistics.median([t for _k, _e, t in sc])
        my = statistics.median([e for _k, e, _t in sc])
        cx, cy = panel.X(mx), panel.Y(my)
        svg.append(
            f'<line x1="{fnum(cx)}" y1="{fnum(py)}" x2="{fnum(cx)}" y2="{fnum(py + ph)}" '
            f'stroke="{color}" stroke-width="1.4" stroke-dasharray="3 3" opacity="0.9"/>'
            f'<line x1="{fnum(px)}" y1="{fnum(cy)}" x2="{fnum(px + pw)}" y2="{fnum(cy)}" '
            f'stroke="{color}" stroke-width="1.4" stroke-dasharray="3 3" opacity="0.9"/>'
        )
    panel.text(px + pw - 6, py + 16, "attention ↑ & time ↑", anchor="end", cls="small-note", fill="#1e293b")
    panel.text(px + 6, py + ph - 8, "attention ↓ & time ↓", cls="small-note", fill="#1e293b")
    rc = std["ratios"]["exposure_click"]
    rt = std["ratios"]["time_click"]
    panel.text(
        px + pw - 6, py + ph - 8,
        f"Standard medians: exposure {rc.get('median', 0):.2f}, time {rt.get('median', 0):.2f} "
        f"(n={rc.get('n', 0)}); dashed = medians",
        anchor="end", cls="small-note", fill="#334155",
    )


def draw_example_panel(svg, *, x, y, w, h, res, clip_id="clip-examples"):
    curves = res["_curves"]
    ratio_pairs = []
    for k, vals in curves.items():
        if vals and vals[0] and vals[-1]:
            ratio_pairs.append((vals[-1] / vals[0], k))
    ratio_pairs.sort()
    n = len(ratio_pairs)
    picks = []
    if n:
        for i in range(12):
            idx = round(i * (n - 1) / 11)
            picks.append(ratio_pairs[idx][1])
    panel = Panel(
        svg, x=x, y=y, w=w, h=h,
        title="Individual authors: exposure-bin click trajectories",
        subtitle=[
            "12 standard-feed authors spanning low→high late/early exposure contrast; one line = one author.",
            "Per-author normalized click rate (not a cross-author reward average).",
        ],
        xlim=(0.6, 6.4), ylim=(0.35, 1.75),
        xticks=[1, 2, 3, 4, 5, 6],
        yticks=[0.5, 0.75, 1.0, 1.25, 1.5],
        xlabel="cumulative exposure progress (6 equal-exposure bins)",
        ylabel="click rate / author mean",
        clip_id=clip_id,
    )
    panel.svg.append(
        f'<line x1="{fnum(panel.plot_x)}" y1="{fnum(panel.Y(1.0))}" '
        f'x2="{fnum(panel.plot_x + panel.plot_w)}" y2="{fnum(panel.Y(1.0))}" '
        'stroke="#94a3b8" stroke-dasharray="4 4" stroke-width="1"/>'
    )
    for j, k in enumerate(picks):
        pts = [(b + 1, v) for b, v in enumerate(curves[k]) if v is not None]
        if len(pts) < 2:
            continue
        c = COLORS["purple"] if j / max(1, len(picks) - 1) < 0.5 else COLORS["blue"]
        panel.polyline(pts, color=c, width=1.4, opacity=0.7, clip=True)
        panel.dots(pts, color=c, radius=1.7)
    panel.text(panel.plot_x + 8, panel.plot_y + 16, "purple = low late/early ratio → blue = high", cls="small-note", fill="#475569")


def build_analysis(db_path: Path, out_svg: Path, out_json: Path, *, min_days: int, min_impressions: int, fit_model: bool):
    t0 = time.time()
    data, counts, authors_meta = load_ready(db_path)
    print(f"loaded ready panel ({time.time() - t0:.1f}s): "
          f"standard {counts['standard']['arms']:,} arms; random {counts['random']['arms']:,} arms", flush=True)

    results = {}
    for group in ("standard", "random"):
        meta = dict(counts[group])
        meta["authors_meta"] = authors_meta
        results[group] = analyze_panel(
            data[group], meta,
            min_days=min_days, min_impressions=min_impressions, nbins=6,
        )
        print(
            f"{group}: eligible {results[group]['arms_eligible']:,}/{results[group]['arms_total']:,} arms "
            f"({results[group]['panel_rows_eligible']:,}/{results[group]['panel_rows_total']:,} rows)",
            flush=True,
        )

    fit = None
    if fit_model:
        t1 = time.time()
        print("fitting pooled author model on all eligible arms ...", flush=True)
        fit = {
            group: fit_author_model(results[group]["_eligible"])
            for group in ("standard", "random")
        }
        print(f"fit done ({time.time() - t1:.1f}s)", flush=True)

    W, H = 1400, 1085 if fit else 1050
    svg = []
    std, rnd = results["standard"], results["random"]
    draw_header(svg, W, H, std, rnd)
    draw_curve_panel(
        svg, x=50, y=108, w=650, h=390,
        title="Engagement vs cumulative exposure (per author)",
        subtitle=[
            "Exposure bins = 6 equal cumulative-exposure progress bins per author;",
            "median + IQR of click rate normalized by each author's own mean.",
        ],
        xlabel="cumulative exposure progress (bins 1→6)",
        ylabel="click rate / author mean",
        series=[
            ("standard (feed attention)", COLORS["blue"], std["exposure_curve"], None),
            ("random exposure intervention", COLORS["orange"], rnd["exposure_curve"], "5 4"),
        ],
        clip_id="clip-exposure",
    )
    draw_curve_panel(
        svg, x=720, y=108, w=630, h=390,
        title="Engagement vs elapsed time (per author)",
        subtitle=[
            "Time bins = 6 equal-count active-day bins per author;",
            "same per-author normalization; random exposures cover 17 days.",
        ],
        xlabel="elapsed-time progress (bins 1→6)",
        ylabel="click rate / author mean",
        series=[
            ("standard (feed attention)", COLORS["blue"], std["time_curve"], None),
            ("random exposure intervention", COLORS["orange"], rnd["time_curve"], "5 4"),
        ],
        clip_id="clip-time",
    )
    draw_scatter_panel(svg, x=50, y=525, w=650, h=430, std=std, rnd=rnd)
    draw_example_panel(svg, x=720, y=525, w=630, h=430, res=std)
    fy = 982
    note1 = (
        f"Eligible per-author trajectories: ≥{min_days} active days & ≥{min_impressions} impressions "
        f"(standard {std['arms_eligible']:,}/{std['arms_total']:,} arms; random {rnd['arms_eligible']:,}/{rnd['arms_total']:,} arms)."
    )
    note2 = (
        "Ready source: data/ready.sqlite (source='kuairand', full KuaiRand-Pure); Zenodo 10439422, CC BY-SA 4.0. "
        "No cross-author reward averaging; click rate = is_click / impressions; age is a left-censored proxy."
    )
    svg.append(f'<text x="52" y="{fy}" class="legend">{esc(note1)}</text>')
    svg.append(f'<text x="52" y="{fy + 17}" class="small-note">{esc(note2)}</text>')
    if fit:
        s, r = fit["standard"], fit["random"]
        note3 = (
            f"Pooled fit on all eligible arms (up to 8 temporal bins/arm): standard α={s['alpha']:.3g}, β={s['beta']:.3g}, "
            f"gain={s['improvement_pct']:.1f}%; random α={r['alpha']:.3g}, β={r['beta']:.3g}, gain={r['improvement_pct']:.1f}% "
            "vs per-arm constant. α vs β is unit-sensitive; age proxy is left-censored."
        )
        svg.append(f'<text x="52" y="{fy + 34}" class="small-note">{esc(note3)}</text>')
    svg.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(svg), encoding="utf-8")

    def clean(d):
        return {k: v for k, v in d.items() if not k.startswith("_")}

    summary = {
        "dataset": {
            "name": "KuaiRand-Pure full author-day panel",
            "ready_table": "data/ready.sqlite",
            "source": "kuairand",
            "instances": ["kuairand:standard", "kuairand:random"],
            "reward": "panel.reward = is_click / impressions (click rate)",
            "licence": "CC BY-SA 4.0 (KuaiRand-Pure, Zenodo 10439422)",
        },
        "criteria": {
            "min_days": min_days,
            "min_impressions": min_impressions,
            "bins": 6,
        },
        "standard": clean(std),
        "random": clean(rnd),
        "fit": fit,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=READY)
    ap.add_argument("--out", type=Path, default=OUT_SVG)
    ap.add_argument("--json", type=Path, default=OUT_JSON)
    ap.add_argument("--min-days", type=int, default=5)
    ap.add_argument("--min-impressions", type=int, default=10)
    ap.add_argument("--fit-model", action="store_true")
    args = ap.parse_args()
    summary = build_analysis(
        args.db, args.out, args.json,
        min_days=args.min_days, min_impressions=args.min_impressions,
        fit_model=args.fit_model,
    )
    print(f"wrote {args.out}")
    print(f"wrote {args.json}")
    for name in ("standard", "random"):
        s = summary[name]
        print(f"\n{name.upper()}: eligible {s['arms_eligible']:,}/{s['arms_total']:,} arms; "
              f"rows {s['panel_rows_eligible']:,}/{s['panel_rows_total']:,}")
        print("  exposure curve medians:", [round(x.get("median", 0), 3) for x in s["exposure_curve"]])
        print("  time curve medians:    ", [round(x.get("median", 0), 3) for x in s["time_curve"]])
        for key in ("exposure_click", "time_click"):
            r = s["ratios"][key]
            print(f"  {key}: median={r.get('median', 0):.3f} q25={r.get('q25', 0):.3f} "
                  f"q75={r.get('q75', 0):.3f} pct>1={r.get('pct_gt_1', 0):.1f}% n={r.get('n', 0)}")
    if summary["fit"]:
        for name in ("standard", "random"):
            f = summary["fit"][name]
            print(f"fit {name}: alpha={f['alpha']:.4g} beta={f['beta']:.4g} "
                  f"gain={f['improvement_pct']:.2f}% arms={f['n_arms']} rows={f['n_rows']}")


if __name__ == "__main__":
    main()
