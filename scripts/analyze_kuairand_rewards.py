#!/usr/bin/env python3
"""Alternative-reward dynamics analysis on the full KuaiRand-Pure author panel.

Reuses the exact author-day panel structure in data/ready.sqlite and attaches
alternative daily event metrics from the raw data/kuairand.sqlite log.  Tests:

  click            is_click / impressions
  long_view        long_view / impressions
  watch_fraction   mean(min(play_time_ms / duration_ms, 1)) per impression
  like             is_like / impressions
  follow           is_follow / impressions
  social           (is_like + is_comment + is_forward) / impressions
  profile_enter    is_profile_enter / impressions

Per-arm dynamics are summarized by per-author normalized exposure/time bins
(no cross-author reward average).  A pooled S(n^alpha - age^beta) model with
per-arm L,U is fit on all eligible arms (>=5 active days, >=10 impressions)
using an efficient multi-reward objective.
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
RAW = REPO / "data" / "kuairand.sqlite"
OUT_SVG = REPO / "figures" / "kuairand_alternative_rewards.svg"
OUT_JSON = REPO / "figures" / "kuairand_alternative_rewards.json"

REWARDS = [
    ("click", "click rate", False),
    ("long_view", "long-view rate", False),
    ("watch_fraction", "watch fraction", False),
    ("like", "like rate", True),
    ("social", "social rate", True),
    ("profile_enter", "profile-enter rate", True),
    ("follow", "follow rate", True),
]
FIT_REWARDS = [r[0] for r in REWARDS if r[0] != "follow"]
GRID_MIN = 0.0002
GRID_MAX = 1.0
GRID_N = 24

COLORS = {
    "click": "#2563eb",
    "long_view": "#059669",
    "watch_fraction": "#7c3aed",
    "like": "#ea580c",
    "social": "#dc2626",
    "profile_enter": "#0891b2",
    "follow": "#64748b",
}


def value_of(metric_tuple, name):
    """metric_tuple = (imps, click, long_view, like, follow, comment, forward, profile_enter, watch_sum)."""
    _imps, click, long_view, like, follow, comment, forward, profile, watch = metric_tuple
    if name == "click":
        return click
    if name == "long_view":
        return long_view
    if name == "watch_fraction":
        return watch
    if name == "like":
        return like
    if name == "follow":
        return follow
    if name == "social":
        return like + comment + forward
    if name == "profile_enter":
        return profile
    raise ValueError(name)


def load_panel_with_metrics():
    t0 = time.time()
    raw_conn = sqlite3.connect(f"file:{RAW}?mode=ro", uri=True)
    raw_conn.execute("PRAGMA query_only=ON")
    raw = {}
    q = """
        SELECT i.log_group, v.author_id, i.date, COUNT(*) AS imps,
               SUM(i.is_click), SUM(i.long_view), SUM(i.is_like),
               SUM(i.is_follow), SUM(i.is_comment), SUM(i.is_forward),
               SUM(i.is_profile_enter),
               SUM(CASE WHEN i.duration_ms > 0
                        THEN MIN(CAST(i.play_time_ms AS REAL)/i.duration_ms, 1.0)
                        ELSE 0 END)
        FROM interactions i JOIN videos v ON v.video_id = i.video_id
        GROUP BY i.log_group, v.author_id, i.date
    """
    for row in raw_conn.execute(q):
        group, author_id, d = row[0], row[1], row[2]
        iso = f"{d // 10000:04d}-{(d // 100) % 100:02d}-{d % 100:02d}"
        raw[(group, int(author_id), iso)] = (
            int(row[3] or 0),
            int(row[4] or 0),
            int(row[5] or 0),
            int(row[6] or 0),
            int(row[7] or 0),
            int(row[8] or 0),
            int(row[9] or 0),
            int(row[10] or 0),
            float(row[11] or 0.0),
        )
    raw_conn.close()
    print(f"raw author-day metrics: {len(raw):,} rows ({time.time() - t0:.1f}s)", flush=True)

    conn = sqlite3.connect(f"file:{READY}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")
    data = {}
    for inst, group in [("kuairand:standard", "standard"), ("kuairand:random", "random")]:
        rows = conn.execute(
            """
            SELECT p.arm_key, p.t, p.date, p.age, p.n_cum, p.exposure, a.arm_id
            FROM panel p JOIN arms a USING(arm_key)
            WHERE a.instance_id=?
            ORDER BY p.arm_key, p.t
            """,
            (inst,),
        ).fetchall()
        by = {}
        for arm_key, t, iso, age, n_cum, exposure, arm_id in rows:
            author_id = int(str(arm_id).split("::", 1)[0])
            m = raw[(group, author_id, iso)]
            if m[0] != int(exposure):
                raise RuntimeError(
                    f"exposure mismatch {inst} {author_id} {iso}: {m[0]} != {exposure}"
                )
            by.setdefault(arm_key, []).append(
                (
                    int(t),
                    float(age or 0.0),
                    float(n_cum or 0.0),
                    float(exposure),
                    m,
                )
            )
        data[group] = by
        print(f"{inst}: {len(by):,} arms, {len(rows):,} rows", flush=True)
    conn.close()
    return data


def quantile(sorted_vals, p):
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    idx = (n - 1) * p
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def ratio_summary(vals):
    vals = sorted(v for v in vals if v is not None and math.isfinite(v))
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "median": statistics.median(vals),
        "q25": quantile(vals, 0.25),
        "q75": quantile(vals, 0.75),
        "pct_gt_1": 100.0 * sum(1 for v in vals if v > 1.0) / len(vals),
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


def analyze_reward(by_arm, reward_name, min_days=5, min_imp=10, nbins=6):
    elig = []
    for k, rows in by_arm.items():
        ti = sum(r[3] for r in rows)
        if len(rows) >= min_days and ti >= min_imp:
            elig.append((k, rows, ti))
    exp_bins = [[] for _ in range(nbins)]
    time_bins = [[] for _ in range(nbins)]
    ratios_e = []
    ratios_t = []
    n_nonzero = 0
    total_events = 0.0
    total_imp = 0.0
    for k, rows, ti in elig:
        total_ev = sum(value_of(r[4], reward_name) for r in rows)
        total_events += total_ev
        total_imp += ti
        base = total_ev / ti if ti > 0 else 0.0
        if base <= 0:
            continue
        n_nonzero += 1
        eb = [[0.0, 0.0] for _ in range(nbins)]
        cum = 0.0
        for r in rows:
            exp = r[3]
            ev = value_of(r[4], reward_name)
            b = min(int(((cum + exp / 2.0) / ti) * nbins), nbins - 1)
            eb[b][0] += exp
            eb[b][1] += ev
            cum += exp
        for b in range(nbins):
            if eb[b][0] > 0:
                exp_bins[b].append((eb[b][1] / eb[b][0]) / base)
        tb = [[0.0, 0.0] for _ in range(nbins)]
        for j, r in enumerate(rows):
            b = min(int(j * nbins / len(rows)), nbins - 1)
            tb[b][0] += r[3]
            tb[b][1] += value_of(r[4], reward_name)
        for b in range(nbins):
            if tb[b][0] > 0:
                time_bins[b].append((tb[b][1] / tb[b][0]) / base)
        e0 = [0.0, 0.0]
        e1 = [0.0, 0.0]
        cum = 0.0
        for r in rows:
            exp = r[3]
            ev = value_of(r[4], reward_name)
            if cum < ti / 3.0:
                e0[0] += exp
                e0[1] += ev
            if cum >= 2.0 * ti / 3.0:
                e1[0] += exp
                e1[1] += ev
            cum += exp
        third = max(1, len(rows) // 3)
        t0 = [0.0, 0.0]
        t1 = [0.0, 0.0]
        for r in rows[:third]:
            t0[0] += r[3]
            t0[1] += value_of(r[4], reward_name)
        for r in rows[-third:]:
            t1[0] += r[3]
            t1[1] += value_of(r[4], reward_name)
        if e0[0] > 0 and e1[0] > 0 and e0[1] > 0 and e1[1] > 0:
            ratios_e.append((e1[1] / e1[0]) / (e0[1] / e0[0]))
        if t0[0] > 0 and t1[0] > 0 and t0[1] > 0 and t1[1] > 0:
            ratios_t.append((t1[1] / t1[0]) / (t0[1] / t0[0]))
    return {
        "reward": reward_name,
        "arms_eligible": len(elig),
        "arms_with_nonzero_events": n_nonzero,
        "overall_rate": (total_events / total_imp) if total_imp > 0 else 0.0,
        "exposure_curve": curve_summary(exp_bins),
        "time_curve": curve_summary(time_bins),
        "ratios": {
            "exposure_click": ratio_summary(ratios_e),
            "time_click": ratio_summary(ratios_t),
        },
    }


# --------------------------------------------------------------------------- #
# Multi-reward model fit (shared N(alpha,beta), per-arm L,U)
# --------------------------------------------------------------------------- #
def _solve_sse(S1, S2, S3, W, B1, B2, YY, Ysum):
    det = S1 * S3 - S2 * S2

    def calc(L, U):
        return (
            YY - 2.0 * L * B1 - 2.0 * U * B2
            + L * L * S1 + 2.0 * L * U * S2 + U * U * S3
        )

    best = None
    if abs(det) > 1e-14:
        L = (B1 * S3 - B2 * S2) / det
        U = (S1 * B2 - S2 * B1) / det
        if 0.0 <= L <= U <= 1.0:
            best = (calc(L, U), L, U)
    cands = []
    if S3 > 1e-14:
        cands.append((0.0, max(0.0, min(1.0, B2 / S3))))
    if S1 > 1e-14:
        cands.append((max(0.0, min(1.0, (B1 - S2) / S1)), 1.0))
    if W > 0:
        c = max(0.0, min(1.0, Ysum / W))
        cands.append((c, c))
    for L, U in cands:
        if L > U:
            continue
        sse = calc(L, U)
        if best is None or sse < best[0]:
            best = (sse, L, U)
    if best is None:
        c = max(0.0, min(1.0, Ysum / W if W else 0.0))
        best = (0.0, c, c)
    return max(0.0, best[0])


def _sigmoid(x):
    if x >= 0:
        if x > 60:
            return 1.0
        return 1.0 / (1.0 + math.exp(-x))
    if x < -60:
        return 0.0
    z = math.exp(x)
    return z / (1.0 + z)


def _objective_vec(arms, alpha, beta, n_rewards):
    totals = [0.0] * n_rewards
    totw = 0.0
    for rows in arms:
        W = S1 = S2 = S3 = 0.0
        Ysum = [0.0] * n_rewards
        B1 = [0.0] * n_rewards
        B2 = [0.0] * n_rewards
        YY = [0.0] * n_rewards
        for lnn, lna, w, ys in rows:
            ea = alpha * lnn
            eb = beta * lna
            xa = math.inf if ea > 60 else math.exp(ea)
            xb = math.inf if eb > 60 else math.exp(eb)
            s = _sigmoid(xa - xb)
            x1 = 1.0 - s
            x2 = s
            wx1 = w * x1
            wx2 = w * x2
            W += w
            S1 += wx1 * x1
            S2 += wx1 * x2
            S3 += wx2 * x2
            for j in range(n_rewards):
                y = ys[j]
                Ysum[j] += w * y
                B1[j] += wx1 * y
                B2[j] += wx2 * y
                YY[j] += w * y * y
        totw += W
        for j in range(n_rewards):
            totals[j] += _solve_sse(S1, S2, S3, W, B1[j], B2[j], YY[j], Ysum[j])
    return [t / totw if totw else float("inf") for t in totals]


def _objective_single(arms, alpha, beta, j):
    total = 0.0
    totw = 0.0
    for rows in arms:
        W = S1 = S2 = S3 = B1 = B2 = YY = Ysum = 0.0
        for lnn, lna, w, ys in rows:
            ea = alpha * lnn
            eb = beta * lna
            xa = math.inf if ea > 60 else math.exp(ea)
            xb = math.inf if eb > 60 else math.exp(eb)
            s = _sigmoid(xa - xb)
            x1 = 1.0 - s
            x2 = s
            y = ys[j]
            W += w
            Ysum += w * y
            S1 += w * x1 * x1
            S2 += w * x1 * x2
            S3 += w * x2 * x2
            B1 += w * x1 * y
            B2 += w * x2 * y
            YY += w * y * y
        totw += W
        total += _solve_sse(S1, S2, S3, W, B1, B2, YY, Ysum)
    return total / totw if totw else float("inf")


def build_fit_arms(by_arm, reward_names, min_days=5, min_imp=10, max_bins=8):
    arms = []
    n_arms_used = 0
    for k, rows in by_arm.items():
        ti = sum(r[3] for r in rows)
        if len(rows) < min_days or ti < min_imp:
            continue
        nb = min(max_bins, len(rows))
        bins = []
        for bi in range(nb):
            lo = bi * len(rows) // nb
            hi = (bi + 1) * len(rows) // nb
            chunk = rows[lo:hi]
            wexp = sum(r[3] for r in chunk)
            if wexp <= 0:
                continue
            nbar = sum(r[3] * r[2] for r in chunk) / wexp
            abar = sum(r[3] * r[1] for r in chunk) / wexp
            ys = []
            for name in reward_names:
                ev = sum(value_of(r[4], name) for r in chunk)
                ys.append(min(1.0, max(0.0, ev / wexp)))
            bins.append(
                (
                    math.log(max(nbar, 1.0)),
                    math.log(max(abar, 1.0)),
                    wexp,
                    tuple(ys),
                )
            )
        if len(bins) >= 2:
            arms.append(bins)
            n_arms_used += 1
    return arms, n_arms_used


def baseline_mse_vec(arms, n_rewards):
    tot = [0.0] * n_rewards
    tw = 0.0
    for rows in arms:
        W = 0.0
        ys = [0.0] * n_rewards
        yy = [0.0] * n_rewards
        for _lnn, _lna, w, yv in rows:
            W += w
            for j in range(n_rewards):
                ys[j] += w * yv[j]
                yy[j] += w * yv[j] * yv[j]
        tw += W
        for j in range(n_rewards):
            c = max(0.0, min(1.0, ys[j] / W if W else 0.0))
            tot[j] += yy[j] - 2.0 * c * ys[j] + c * c * W
    return [t / tw if tw else float("inf") for t in tot]


def fit_rewards(by_arm, reward_names, min_days=5, min_imp=10):
    t0 = time.time()
    arms, n_arms = build_fit_arms(
        by_arm, reward_names, min_days=min_days, min_imp=min_imp
    )
    n_rewards = len(reward_names)
    grid = [
        GRID_MIN * (GRID_MAX / GRID_MIN) ** (i / (GRID_N - 1))
        for i in range(GRID_N)
    ]
    scored = [[] for _ in range(n_rewards)]
    for a in grid:
        for b in grid:
            vec = _objective_vec(arms, a, b, n_rewards)
            for j in range(n_rewards):
                scored[j].append((vec[j], a, b))
    print(
        f"  multi-reward grid done in {time.time() - t0:.1f}s "
        f"({n_arms:,} arms, {sum(len(a) for a in arms):,} binned rows)",
        flush=True,
    )
    base = baseline_mse_vec(arms, n_rewards)
    out = {}
    for j, name in enumerate(reward_names):
        scored[j].sort()
        starts = []
        for m, a, b in scored[j]:
            if len(starts) >= 4:
                break
            la, lb = math.log(a), math.log(b)
            if all(
                max(abs(la - math.log(sa)), abs(lb - math.log(sb))) > 0.35
                for _sm, sa, sb in starts
            ):
                starts.append((m, a, b))
        best = (float("inf"), None, None)
        for sm, a, b in starts:
            m = sm
            step = 0.08
            for _ in range(45):
                improved = False
                for da, db in (
                    (1, 0), (-1, 0), (0, 1), (0, -1),
                    (1, 1), (1, -1), (-1, 1), (-1, -1),
                ):
                    na = min(GRID_MAX, max(GRID_MIN, a * math.exp(da * step)))
                    nb = min(GRID_MAX, max(GRID_MIN, b * math.exp(db * step)))
                    if na == a and nb == b:
                        continue
                    mm = _objective_single(arms, na, nb, j)
                    if mm < m - 1e-13:
                        m, a, b = mm, na, nb
                        improved = True
                        break
                if not improved:
                    step *= 0.5
                    if step < 0.0008:
                        break
            if m < best[0]:
                best = (m, a, b)
        mse, alpha, beta = best
        out[name] = {
            "n_arms": n_arms,
            "n_rows": sum(len(a) for a in arms),
            "alpha": alpha,
            "beta": beta,
            "mse": mse,
            "baseline_mse": base[j],
            "improvement_pct": 100.0 * (1.0 - mse / base[j]) if base[j] > 0 else 0.0,
            "alpha_below_beta": alpha < beta,
        }
    return out


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
def draw_header(svg, W, H, results):
    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" '
        'aria-label="KuaiRand-Pure alternative reward dynamics">'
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
        "KuaiRand-Pure alternative rewards: author-level dynamics (full panel)</text>"
    )
    svg.append(
        '<text x="50" y="62" class="subtitle">'
        "Full ready author-day panel; each author normalized by its own mean reward; "
        "curves = median + IQR across eligible authors (≥5 days, ≥10 impressions).</text>"
    )
    svg.append(
        '<text x="50" y="80" class="subtitle">'
        "Dense rewards plotted; sparse rewards (like/social/profile-enter/follow) are in the JSON "
        "and fit summary because many author-days are zero.</text>"
    )


def draw_curve_panel(svg, *, x, y, w, h, title, subtitle, series, xlabel, ylabel, ylim, yticks, clip_id):
    panel = Panel(
        svg, x=x, y=y, w=w, h=h, title=title, subtitle=subtitle,
        xlim=(0.6, 6.4), ylim=ylim,
        xticks=[1, 2, 3, 4, 5, 6], yticks=list(yticks),
        xlabel=xlabel, ylabel=ylabel, clip_id=clip_id,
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
        panel.polyline(med, color=color, width=2.5, dash=dash, clip=True)
        panel.dots(med, color=color, radius=2.8)
    for i, (label, color, _curve, dash) in enumerate(series):
        panel.legend_line(
            panel.plot_x + 12,
            panel.plot_y + panel.plot_h - 24 - 17 * (len(series) - 1 - i),
            label, color, dash=dash,
        )


def build_figure(results, out_svg, fit):
    W, H = 1400, 1085
    svg = []
    draw_header(svg, W, H, results)
    dense = ["click", "long_view", "watch_fraction"]
    labels = {"click": "click rate", "long_view": "long-view rate", "watch_fraction": "watch fraction"}
    dashes = {"click": None, "long_view": None, "watch_fraction": None}
    for row, group in enumerate(("standard", "random")):
        gy = 108 + row * 430
        draw_curve_panel(
            svg, x=50, y=gy, w=650, h=390,
            title=f"{'Standard feed' if group == 'standard' else 'Random exposures'}: exposure progress",
            subtitle=["6 equal cumulative-exposure bins per author; median + IQR of normalized reward."],
            series=[(labels[r], COLORS[r], results[group][r]["exposure_curve"], dashes[r]) for r in dense],
            xlabel="cumulative exposure progress (bins 1→6)",
            ylabel="reward / author mean",
            ylim=(0.75, 1.25), yticks=(0.8, 0.9, 1.0, 1.1, 1.2),
            clip_id=f"clip-exp-{group}",
        )
        draw_curve_panel(
            svg, x=720, y=gy, w=630, h=390,
            title=f"{'Standard feed' if group == 'standard' else 'Random exposures'}: time progress",
            subtitle=["6 equal-count active-day bins per author; median + IQR normalized reward."],
            series=[(labels[r], COLORS[r], results[group][r]["time_curve"], dashes[r]) for r in dense],
            xlabel="elapsed-time progress (bins 1→6)",
            ylabel="reward / author mean",
            ylim=(0.75, 1.25), yticks=(0.8, 0.9, 1.0, 1.1, 1.2),
            clip_id=f"clip-time-{group}",
        )
    fy = 972
    svg.append(
        f'<text x="52" y="{fy}" class="legend">'
        f"{esc('Fit on all eligible arms (up to 8 temporal bins/arm): alpha vs beta (alpha < beta = time-dominant).')}"
        "</text>"
    )
    for i, group in enumerate(("standard", "random")):
        if not fit:
            continue
        parts = []
        for r in FIT_REWARDS:
            f = fit[group][r]
            parts.append(f"{r}: α={f['alpha']:.2f}, β={f['beta']:.2f} ({f['improvement_pct']:.0f}%)")
        line = f"{group}: " + " · ".join(parts)
        svg.append(
            f'<text x="52" y="{fy + 17 + 15 * i}" class="small-note">{esc(line)}</text>'
        )
    if fit:
        svg.append(
            f'<text x="52" y="{fy + 51}" class="small-note">'
            f"{esc('Sparse rewards (like/social/profile-enter) are not directly comparable in median curves; see JSON for coverage and ratios. Follow rate is too sparse for per-author fits.')}"
            "</text>"
        )
    svg.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(svg), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_SVG)
    ap.add_argument("--json", type=Path, default=OUT_JSON)
    ap.add_argument("--fit-model", action="store_true")
    args = ap.parse_args()
    data = load_panel_with_metrics()
    results = {}
    fit = {}
    for group in ("standard", "random"):
        results[group] = {}
        for name, _label, _sparse in REWARDS:
            results[group][name] = analyze_reward(data[group], name)
        print(f"analyzed {group}", flush=True)
        if args.fit_model:
            print(f"fitting {group} rewards ...", flush=True)
            fit[group] = fit_rewards(data[group], FIT_REWARDS)
    summary = {
        "dataset": "KuaiRand-Pure full author-day panel from data/ready.sqlite",
        "rewards": {
            "click": "is_click / impressions",
            "long_view": "long_view / impressions",
            "watch_fraction": "mean(min(play_time_ms / duration_ms, 1.0)) per impression",
            "like": "is_like / impressions",
            "follow": "is_follow / impressions",
            "social": "(is_like + is_comment + is_forward) / impressions",
            "profile_enter": "is_profile_enter / impressions",
        },
        "criteria": {"min_days": 5, "min_impressions": 10, "curve_bins": 6,
                     "fit_bins": 8},
        "results": results,
        "fit": fit if fit else None,
    }
    build_figure(results, args.out, fit if fit else None)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    print(f"wrote {args.json}")
    for group in ("standard", "random"):
        print(f"\n{group.upper()}")
        for name, _label, _sparse in REWARDS:
            r = results[group][name]
            ec = r["exposure_curve"]
            tc = r["time_curve"]
            print(
                f"  {name:14s} nonzero_arms={r['arms_with_nonzero_events']:4d} "
                f"exp_med={r['ratios']['exposure_click'].get('median')} "
                f"time_med={r['ratios']['time_click'].get('median')} "
                f"rate={r['overall_rate']:.5g}"
            )
            if name in ("click", "long_view", "watch_fraction"):
                print("    exp curve:", [round(x.get("median", 0), 3) for x in ec])
                print("    time curve:", [round(x.get("median", 0), 3) for x in tc])
        if fit:
            for name in FIT_REWARDS:
                f = fit[group][name]
                print(
                    f"  FIT {name:13s} α={f['alpha']:.4f} β={f['beta']:.4f} "
                    f"gain={f['improvement_pct']:.1f}% arms={f['n_arms']}"
                )


if __name__ == "__main__":
    main()
