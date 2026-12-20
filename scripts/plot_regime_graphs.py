#!/usr/bin/env python3
"""Plot wide empirical-dynamics + persistent-attention graphs by regime.

Reads figures/regime_curves.json (12-bin exposure/time curves and fitted
parameters for five fields) and writes SVG graphs to graphs/:

  attention_dominant_ads.svg
  time_dominant_photo_search.svg
  fit_summary.svg

News, long-form OTT and short-video field graphs are intentionally omitted:
their fitted alpha is too small relative to beta, so the sustained-attention
and neglect model curves nearly overlap.

Each field graph is a single wide panel comparing, over 12 progress bins:
  1. median sustained attention = observed exposure-progress median (blue)
  2. median neglect             = observed elapsed-time-progress median (red)
  3. fitted persistent-attention model curve (n = t; orange dashed)

Both observed curves show median +/- IQR across arms, normalized by each
arm's own mean reward (no cross-arm reward averaging).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from svg_panel import Panel, esc, fnum  # noqa: E402

FIG = REPO / "figures"
OUT_DIR = REPO / "graphs"

COLORS = {
    "attention": "#2563eb",   # blue
    "neglect": "#dc2626",     # red
    "theory": "#059669",      # green (dashed)
    "ads": "#2563eb",
    "contested": "#d97706",
    "news": "#dc2626",
    "longform": "#7c3aed",
    "shortvideo": "#059669",
    "slate": "#334155",
    "gray": "#64748b",
}


def sigmoid(x: float) -> float:
    if x >= 0:
        if x > 60:
            return 1.0
        return 1.0 / (1.0 + math.exp(-x))
    if x < -60:
        return 0.0
    z = math.exp(x)
    return z / (1.0 + z)


def nice_ticks(lo: float, hi: float, target: int = 5):
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / target
    mag = 10 ** math.floor(math.log10(raw))
    step = mag
    for mult in (1, 2, 2.5, 5, 10):
        step = mult * mag
        if step >= raw:
            break
    start = math.ceil(lo / step) * step
    ticks = []
    v = start
    while v <= hi + 1e-9:
        ticks.append(round(v, 10))
        v += step
    return ticks, ticks[0], ticks[-1]


def model_curves(params, T: float, nbins: int = 12):
    """Model counterfactuals for sustained attention vs neglect.

    Returns two lists of (progress_bin, normalized_reward), both normalized to
    the common start value at t=1, n=1: mu_start = (L + U) / 2.

      sustained attention: arm recommended every period, n = t
      neglect:             arm not recommended, n = 1 fixed, t advances
    """
    alpha = params["alpha"]
    beta = params["beta"]
    L = params["L_med"]
    U = params["U_med"]
    base = (L + U) / 2.0
    sustained = []
    neglect = []
    for i in range(nbins):
        t = 1.0 + (i / (nbins - 1)) * (T - 1.0)
        mu_s = L + (U - L) * sigmoid(t ** alpha - t ** beta)
        mu_n = L + (U - L) * sigmoid(1.0 - t ** beta)
        norm = (lambda v: v / base) if base else (lambda v: 1.0)
        sustained.append((i + 1, norm(mu_s)))
        neglect.append((i + 1, norm(mu_n)))
    return sustained, neglect


def curve_points(curve):
    pts = []
    for rec in curve:
        if rec.get("n", 0) == 0:
            continue
        pts.append(
            {
                "x": rec["bin"],
                "median": rec["median"],
                "q25": rec["q25"],
                "q75": rec["q75"],
            }
        )
    return pts


def draw_curve(panel, pts, color, *, draw_band=True, dash=None, width=3.0, dots=True):
    if not pts:
        return
    if draw_band:
        panel.iqr_band(pts, color=color)
    line = [(p["x"], p["median"]) for p in pts]
    panel.polyline(line, color=color, width=width, dash=dash, clip=True)
    if dots:
        panel.dots(line, color=color, radius=3.2)


def auto_ylim(curves, theory):
    vals = []
    for curve in curves:
        for rec in curve:
            if rec.get("n", 0) == 0:
                continue
            vals.extend([rec["median"], rec["q25"], rec["q75"]])
    vals.extend(y for _x, y in theory)
    lo = min(vals)
    hi = max(vals)
    if lo >= 0 and hi <= 1.6:
        lo = max(0.0, lo)
    else:
        lo = lo - 0.05 * (hi - lo)
    span = hi - lo
    if span < 0.25:
        mid = (hi + lo) / 2.0
        lo = max(0.0, mid - 0.15)
        hi = mid + 0.15
    else:
        hi = hi + 0.08 * span
    ticks, _, top = nice_ticks(lo, hi, target=5)
    lo = min(lo, ticks[0])
    hi = max(hi, top)
    if hi <= lo:
        hi = lo + 0.1
    return (lo, hi), ticks


FIELD_CONFIGS = [
    {
        "key": "ads",
        "slug": "attention_dominant_ads",
        "title": "Attention-dominant: digital advertising campaigns (Criteo)",
        "subtitle": (
            "Criteo Attribution Modeling for Bidding · 674 campaigns · 16.47M impressions · "
            "reward = clicks / impressions"
        ),
        "panel_note": (
            "Wide 12-bin progress comparison; empirical curves are per-campaign normalized medians ± IQR; "
            "theory uses fitted α,β and median fitted L,U."
        ),
        "field": "Digital advertising / real-time bidding",
        "reward": "click rate per impression",
        "regime": "attention-dominant (α > β)",
        "source": "Criteo Attribution Modeling for Bidding Dataset (HuggingFace criteo/criteo-attribution-dataset, CC BY-NC-SA 4.0)",
        "caveat": (
            "Campaign-level cumulative attention; rising click rate may reflect campaign targeting optimization "
            "as well as familiarity. Conversion is 30-day-window right-censored and has β > α."
        ),
        "T": 31.0,
        "unit": "days",
    },
    {
        "key": "contested",
        "slug": "time_dominant_photo_search",
        "title": "Time-dominant (near boundary): photo search conversions (Unsplash Lite, high-conversion cohort)",
        "subtitle": (
            "Unsplash Lite · 11,290 photos with ≥20 search conversions in 2025 · 1.21M eligible photo-day rows · "
            "reward = conversions / lifetime views"
        ),
        "panel_note": (
            "Near-boundary time-dominant regime: β > α but the gap is small (α≈β); sustained attention and "
            "neglect both decay, and neglect falls faster because n is held fixed while t advances."
        ),
        "field": "Stock-photo search / image recommendation",
        "reward": "daily search conversions / lifetime stats_views",
        "regime": "time-dominant near boundary (β > α, α≈β)",
        "source": "Unsplash Lite Dataset (search conversions 2025), Unsplash dataset terms",
        "caveat": (
            "Panel includes only days with ≥1 conversion; denominator is a lifetime views snapshot (constant per "
            "photo); n_cum is cumulative 2025 search conversions. Near-diagonal exponents, not a clean CTR benchmark."
        ),
        "T": 365.0,
        "unit": "days",
    },
]


def draw_field_graph(cfg, field, out_dir: Path):
    exp_curve = field["curves"]["exposure"]
    params = {
        "alpha": field["alpha"],
        "beta": field["beta"],
        "L_med": field["L_med"],
        "U_med": field["U_med"],
    }
    sustained, neglect = model_curves(params, cfg["T"], nbins=12)
    ylim, yticks = auto_ylim([exp_curve], sustained + neglect)

    W, H = 1580, 800
    svg = []
    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" aria-label="{esc(cfg["title"])}">'
    )
    svg.append(
        """
        <style>
          text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI",
                 Helvetica, Arial, sans-serif; }
          .title { font-size: 24px; font-weight: 700; fill: #0f172a; }
          .subtitle { font-size: 12.5px; fill: #4b5563; }
          .panel-title { font-size: 16px; font-weight: 700; fill: #0f172a; }
          .panel-sub { font-size: 11.5px; fill: #64748b; }
          .axis-label { font-size: 12px; fill: #334155; font-weight: 600; }
          .tick { font-size: 11px; fill: #64748b; }
          .legend { font-size: 11.5px; fill: #334155; }
          .note { font-size: 11px; fill: #475569; }
          .small-note { font-size: 10px; fill: #64748b; }
          .cat-label { font-size: 11px; fill: #0f172a; }
          .fit-badge { font-size: 11.5px; fill: #1e293b; font-weight: 600; }
        </style>
        """
    )
    svg.append(f'<rect width="{W}" height="{H}" fill="#f8fafc"/>')
    svg.append(f'<text x="44" y="38" class="title">{esc(cfg["title"])}</text>')
    svg.append(f'<text x="44" y="61" class="subtitle">{esc(cfg["subtitle"])}</text>')
    svg.append(
        f'<text x="44" y="80" class="subtitle">'
        f'fitted α={params["alpha"]:.4g}, β={params["beta"]:.4g} → {esc(cfg["regime"])} · '
        f'fit gain {field["fit_gain"]:.1f}% · {esc(cfg["panel_note"])}</text>'
    )

    panel = Panel(
        svg,
        x=44, y=104, w=1492, h=505,
        title="Median sustained attention vs median neglect (12 time-progress bins)",
        subtitle=[
            "Blue: median sustained attention model — arm recommended every period (n=t), fitted α,β, median L,U.",
            "Red: median neglect model — arm NOT recommended (n fixed at 1) while t advances. Gray: observed exposure-progress median ± IQR.",
        ],
        xlim=(0.45, 12.55), ylim=ylim,
        xticks=list(range(1, 13)), yticks=yticks,
        xlabel=f"elapsed-time progress (12 ticks spanning t = 1 → T, T ≈ {cfg['T']:g} {cfg['unit']})",
        ylabel="normalized reward (start = 1)",
        clip_id="clip-field",
    )
    px, py, pw, ph = panel.plot_x, panel.plot_y, panel.plot_w, panel.plot_h
    panel.svg.append(
        f'<line x1="{fnum(px)}" y1="{fnum(panel.Y(1.0))}" '
        f'x2="{fnum(px + pw)}" y2="{fnum(panel.Y(1.0))}" '
        'stroke="#94a3b8" stroke-dasharray="5 5" stroke-width="1.2"/>'
    )
    for xt in range(1, 13):
        xx = panel.X(xt)
        panel.svg.append(
            f'<line x1="{fnum(xx)}" y1="{fnum(py + ph)}" '
            f'x2="{fnum(xx)}" y2="{fnum(py + ph + 7)}" stroke="#64748b" stroke-width="1.2"/>'
        )
    # empirical exposure-progress dynamic (context)
    draw_curve(panel, curve_points(exp_curve), COLORS["gray"], width=1.8, dots=False)
    # model counterfactual curves
    def _pts(pts):
        return [{"x": x, "median": y, "q25": y, "q75": y} for x, y in pts]
    draw_curve(panel, _pts(neglect), COLORS["neglect"], draw_band=False, width=3.4, dots=True)
    draw_curve(panel, _pts(sustained), COLORS["attention"], draw_band=False, width=3.4, dots=True)

    # horizontal legend below chart
    ly = 638
    items = [
        ("median sustained attention (model n=t, recommended)", COLORS["attention"]),
        ("median neglect (model n=1 fixed, not recommended)", COLORS["neglect"]),
        ("observed exposure-progress median ± IQR (empirical context)", COLORS["gray"]),
    ]
    lx = 60
    for label, color in items:
        svg.append(
            f'<line x1="{fnum(lx)}" y1="{ly}" x2="{fnum(lx + 42)}" y2="{ly}" '
            f'stroke="{color}" stroke-width="3.2"/>'
        )
        svg.append(f'<text x="{fnum(lx + 50)}" y="{ly + 4}" class="legend">{esc(label)}</text>')
        lx += 500

    # footer note box
    fy = 664
    svg.append(
        f'<rect x="44" y="{fy}" width="{W - 88}" height="112" rx="8" fill="#ffffff" stroke="#e5e7eb"/>'
    )
    lines = [
        f"Field: {cfg['field']} · reward: {cfg['reward']} · fitted α={params['alpha']:.4g}, β={params['beta']:.4g} → {cfg['regime']} · fit gain {field['fit_gain']:.1f}%.",
        f"Arms: {field['n_arms']:,} · fitted median L={params['L_med']:.4g}, U={params['U_med']:.4g}; source: {cfg['source']}.",
        "Definitions: sustained attention = arm recommended every period (n=t); neglect = arm NOT recommended (n held fixed at 1) while elapsed time t advances.",
        "Model curves use fitted shared α,β and median fitted L,U, normalized to the common start at t=1 (L+U)/2. Gray empirical curve is per-arm normalized (no cross-arm average).",
        f"Caveat: {cfg['caveat']}",
    ]
    for i, line in enumerate(lines):
        cls = "note" if i < 2 else "small-note"
        svg.append(f'<text x="58" y="{fy + 19 + 16 * i}" class="{cls}">{esc(line)}</text>')
    svg.append("</svg>")
    out_svg = out_dir / f"{cfg['slug']}.svg"
    out_svg.write_text("\n".join(svg), encoding="utf-8")
    return out_svg


def draw_summary(data, out_dir: Path):
    pts = [
        ("Ads: Criteo click", data["ads"], COLORS["ads"]),
        ("Photo search: Unsplash Lite ≥20 conv.", data["contested"], COLORS["contested"]),
        ("News: MIND-small", data["news"], COLORS["news"]),
        ("Long-form: ContentWise", data["longform"], COLORS["longform"]),
        (
            "E-commerce: RetailRocket",
            {"alpha": 0.3550, "beta": 0.5070},
            COLORS["slate"],
        ),
    ]
    W, H = 1440, 900
    svg = []
    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        'role="img" aria-label="Fitted alpha vs beta across fields">'
    )
    svg.append(
        """
        <style>
          text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
          .title { font-size: 24px; font-weight: 700; fill: #0f172a; }
          .subtitle { font-size: 12.5px; fill: #4b5563; }
          .axis-label { font-size: 12.5px; fill: #334155; font-weight: 600; }
          .tick { font-size: 11px; fill: #64748b; }
          .note { font-size: 11px; fill: #475569; }
          .cat-label { font-size: 11.5px; fill: #0f172a; }
          .small-note { font-size: 10px; fill: #64748b; }
        </style>
        """
    )
    svg.append(f'<rect width="{W}" height="{H}" fill="#f8fafc"/>')
    svg.append('<text x="54" y="42" class="title">Industry-agnostic detector: fitted (α, β) by field</text>')
    svg.append(
        '<text x="54" y="67" class="subtitle">'
        "α > β (below diagonal) = attention-dominant; near diagonal = near-boundary (β≈α); β > α (above diagonal) = time-dominant."
        "</text>"
    )
    panel = Panel(
        svg, x=60, y=105, w=1320, h=690,
        title="", subtitle=[],
        xlim=(0.0, 1.08), ylim=(0.0, 1.08),
        xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        xlabel="fitted α (attention exponent)",
        ylabel="fitted β (time exponent)",
        clip_id="clip-summary",
    )
    px, py, pw, ph = panel.plot_x, panel.plot_y, panel.plot_w, panel.plot_h
    d = f"M{fnum(px)} {fnum(panel.Y(0))} L{fnum(panel.X(1.08))} {fnum(panel.Y(0))} L{fnum(panel.X(1.08))} {fnum(panel.Y(1.08))} Z"
    svg.append(f'<path d="{d}" fill="#dbeafe" fill-opacity="0.38" stroke="none"/>')
    d = f"M{fnum(px)} {fnum(panel.Y(0))} L{fnum(px)} {fnum(panel.Y(1.08))} L{fnum(panel.X(1.08))} {fnum(panel.Y(1.08))} Z"
    svg.append(f'<path d="{d}" fill="#ffedd5" fill-opacity="0.55" stroke="none"/>')
    panel.polyline([(0, 0), (1.08, 1.08)], color="#64748b", width=1.5, dash="6 4", clip=True)
    panel.text(px + pw - 12, py + 26, "β > α: time-dominant", anchor="end", cls="note", fill="#9a3412", weight="600")
    panel.text(px + 12, py + ph - 20, "α > β: attention-dominant", cls="note", fill="#1d4ed8", weight="600")
    panel.text(px + 600, py + 28, "near diagonal α ≈ β: near-boundary", anchor="middle", cls="note", fill="#92400e", weight="600")

    offsets = {
        "Ads: Criteo click": (12, 4),
        "Photo search: Unsplash Lite ≥20 conv.": (12, 4),
        "News: MIND-small": (12, -8),
        "Long-form: ContentWise": (12, -8),
                "E-commerce: RetailRocket": (12, 20),
    }
    for label, p, color in pts:
        alpha, beta = p["alpha"], p["beta"]
        cx, cy = panel.X(alpha), panel.Y(beta)
        svg.append(
            f'<circle cx="{fnum(cx)}" cy="{fnum(cy)}" r="6.5" fill="{color}" '
            'stroke="#ffffff" stroke-width="1.3"/>'
        )
        dx, dy = offsets.get(label, (12, 4))
        panel.text(cx + dx, cy + dy, label, cls="cat-label", fill="#0f172a")
        panel.text(cx + dx, cy + dy + 14, f"α={alpha:.3g}, β={beta:.3g}", cls="small-note")

    svg.append(
        '<text x="60" y="835" class="small-note">'
        "Points: Criteo click (ads, attention-dominant), Unsplash Lite ≥20 conversions (photo search, near-boundary time-dominant), "
        "MIND click (news), ContentWise engagement (long-form OTT), RetailRocket conversion (e-commerce).</text>"
    )
    svg.append(
        '<text x="60" y="854" class="small-note">'
        "Exponents are in each dataset's native n/age units; α vs β ordering is unit-sensitive. "
        "Photo search sits near the diagonal but falls on the time-dominant side (α=0.146, β=0.192); no clean empirical contested cohort confirmed. "
        "News, long-form OTT and short-video field graphs omitted: fitted α is too small relative to β, so sustained-attention and neglect curves nearly overlap.</text>"
    )
    svg.append("</svg>")
    out = out_dir / "fit_summary.svg"
    out.write_text("\n".join(svg), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    data = json.loads((FIG / "regime_curves.json").read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for cfg in FIELD_CONFIGS:
        out = draw_field_graph(cfg, data[cfg["key"]], args.out_dir)
        print(f"wrote {out}")
    out = draw_summary(data, args.out_dir)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
