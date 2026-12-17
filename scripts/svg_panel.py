"""Minimal stdlib-only SVG plotting helpers (Panel axes, lines, bands, text)."""

from __future__ import annotations

import math


# --------------------------------------------------------------------------- #
# SVG helpers
# --------------------------------------------------------------------------- #
def esc(s: object) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def fnum(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


class Panel:
    def __init__(
        self,
        svg: list[str],
        *,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        subtitle: list[str],
        xlim: tuple[float, float],
        ylim: tuple[float, float],
        xticks: list[float],
        yticks: list[float],
        xlabel: str,
        ylabel: str,
        xscale: str = "linear",
        xticklabels: dict[float, str] | None = None,
        yticklabels: dict[float, str] | None = None,
        clip_id: str = "clip",
    ) -> None:
        self.svg = svg
        self.x, self.y, self.w, self.h = x, y, w, h
        self.xlim, self.ylim = xlim, ylim
        self.xscale = xscale
        self.plot_x = x + 72
        self.plot_y = y + (80 if len(subtitle) > 1 else 66)
        self.plot_w = w - 94
        self.plot_h = h - (self.plot_y - y) - 44
        self.clip_id = clip_id

        svg.append(
            f'<rect x="{fnum(x)}" y="{fnum(y)}" width="{fnum(w)}" '
            f'height="{fnum(h)}" rx="10" fill="#ffffff" stroke="#e5e7eb"/>'
        )
        svg.append(
            f'<text x="{fnum(x + 16)}" y="{fnum(y + 24)}" class="panel-title">'
            f"{esc(title)}</text>"
        )
        for i, line in enumerate(subtitle):
            svg.append(
                f'<text x="{fnum(x + 16)}" y="{fnum(y + 42 + 14 * i)}" '
                f'class="panel-sub">{esc(line)}</text>'
            )
        svg.append(
            f'<text x="{fnum(x + 16)}" y="{fnum(y + h - 12)}" '
            f'class="note">{esc(xlabel)}</text>'
        )
        svg.append(
            f'<text x="{fnum(x + 12)}" y="{fnum(self.plot_y - 9)}" '
            f'class="axis-label">{esc(ylabel)}</text>'
        )

        px, py, pw, ph = self.plot_x, self.plot_y, self.plot_w, self.plot_h
        svg.append(
            f'<defs><clipPath id="{clip_id}"><rect x="{fnum(px)}" '
            f'y="{fnum(py)}" width="{fnum(pw)}" height="{fnum(ph)}"/>'
            "</clipPath></defs>"
        )
        svg.append(
            f'<rect x="{fnum(px)}" y="{fnum(py)}" width="{fnum(pw)}" '
            f'height="{fnum(ph)}" fill="#fbfcfe" stroke="#e5e7eb"/>'
        )

        # grid + ticks
        for yt in yticks:
            yy = self.Y(yt)
            if py - 0.1 <= yy <= py + ph + 0.1:
                svg.append(
                    f'<line x1="{fnum(px)}" y1="{fnum(yy)}" x2="{fnum(px + pw)}" '
                    f'y2="{fnum(yy)}" stroke="#e8ecf2" stroke-width="1"/>'
                )
                label = (yticklabels or {}).get(yt, fnum(yt))
                svg.append(
                    f'<text x="{fnum(px - 8)}" y="{fnum(yy + 3.5)}" '
                    f'text-anchor="end" class="tick">{esc(label)}</text>'
                )
        for xt in xticks:
            xx = self.X(xt)
            if px - 0.1 <= xx <= px + pw + 0.1:
                svg.append(
                    f'<line x1="{fnum(xx)}" y1="{fnum(py)}" x2="{fnum(xx)}" '
                    f'y2="{fnum(py + ph)}" stroke="#f0f2f7" stroke-width="1"/>'
                )
                label = (xticklabels or {}).get(xt, fnum(xt))
                svg.append(
                    f'<text x="{fnum(xx)}" y="{fnum(py + ph + 16)}" '
                    f'text-anchor="middle" class="tick">{esc(label)}</text>'
                )
        svg.append(
            f'<line x1="{fnum(px)}" y1="{fnum(py + ph)}" '
            f'x2="{fnum(px + pw)}" y2="{fnum(py + ph)}" stroke="#9ca3af"/>'
        )
        svg.append(
            f'<line x1="{fnum(px)}" y1="{fnum(py)}" x2="{fnum(px)}" '
            f'y2="{fnum(py + ph)}" stroke="#9ca3af"/>'
        )

    def _tx(self, x: float) -> float:
        if self.xscale == "log":
            return math.log10(x)
        if self.xscale == "log1p":
            return math.log10(x + 1.0)
        return x

    def X(self, x: float) -> float:
        x0 = self._tx(self.xlim[0])
        x1 = self._tx(self.xlim[1])
        return self.plot_x + (self._tx(x) - x0) / (x1 - x0) * self.plot_w

    def Y(self, y: float) -> float:
        y0, y1 = self.ylim
        return self.plot_y + self.plot_h - (y - y0) / (y1 - y0) * self.plot_h

    def clipped_points(self, pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        y0, y1 = self.ylim
        out = []
        for x, y in pts:
            out.append((self.X(x), self.Y(min(max(y, y0), y1))))
        return out

    def polyline(
        self,
        pts: list[tuple[float, float]],
        *,
        color: str,
        width: float = 2.4,
        dash: str | None = None,
        opacity: float = 1.0,
        clip: bool = False,
        clip_id: str | None = None,
    ) -> None:
        mapped = self.clipped_points(pts)
        d = " ".join(
            f'{"M" if i == 0 else "L"}{fnum(px)} {fnum(py)}'
            for i, (px, py) in enumerate(mapped)
        )
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        cid = clip_id or self.clip_id
        clip_attr = f' clip-path="url(#{cid})"' if clip else ""
        self.svg.append(
            f'<path d="{d}" fill="none" stroke="{color}" '
            f'stroke-width="{width}" stroke-linejoin="round" '
            f'stroke-linecap="round" opacity="{opacity}"{extra}{clip_attr}/>'
        )

    def dots(
        self,
        pts: list[tuple[float, float]],
        *,
        color: str,
        radius: float = 3.2,
    ) -> None:
        for x, y in pts:
            px, py = self.X(x), self.Y(y)
            self.svg.append(
                f'<circle cx="{fnum(px)}" cy="{fnum(py)}" r="{radius}" '
                f'fill="#ffffff" stroke="{color}" stroke-width="1.8"/>'
            )

    def iqr_band(self, points: list[dict], *, color: str) -> None:
        mapped = []
        for p in points:
            mapped.append(
                (
                    self.X(p["x"]),
                    self.Y(min(max(p["q25"], self.ylim[0]), self.ylim[1])),
                    self.Y(min(max(p["q75"], self.ylim[0]), self.ylim[1])),
                )
            )
        if not mapped:
            return
        upper = [(x, y75) for x, _y25, y75 in mapped]
        lower = [(x, y25) for x, y25, _y75 in reversed(mapped)]
        poly = upper + lower
        d = " ".join(
            f'{"M" if i == 0 else "L"}{fnum(px)} {fnum(py)}'
            for i, (px, py) in enumerate(poly)
        ) + " Z"
        self.svg.append(
            f'<path d="{d}" fill="{color}" fill-opacity="0.13" '
            f'stroke="none" clip-path="url(#{self.clip_id})"/>'
        )

    def text(
        self,
        x: float,
        y: float,
        s: str,
        *,
        cls: str = "note",
        fill: str | None = None,
        anchor: str = "start",
        weight: str | None = None,
    ) -> None:
        style = f' fill="{fill}"' if fill else ""
        if weight:
            style += f' font-weight="{weight}"'
        self.svg.append(
            f'<text x="{fnum(x)}" y="{fnum(y)}" text-anchor="{anchor}" '
            f'class="{cls}"{style}>{esc(s)}</text>'
        )

    def legend_line(
        self, x: float, y: float, label: str, color: str, *, dash: str | None = None
    ) -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.svg.append(
            f'<line x1="{fnum(x)}" y1="{fnum(y)}" x2="{fnum(x + 26)}" '
            f'y2="{fnum(y)}" stroke="{color}" stroke-width="2.4"{extra}/>'
        )
        self.svg.append(
            f'<text x="{fnum(x + 32)}" y="{fnum(y + 4)}" class="legend">'
            f"{esc(label)}</text>"
        )
