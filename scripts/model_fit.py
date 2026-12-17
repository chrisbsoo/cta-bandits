"""Small stdlib-only weighted nonlinear least-squares helpers for the bandit model.

Fits shared (alpha, beta) with per-arm constrained L, U for
    y_i(t) = L_i + (U_i - L_i) * sigmoid(n_t**alpha - age_t**beta).
"""

from __future__ import annotations

import math


GRID_MIN = 0.0002
GRID_MAX = 1.0
GRID_N = 32
N_BINS = 8


def sigmoid(x: float) -> float:
    if x >= 0:
        if x > 60:
            return 1.0
        return 1.0 / (1.0 + math.exp(-x))
    if x < -60:
        return 0.0
    z = math.exp(x)
    return z / (1.0 + z)


def fit_arm_stats(rows, alpha: float, beta: float):
    """Weighted constrained LS for one arm at fixed (alpha, beta).

    rows: list of (log_n, log_age, reward, weight)
    Returns (sse, weight_sum, L, U).
    """
    W = S1 = S2 = S3 = B1 = B2 = YY = Ysum = 0.0
    for lnn, lna, y, w in rows:
        ea = alpha * lnn
        eb = beta * lna
        xa = math.inf if ea > 60 else math.exp(ea)
        xb = math.inf if eb > 60 else math.exp(eb)
        s = sigmoid(xa - xb)
        x1 = 1.0 - s
        x2 = s
        W += w
        Ysum += w * y
        S1 += w * x1 * x1
        S2 += w * x1 * x2
        S3 += w * x2 * x2
        B1 += w * x1 * y
        B2 += w * x2 * y
        YY += w * y * y

    def calc(L: float, U: float) -> float:
        return (
            YY
            - 2.0 * L * B1
            - 2.0 * U * B2
            + L * L * S1
            + 2.0 * L * U * S2
            + U * U * S3
        )

    det = S1 * S3 - S2 * S2
    best = None
    if abs(det) > 1e-14:
        L = (B1 * S3 - B2 * S2) / det
        U = (S1 * B2 - S2 * B1) / det
        if 0.0 <= L <= U <= 1.0:
            best = (calc(L, U), L, U)
    candidates = []
    if S3 > 1e-14:
        candidates.append((0.0, max(0.0, min(1.0, B2 / S3))))
    if S1 > 1e-14:
        candidates.append((max(0.0, min(1.0, (B1 - S2) / S1)), 1.0))
    if W > 0:
        c = max(0.0, min(1.0, Ysum / W))
        candidates.append((c, c))
    for L, U in candidates:
        if L > U:
            continue
        sse = calc(L, U)
        if best is None or sse < best[0]:
            best = (sse, L, U)
    if best is None:
        c = max(0.0, min(1.0, Ysum / W if W else 0.0))
        best = (0.0, c, c)
    return max(0.0, best[0]), W, best[1], best[2]


def objective(arms, alpha: float, beta: float) -> float:
    total = 0.0
    total_w = 0.0
    for arm in arms:
        sse, w, _L, _U = fit_arm_stats(arm["fit"], alpha, beta)
        total += sse
        total_w += w
    return total / total_w if total_w else float("inf")


def baseline_mse(arms) -> float:
    """Weighted MSE of the best constant-per-arm prediction."""
    total = 0.0
    total_w = 0.0
    for arm in arms:
        rows = arm["fit"]
        W = sum(r[3] for r in rows)
        ys = sum(r[3] * r[2] for r in rows)
        yy = sum(r[3] * r[2] * r[2] for r in rows)
        c = max(0.0, min(1.0, ys / W if W else 0.0))
        total += yy - 2.0 * c * ys + c * c * W
        total_w += W
    return total / total_w if total_w else float("inf")


def fit_ab(arms):
    grid = [
        GRID_MIN * (GRID_MAX / GRID_MIN) ** (i / (GRID_N - 1))
        for i in range(GRID_N)
    ]
    scored = []
    for a in grid:
        for b in grid:
            scored.append((objective(arms, a, b), a, b))
    scored.sort()

    starts = []
    for m, a, b in scored:
        if len(starts) >= 5:
            break
        la, lb = math.log(a), math.log(b)
        if all(
            max(abs(la - math.log(sa)), abs(lb - math.log(sb))) > 0.35
            for _sm, sa, sb in starts
        ):
            starts.append((m, a, b))

    best_mse = float("inf")
    best_a = best_b = None
    for start_m, start_a, start_b in starts:
        a, b, m = start_a, start_b, start_m
        step = 0.08
        for _ in range(50):
            improved = False
            for da, db in (
                (1, 0), (-1, 0), (0, 1), (0, -1),
                (1, 1), (1, -1), (-1, 1), (-1, -1),
            ):
                na = min(GRID_MAX, max(GRID_MIN, a * math.exp(da * step)))
                nb = min(GRID_MAX, max(GRID_MIN, b * math.exp(db * step)))
                if na == a and nb == b:
                    continue
                mm = objective(arms, na, nb)
                if mm < m - 1e-13:
                    m, a, b = mm, na, nb
                    improved = True
                    break
            if not improved:
                step *= 0.5
                if step < 0.0008:
                    break
        if m < best_mse:
            best_mse, best_a, best_b = m, a, b
    return best_a, best_b, best_mse
