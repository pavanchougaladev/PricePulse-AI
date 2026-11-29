"""Non-linear price optimisation on top of the ML demand model.

The demand model only returns units for the prices we ask it about, so a grid
search is limited to its candidate points. This module fits a smooth surrogate
(quadratic in log-price) to those model predictions and maximises it continuously
with SLSQP inside a window around the best grid price. The proposal is then
verified against the model's own predicted units, so the returned price can never
be worse than the grid result it replaces.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

SEARCH_SPAN = 0.15       # continuous search stays within ±15% of the best grid price
MIN_SURROGATE_R2 = 0.85  # do not trust a poorly fitted demand surface


def _fit_surrogate(prices: np.ndarray, units: np.ndarray):
    x = np.log(np.asarray(prices, dtype=float))
    y = np.log(np.maximum(np.asarray(units, dtype=float), 1e-6))
    X = np.column_stack([np.ones_like(x), x, x * x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return beta, (1 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0)


def _demand(beta, price):
    lp = np.log(np.asarray(price, dtype=float))
    return np.exp(beta[0] + beta[1] * lp + beta[2] * lp * lp)


def optimize(prices, units, cost: float, stock: float, objective: str,
             current_price: float, current_units: float,
             current_revenue: float, current_profit: float, bounds: tuple[float, float],
             min_margin: float = 0.0, predict_fn=None) -> dict:
    """Maximise the chosen objective over a continuous price range.

    ``prices``/``units`` are the ML model's predictions on the guardrail grid; they
    define the surrogate demand surface. ``predict_fn`` (optional) returns the model's
    predicted units for a price and is used to verify the proposal.
    """
    lo, hi = float(bounds[0]), float(bounds[1])
    prices = np.asarray(prices, dtype=float)
    units = np.asarray(units, dtype=float)
    beta, r2 = _fit_surrogate(prices, units)
    floor = max(lo, cost / (1 - min_margin)) if min_margin < 1 else lo

    def outcome(p: float, demand: float):
        sold = min(max(demand, 0.0), max(stock, 0.0))
        return p * sold, (p - cost) * sold

    def objective_score(p: float, demand: float) -> float:
        rev, prof = outcome(p, demand)
        if objective == "revenue":
            return rev
        if objective == "profit":
            return prof
        if objective == "growth":
            return rev if prof >= current_profit * 0.99 else -1e18 + prof
        return 0.5 * rev / max(current_revenue, 1e-6) + 0.5 * prof / max(abs(current_profit), 1e-6)

    grid_scores = np.array([objective_score(float(p), float(u)) for p, u in zip(prices, units)])
    grid_idx = int(np.argmax(grid_scores))
    p_grid = float(prices[grid_idx])
    grid_best = float(grid_scores[grid_idx])

    search_lo = max(lo, floor, p_grid * (1 - SEARCH_SPAN))
    search_hi = min(hi, p_grid * (1 + SEARCH_SPAN))
    if search_hi <= search_lo or r2 < MIN_SURROGATE_R2:
        return dict(price=round(p_grid, 2), method="grid (surface fit insufficient)",
                    surrogate_r2=round(float(r2), 3), converged=False, gain_vs_grid_pct=0.0,
                    score=grid_best, floor=round(lo, 2), ceiling=round(hi, 2), grid_price=round(p_grid, 2))

    constraints = []
    if objective == "growth":
        constraints.append(dict(
            type="ineq",
            fun=lambda x: float((x[0] - cost) * min(float(_demand(beta, x[0])), max(stock, 0.0))
                                - current_profit * 0.99),
        ))

    def surf_score(p: float) -> float:
        p = float(np.clip(p, search_lo, search_hi))
        return objective_score(p, float(_demand(beta, p)))

    best_p, best_s, ok = p_grid, -np.inf, False
    for start in (p_grid, current_price, 0.5 * (search_lo + search_hi), search_hi):
        try:
            res = minimize(lambda x: -surf_score(x[0]), x0=[float(np.clip(start, search_lo, search_hi))],
                           method="SLSQP", bounds=[(search_lo, search_hi)], constraints=constraints,
                           options=dict(maxiter=120, ftol=1e-7))
            p = float(np.clip(res.x[0], search_lo, search_hi))
            ok = ok or bool(res.success)
        except Exception:
            p = float(np.clip(start, search_lo, search_hi))
        s = surf_score(p)
        if np.isfinite(s) and s > best_s:
            best_p, best_s = p, s

    # Verify the proposal with the model itself; keep the grid price unless the
    # proposal genuinely improves the objective on predicted demand.
    if predict_fn is not None:
        u_prop = float(predict_fn(best_p))
    else:
        u_prop = float(np.interp(best_p, prices, units))
    prop_score = objective_score(best_p, u_prop)
    if not np.isfinite(prop_score) or prop_score <= grid_best * (1 + 1e-9):
        return dict(price=round(p_grid, 2), method="grid (continuous optimum not better)",
                    surrogate_r2=round(float(r2), 3), converged=ok, gain_vs_grid_pct=0.0,
                    score=grid_best, floor=round(lo, 2), ceiling=round(hi, 2), grid_price=round(p_grid, 2))

    return dict(
        price=round(float(np.clip(best_p, lo, hi)), 2),
        method="SLSQP on the fitted demand surface, verified against the model",
        surrogate_r2=round(float(r2), 3),
        converged=ok,
        gain_vs_grid_pct=round(float((prop_score / grid_best - 1) * 100), 3) if grid_best > 0 else 0.0,
        score=float(prop_score),
        floor=round(lo, 2), ceiling=round(hi, 2), grid_price=round(p_grid, 2),
    )
