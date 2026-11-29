"""Pricing engine: ML optimisation + competitor blending + inventory/flash rules + guardrails."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import date

import numpy as np
import pandas as pd

from . import data as D, model as mdl, optimizer, privacy

GRID_N = 48


@dataclass
class Settings:
    objective: str = "balanced"      # balanced | growth | revenue | profit
    comp_weight: float = 0.30        # 30% competitor, 70% ML model (as in the project brief)
    min_margin: float = 0.08         # never price below cost / (1 - min_margin)
    max_price_ratio: float = 1.35    # cap vs reference price
    max_step: float = 0.15           # max change per update vs current price
    auto_mode: bool = False
    approval_threshold: float = 0.10  # automated changes above this need a reviewer
    require_approval: bool = False
    optimizer: str = "grid"          # grid | nonlinear (SLSQP on a smooth ML surface)

    def to_dict(self):
        return asdict(self)


def rnd(p: float) -> float:
    return float(round(p) if p >= 100 else round(p, 1))


class PricingEngine:
    def __init__(self, bundle: dict):
        self.rules: dict[str, dict] = {}  # per-SKU pricing conditions, like a rules feed
        self.set_bundle(bundle)

    def set_rules(self, rules: dict[str, dict] | None):
        self.rules = rules or {}

    def rule(self, sku: str) -> dict:
        return self.rules.get(sku) or {}

    def set_bundle(self, bundle):
        self.model = bundle["model"]
        self.rf_model = bundle.get("rf_model")
        self.catalog: pd.DataFrame = bundle["catalog"].set_index("sku", drop=False)
        self.metrics = bundle["metrics"]
        self.importance = bundle["importance"]
        self.rf_importance = bundle.get("rf_importance", {})

    # ---------------------------------------------------------------- forecasting
    def predict_units(self, skus, price, comp, day: date) -> np.ndarray:
        rows = self.catalog.loc[list(skus)].reset_index(drop=True)
        X = mdl.build_frame(rows, price, comp, day)
        return np.expm1(self.model.predict(X)).clip(min=0.01)

    def bounds(self, sku: str, s: Settings):
        """Global guardrails, overridden by any per-SKU pricing rule."""
        c = self.catalog.loc[sku]
        r = self.rule(sku)
        lo = r.get("floor") or c.cost / (1 - s.min_margin)
        hi = r.get("ceiling") or c.ref_price * s.max_price_ratio
        lo = max(float(lo), float(c.cost) * 1.0001)
        return float(lo), float(max(float(hi), lo * 1.05))

    def max_step(self, sku: str, s: Settings) -> float:
        return float(self.rule(sku).get("max_step") or s.max_step)

    # ---------------------------------------------------------------- recommend
    def recommend_many(self, states: list[dict], day: date, s: Settings) -> list[dict]:
        """states: [{sku, current_price, comp_price, stock, flash_mult(optional), flash_ratio(optional)}]"""
        if not states:
            return []
        sk, prices, comps, spans = [], [], [], []
        grids = []
        for st in states:
            lo, hi = self.bounds(st["sku"], s)
            grid = np.linspace(lo, hi, GRID_N)
            grids.append(grid)
            allp = np.append(grid, st["current_price"])
            spans.append((len(prices), len(prices) + len(allp)))
            prices.extend(allp)
            comps.extend([st["comp_price"]] * len(allp))
            sk.extend([st["sku"]] * len(allp))
        units_all = self.predict_units(sk, prices, comps, day)
        prices = np.asarray(prices)

        out, finals = [], []
        for st, grid, (a, b) in zip(states, grids, spans):
            c = self.catalog.loc[st["sku"]]
            u = units_all[a:b - 1]
            u_cur = float(units_all[b - 1])
            stock = max(float(st["stock"]), 0.0)
            sold = np.minimum(u, stock)
            rev, prof = grid * sold, (grid - c.cost) * sold
            sold_cur = min(u_cur, stock)
            rev_cur, prof_cur = st["current_price"] * sold_cur, (st["current_price"] - c.cost) * sold_cur
            if s.objective == "revenue":
                score = rev
            elif s.objective == "profit":
                score = prof
            elif s.objective == "growth":
                # maximise revenue while keeping profit at least at today's level
                feasible = prof >= prof_cur * 0.99
                score = np.where(feasible, rev, -1e18 + prof)
            else:
                score = 0.5 * rev / max(rev_cur, 1e-6) + 0.5 * prof / max(abs(prof_cur), 1e-6)
            if s.optimizer == "nonlinear":
                opt = optimizer.optimize(grid, u, float(c.cost), stock, s.objective,
                                         float(st["current_price"]), u_cur, rev_cur, prof_cur,
                                         (float(lo), float(hi)), s.min_margin,
                                         predict_fn=lambda p: float(self.predict_units([st["sku"]], [p], [st["comp_price"]], day)[0]))
                p_ml = opt["price"]
                steps = [dict(name="Non-linear optimum (SLSQP)", price=rnd(p_ml),
                              note=(f"Quadratic log-price demand surface (R² {opt['surrogate_r2']}) maximised with SLSQP, "
                                    f"verified against the model ({opt['gain_vs_grid_pct']:+.2f}% vs the best grid point)"))]
            else:
                p_ml = float(grid[int(np.argmax(score))])
                steps = [dict(name="ML optimum", price=rnd(p_ml),
                              note=f"Best price on a {GRID_N}-point grid for the '{s.objective}' objective")]

            comp = float(st["comp_price"])
            p1 = (1 - s.comp_weight) * p_ml + s.comp_weight * comp
            steps.append(dict(name="Competitor blend", price=rnd(p1),
                              note=f"{round((1 - s.comp_weight) * 100)}% model + {round(s.comp_weight * 100)}% competitor price (₹{rnd(comp):,})"))

            # Customer segment personalization (Project Brief: "Customer segments")
            seg_name = st.get("customer_segment") or "Standard"
            seg_info = D.CUSTOMER_SEGMENTS.get(seg_name, D.CUSTOMER_SEGMENTS["Standard"])
            n_seg = int(st.get("segment_n") or 0)
            if seg_name == "Standard":
                seg_mult, priv = privacy.standard_multiplier(n_seg)
            else:
                seg_mult, priv = privacy.segment_multiplier(seg_name, float(seg_info["multiplier"]), n_seg)
            p_seg = p1 * seg_mult
            if seg_name != "Standard":
                seg_note = (f"{priv['reason']} - standard price applied" if priv["suppressed"]
                            else f"{seg_info['description']} (x{seg_mult:.3f}, ε={priv['epsilon']}, n={priv['n_orders']})")
                steps.append(dict(name=f"Customer segment ({seg_name})", price=rnd(p_seg), note=seg_note))

            u1 = float(np.interp(p_seg, grid, u))
            cover = stock / max(u1, 0.1)
            if cover < 3:
                adj = min(0.08, (3 - cover) / 3 * 0.08)
                note = f"Only {cover:.1f} days of stock left - nudge price up {adj * 100:.1f}%"
            elif cover > 30:
                adj = -min(0.08, (cover - 30) / 60 * 0.08)
                note = f"{cover:.0f} days of stock on hand - nudge price down {abs(adj) * 100:.1f}%"
            else:
                adj, note = 0.0, f"{cover:.0f} days of cover - no adjustment"
            p2 = p_seg * (1 + adj)
            steps.append(dict(name="Inventory rule", price=rnd(p2), note=note))

            tm = float(st.get("trend_mult", 1.0) or 1.0)
            p_trend = p2 * tm
            trend_note = (f"Live {c['category']} demand trend x{tm:.3f} from market intelligence"
                          if abs(tm - 1.0) > 1e-9 else "No live market-trend adjustment")
            steps.append(dict(name="Market trend", price=rnd(p_trend), note=trend_note))

            fm = float(st.get("flash_mult", 1.0) or 1.0)
            p3 = p_trend * fm
            steps.append(dict(name="Flash-sale multiplier", price=rnd(p3),
                              note=(f"Demand spike x{st.get('flash_ratio', 0):.1f} detected - emergency x{fm:.2f}"
                                    if fm > 1 else "No demand spike")))

            lo, hi = self.bounds(st["sku"], s)
            step = self.max_step(st["sku"], s)
            cur = float(st["current_price"])
            lo2 = max(lo, cur * (1 - step))
            hi2 = min(hi * (1.15 if fm > 1 else 1.0), cur * (1 + step))
            if lo2 > hi2:
                lo2 = hi2 = min(max(cur, lo), hi * 1.15)
            p4 = rnd(float(np.clip(p3, lo2, hi2)))
            rule_note = " · SKU rule" if self.rule(st["sku"]) else ""
            steps.append(dict(name="Guardrails", price=p4,
                              note=f"Floor ₹{rnd(lo):,} (min margin {s.min_margin * 100:.0f}%), max step ±{step * 100:.0f}%{rule_note}"))
            finals.append(p4)
            out.append(dict(sku=st["sku"], current_price=cur, recommended_price=p4, ml_price=rnd(p_ml), steps=steps,
                            floor=rnd(lo), ceiling=rnd(hi), max_step=step, days_of_cover=round(cover, 1), stock=stock,
                            comp_price=comp, flash_mult=fm, objective=s.objective, customer_segment=seg_name,
                            optimizer=s.optimizer, trend_mult=tm, segment_n=priv["n_orders"],
                            segment_suppressed=priv["suppressed"],
                            _cur=(sold_cur, rev_cur, prof_cur), _grid=(grid, u)))

        u_final = self.predict_units([o["sku"] for o in out], finals, comps_of(states), day)
        for o, st, uf in zip(out, states, u_final):
            c = self.catalog.loc[st["sku"]]
            stock = max(float(st["stock"]), 0.0)
            sold_f = min(float(uf), stock)
            sold_c, rev_c, prof_c = o.pop("_cur")
            grid, u = o.pop("_grid")
            p = o["recommended_price"]
            ea, eb = p * 0.92, p * 1.08
            ua, ub = np.interp([ea, eb], grid, u)
            local_el = float((np.log(ub) - np.log(ua)) / (np.log(eb) - np.log(ea))) if ua > 0 and ub > 0 else 0.0
            o.update(
                change_pct=round((p / o["current_price"] - 1) * 100, 2),
                exp_units_current=round(sold_c, 2), exp_units_recommended=round(sold_f, 2),
                exp_revenue_current=round(rev_c, 2), exp_revenue_recommended=round(p * sold_f, 2),
                exp_profit_current=round(prof_c, 2), exp_profit_recommended=round((p - c.cost) * sold_f, 2),
                est_elasticity=round(float(c.est_elasticity), 2), local_elasticity=round(local_el, 2),
            )
        return out

    def recommend(self, st: dict, day: date, s: Settings) -> dict:
        return self.recommend_many([st], day, s)[0]

    def demand_curve(self, st: dict, day: date, s: Settings, n: int = 40):
        sku = st["sku"]
        c = self.catalog.loc[sku]
        lo, hi = self.bounds(sku, s)
        lo, hi = lo * 0.98, hi * 1.02
        grid = np.linspace(lo, hi, n)
        u = self.predict_units([sku] * n, grid, [st["comp_price"]] * n, day)
        stock = max(float(st["stock"]), 0.0)
        sold = np.minimum(u, stock)
        return [dict(price=round(float(p), 2), units=round(float(x), 2), revenue=round(float(p * y), 2),
                     profit=round(float((p - c.cost) * y), 2)) for p, x, y in zip(grid, u, sold)]


def comps_of(states):
    return [st["comp_price"] for st in states]
