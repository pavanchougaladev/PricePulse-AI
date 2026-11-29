"""Real-time market-trend adaptation from supervised ML + live market intelligence.

A pooled ridge model learns next-7-day category demand from recent demand
momentum, own/competitor price position, price moves and the forward calendar
(festival shift). Category totals are used instead of single-SKU units because
they carry far less Poisson noise, so the forecast beats a naive trailing-mean
baseline out of sample.

The fitted model is re-scored every few seconds on live inputs - current
competitor prices from the market feed, current prices, and live order velocity
from the demand stream - producing a small, capped price tilt per category. The
pricing engine applies that tilt as its own step for every SKU in the category,
so a market shift moves prices without retraining the main demand model.

Training happens at REFIT_SECONDS; scoring at RESCORE_SECONDS. Evaluation uses
a time-ordered holdout, so the reported R2 / MAE / skill are out-of-sample.
"""
from __future__ import annotations

import time
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import data as D

TRAIN_WINDOW_DAYS = 365   # history used for the supervised fit
HOLDOUT_DAYS = 30         # most recent days held out for evaluation
LAG_DAYS = 7              # trailing window used as a feature
TARGET_DAYS = 7           # forward window the model predicts
MAX_TILT = 0.05           # market intelligence is a tilt, not a price driver
LIVE_WEIGHT = 0.30        # weight on live order velocity vs model forecast
TILT_GAIN = 0.50          # demand signal -> price tilt
REFIT_SECONDS = 300       # retrain cadence (see Store.refresh_market)
RESCORE_SECONDS = 10      # live scoring cadence (see intelligence_loop)

BASE_FEATURES = ["log_trail", "trend_3v7", "momentum_7v14", "price_ratio", "comp_ratio",
                 "comp_gap", "price_mom", "comp_mom", "fest_shift"]

DRIVER_NAMES = {
    "log_trail": "trailing demand level",
    "trend_3v7": "3-day vs 7-day momentum",
    "momentum_7v14": "week-over-week demand",
    "price_ratio": "own price vs reference",
    "comp_ratio": "competitor price vs reference",
    "comp_gap": "competitor price gap",
    "price_mom": "own price move",
    "comp_mom": "competitor price move",
    "fest_shift": "festival days in the next week",
}


def _fest_frac(day: date, start: int, days: int) -> float:
    return sum(D.is_festival(day + timedelta(days=k)) for k in range(start, start + days)) / days


def _panel(catalog: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """One row per category-day with trailing features and the forward target."""
    h = hist.copy()
    h["date"] = pd.to_datetime(h["date"])
    cat = catalog.set_index("sku")
    h["category"] = h["sku"].map(cat["category"])
    h["ref_price"] = h["sku"].map(cat["ref_price"])
    h["price_ratio"] = h["price"] / h["ref_price"]
    h["comp_ratio"] = h["comp_price"] / h["ref_price"]
    g = (h.groupby(["category", "date"])
           .agg(units=("units", "sum"), price_ratio=("price_ratio", "mean"),
                comp_ratio=("comp_ratio", "mean"))
           .reset_index())

    frames = []
    for category, x in g.groupby("category", sort=False):
        x = x.sort_values("date").reset_index(drop=True)
        n = len(x)
        units = x["units"].to_numpy(float)
        cs = np.concatenate([[0.0], np.cumsum(units)])

        def window(k: int, offset: int = 0) -> np.ndarray:
            out = np.full(n, np.nan)
            out[k + offset - 1:] = (cs[k + offset:] - cs[offset:n - k + 1]) / k
            return out

        trail7, trail3, prior7 = window(LAG_DAYS), window(3), window(LAG_DAYS, LAG_DAYS)
        forward = np.full(n, np.nan)
        forward[:n - TARGET_DAYS] = (cs[TARGET_DAYS + 1:] - cs[1:n - TARGET_DAYS + 1]) / TARGET_DAYS

        pr, cr = x["price_ratio"].to_numpy(float), x["comp_ratio"].to_numpy(float)
        pr7 = pd.Series(pr).rolling(LAG_DAYS).mean().to_numpy()
        cr7 = pd.Series(cr).rolling(LAG_DAYS).mean().to_numpy()
        pr_prior = pd.Series(pr).rolling(LAG_DAYS).mean().shift(LAG_DAYS).to_numpy()
        cr_prior = pd.Series(cr).rolling(LAG_DAYS).mean().shift(LAG_DAYS).to_numpy()

        d = pd.to_datetime(x["date"])
        fest_shift = np.array([_fest_frac(z.date(), 1, TARGET_DAYS) - _fest_frac(z.date(), -LAG_DAYS + 1, LAG_DAYS)
                               for z in d])
        frames.append(pd.DataFrame({
            "date": d, "category": category, "units": units,
            "trailing_7": trail7, "forward_units": forward,
            "log_trail": np.log1p(trail7),
            "trend_3v7": trail3 / np.maximum(trail7, 1e-6) - 1.0,
            "momentum_7v14": trail7 / np.maximum(prior7, 1e-6) - 1.0,
            "price_ratio": pr7, "comp_ratio": cr7,
            "comp_gap": cr7 - pr7,
            "price_mom": pr7 / np.maximum(pr_prior, 1e-6) - 1.0,
            "comp_mom": cr7 / np.maximum(cr_prior, 1e-6) - 1.0,
            "fest_shift": fest_shift,
        }))
    if not frames:
        return pd.DataFrame(columns=["date", "category", "units", "trailing_7", "forward_units", *BASE_FEATURES])
    out = pd.concat(frames, ignore_index=True)
    out = pd.get_dummies(out, columns=["category"], prefix="cat")
    return out.dropna(subset=["forward_units", "trailing_7", *BASE_FEATURES]).reset_index(drop=True)


def _design(panel: pd.DataFrame, features: list[str]) -> np.ndarray:
    return panel[features].to_numpy(float)


def _fit(panel: pd.DataFrame, features: list[str]) -> dict:
    X = _design(panel, features)
    y = (np.log1p(panel["forward_units"].to_numpy(float))
         - np.log1p(panel["trailing_7"].to_numpy(float)))
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    Xb = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    penalty = 1.0 * np.eye(Xb.shape[1])
    penalty[0, 0] = 0.0  # never shrink the intercept
    beta = np.linalg.solve(Xb.T @ Xb + penalty, Xb.T @ y)
    return dict(beta=beta, mu=mu, sd=sd, features=features)


def _predict(bundle: dict, panel: pd.DataFrame) -> np.ndarray:
    X = _design(panel, bundle["features"])
    Xb = np.column_stack([np.ones(len(X)), (X - bundle["mu"]) / bundle["sd"]])
    base = panel["trailing_7"].to_numpy(float)
    return np.expm1(np.log1p(base) + Xb @ bundle["beta"]).clip(min=0.05)


def train(catalog: pd.DataFrame, hist: pd.DataFrame) -> dict:
    """Fit the supervised forward-demand model and evaluate it on a time holdout."""
    t0 = time.time()
    h = hist.copy()
    h["date"] = pd.to_datetime(h["date"])
    cutoff = h["date"].max() - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
    panel = _panel(catalog, h[h["date"] >= cutoff])
    if len(panel) < 100:
        panel = _panel(catalog, h)
    categories = sorted(catalog["category"].unique())
    features = BASE_FEATURES + [f"cat_{c}" for c in categories if f"cat_{c}" in panel.columns]

    metrics = dict(r2=None, mae=None, baseline_mae=None, skill=None,
                   directional_accuracy=None, holdout_days=HOLDOUT_DAYS)
    dates = np.sort(panel["date"].unique())
    if len(dates) > HOLDOUT_DAYS + 10:
        cutoff_ts = dates[-HOLDOUT_DAYS]
        tr, te = panel[panel["date"] < cutoff_ts], panel[panel["date"] >= cutoff_ts]
        if len(tr) >= 100 and len(te) >= 20:
            eval_bundle = _fit(tr, features)
            actual = te["forward_units"].to_numpy(float)
            base = te["trailing_7"].to_numpy(float)
            pred = _predict(eval_bundle, te)
            mae = float(np.abs(pred - actual).mean())
            base_mae = float(np.abs(base - actual).mean())
            ss_res = float(((actual - pred) ** 2).sum())
            ss_tot = float(((actual - actual.mean()) ** 2).sum())
            pred_dir = np.sign(pred - base)
            act_dir = np.sign(actual - base)
            mask = act_dir != 0
            hit = float((pred_dir[mask] == act_dir[mask]).mean()) if mask.any() else 0.0
            metrics.update(
                r2=round(1 - ss_res / max(ss_tot, 1e-9), 3),
                mae=round(mae, 2),
                baseline_mae=round(base_mae, 2),
                skill=round(1 - mae / max(base_mae, 1e-9), 3),
                directional_accuracy=round(hit, 3),
                holdout_rows=int(len(te)),
            )

    bundle = _fit(panel, features)
    imp = sorted(zip(features, np.abs(bundle["beta"][1:])), key=lambda kv: -kv[1])
    drivers = [dict(feature=DRIVER_NAMES.get(k, k.replace("cat_", "category: ")),
                    weight=round(float(v), 4)) for k, v in imp[:6]]
    return dict(
        **bundle,
        algorithm="Ridge regression (7-day-ahead category demand)",
        target=f"category units over the next {TARGET_DAYS} days",
        rows=int(len(panel)),
        window_days=TRAIN_WINDOW_DAYS,
        trained_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        trained_ts=time.time(),
        train_seconds=round(time.time() - t0, 2),
        drivers=drivers,
        **metrics,
    )


def _history_features(hist: pd.DataFrame, catalog: pd.DataFrame):
    """Per-category trailing demand/price aggregates from history."""
    h = hist.copy()
    h["date"] = pd.to_datetime(h["date"])
    cat = catalog.set_index("sku")
    h["category"] = h["sku"].map(cat["category"])
    h["ref_price"] = h["sku"].map(cat["ref_price"])
    h["price_ratio"] = h["price"] / h["ref_price"]
    h["comp_ratio"] = h["comp_price"] / h["ref_price"]
    g = (h.groupby(["category", "date"])
           .agg(units=("units", "sum"), price_ratio=("price_ratio", "mean"),
                comp_ratio=("comp_ratio", "mean"))
           .reset_index())
    out = {}
    for category, x in g.groupby("category"):
        x = x.sort_values("date").reset_index(drop=True)
        u = x["units"].to_numpy(float)
        if len(u) < 2 * LAG_DAYS:
            continue
        out[category] = dict(
            trailing_7=float(u[-LAG_DAYS:].mean()),
            trailing_3=float(u[-3:].mean()),
            prior_7=float(u[-2 * LAG_DAYS:-LAG_DAYS].mean()),
            price_prior=float(x["price_ratio"].to_numpy()[-2 * LAG_DAYS:-LAG_DAYS].mean()),
            comp_prior=float(x["comp_ratio"].to_numpy()[-2 * LAG_DAYS:-LAG_DAYS].mean()),
        )
    return out


def score(bundle: dict, catalog: pd.DataFrame, hist: pd.DataFrame, state: dict,
          live_rates: dict[str, float] | None = None) -> dict:
    """Score the model on live inputs and derive category and per-SKU tilts."""
    c = catalog.set_index("sku")
    hist_feat = _history_features(hist, catalog)
    live = live_rates or {}
    today = date.today()

    agg: dict[str, dict] = {}
    for sku, st in state.items():
        if sku not in c.index:
            continue
        category = c.loc[sku, "category"]
        ref = float(c.loc[sku, "ref_price"])
        a = agg.setdefault(category, dict(price=0.0, comp=0.0, n=0))
        a["price"] += float(st["current_price"]) / ref
        a["comp"] += float(st["comp_price"]) / ref
        a["n"] += 1

    rows = []
    for category in D.CATEGORIES:
        hf = hist_feat.get(category)
        if not hf or not agg.get(category):
            continue
        price_ratio = agg[category]["price"] / agg[category]["n"]
        comp_ratio = agg[category]["comp"] / agg[category]["n"]
        baseline = max(hf["trailing_7"], 1e-3)
        feat = dict(
            log_trail=float(np.log1p(hf["trailing_7"])),
            trend_3v7=hf["trailing_3"] / baseline - 1.0,
            momentum_7v14=baseline / max(hf["prior_7"], 1e-6) - 1.0,
            price_ratio=price_ratio,
            comp_ratio=comp_ratio,
            comp_gap=comp_ratio - price_ratio,
            price_mom=price_ratio / max(hf["price_prior"], 1e-6) - 1.0,
            comp_mom=comp_ratio / max(hf["comp_prior"], 1e-6) - 1.0,
            fest_shift=_fest_frac(today, 1, TARGET_DAYS) - _fest_frac(today, -LAG_DAYS + 1, LAG_DAYS),
        )
        row = {**{f: 0.0 for f in bundle["features"]}, **feat}
        dummy = f"cat_{category}"
        if dummy in row:
            row[dummy] = 1.0
        scoring = pd.DataFrame([row])
        scoring["trailing_7"] = baseline
        forward = float(_predict(bundle, scoring)[0])
        model_change = forward / baseline - 1.0
        velocity = float(live.get(category, 0.0))
        signal = (1 - LIVE_WEIGHT) * model_change + LIVE_WEIGHT * velocity
        mult = float(np.clip(1 + TILT_GAIN * signal, 1 - MAX_TILT, 1 + MAX_TILT))
        rows.append(dict(
            category=category,
            model_change_pct=round(model_change * 100, 2),
            history_momentum_pct=round((baseline / max(hf["prior_7"], 1e-6) - 1) * 100, 2),
            live_velocity_pct=round(velocity * 100, 2),
            momentum_pct=round(signal * 100, 2),
            forward_units=round(forward, 1),
            baseline_units=round(baseline, 1),
            multiplier=round(mult, 4),
            direction="up" if mult > 1.0005 else "down" if mult < 0.9995 else "flat",
            sku_count=int(agg[category]["n"]),
            skus_up=int(agg[category]["n"]) if mult > 1.0005 else 0,
            skus_down=int(agg[category]["n"]) if mult < 0.9995 else 0,
        ))

    by_category = {r["category"]: r["multiplier"] for r in rows}

    sku_rows = []
    for sku, st in state.items():
        if sku not in c.index:
            continue
        category = c.loc[sku, "category"]
        r = next((x for x in rows if x["category"] == category), None)
        if not r:
            continue
        sku_rows.append(dict(
            sku=sku, name=c.loc[sku, "name"], category=category,
            current_price=round(float(st["current_price"]), 2),
            comp_price=round(float(st["comp_price"]), 2),
            model_change_pct=r["model_change_pct"],
            live_velocity_pct=r["live_velocity_pct"],
            demand_change_pct=r["momentum_pct"],
            multiplier=r["multiplier"],
            direction=r["direction"],
        ))
    sku_rows.sort(key=lambda r: (-abs(r["demand_change_pct"]), r["category"], r["name"]))

    up = sum(1 for r in sku_rows if r["direction"] == "up")
    down = sum(1 for r in sku_rows if r["direction"] == "down")
    adaptation = dict(
        updated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        rescore_seconds=RESCORE_SECONDS,
        refit_seconds=REFIT_SECONDS,
        live_weight=LIVE_WEIGHT,
        max_tilt_pct=round(MAX_TILT * 100, 1),
        skus_up=up, skus_down=down, skus_flat=len(sku_rows) - up - down,
        avg_multiplier=round(float(np.mean([r["multiplier"] for r in rows])) if rows else 1.0, 4),
        max_abs_tilt_pct=round(max((abs(r["multiplier"] - 1) * 100 for r in rows), default=0.0), 2),
        model_confidence=round(100 * float(np.clip(
            0.5 * float(bundle.get("directional_accuracy") or 0.5) +
            0.5 * max(float(bundle.get("r2") or 0.0), 0.0), 0.0, 1.0)), 1),
    )
    return dict(rows=rows, by_category=by_category,
                by_sku={r["sku"]: r["multiplier"] for r in sku_rows},
                sku_rows=sku_rows, adaptation=adaptation,
                trend_window_days=TARGET_DAYS, baseline_window_days=LAG_DAYS)
