"""Privacy-first pricing.

Two rules are enforced before any segment-level price leaves the engine:

1. **k-anonymity** - a segment multiplier is only produced from an aggregate that
   covers at least ``K_MIN`` orders. Below that the segment is suppressed and the
   standard price applies.
2. **Differential privacy** - the published aggregate carries Laplace noise
   calibrated to ``EPSILON`` (sensitivity of the multiplier), so a single order can
   never be reverse-engineered from the published price.

The engine only ever receives counts and prices. Customer identifiers are never
stored, passed to the pricing engine, or included in an LLM prompt.
"""
from __future__ import annotations

import numpy as np

K_MIN = 20                 # minimum orders behind any segment-level price
EPSILON = 1.0              # differential-privacy budget per published aggregate
SENSITIVITY = 0.01         # multiplier sensitivity (segment multipliers live in [0.9, 1.1])

NEVER_USED = ["name", "email", "phone", "address", "device id", "IP address",
              "individual purchase history", "payment details"]


def policy() -> dict:
    return dict(
        k_min=K_MIN,
        epsilon=EPSILON,
        sensitivity=SENSITIVITY,
        mechanism="Laplace",
        segment_pricing="aggregated, k-anonymous order counts only",
        never_used=NEVER_USED,
        llm_prompt="SKU-level aggregates only (price, cost, stock cover, elasticity)",
    )


def laplace_noise(rng, epsilon: float = EPSILON, sensitivity: float = SENSITIVITY) -> float:
    return float(rng.laplace(0.0, sensitivity / max(epsilon, 1e-6)))


def standard_multiplier(n_orders: int = 0):
    """The Standard segment is the baseline: no personalisation and no noise."""
    return 1.0, dict(
        segment="Standard", suppressed=False, n_orders=int(n_orders), k_min=K_MIN,
        multiplier=1.0, noise=0.0, epsilon=EPSILON,
        reason="standard price - no segment personalisation",
    )


def segment_multiplier(segment: str, base_multiplier: float, n_orders: int, *,
                       k_min: int = K_MIN, epsilon: float = EPSILON, seed: int | None = None):
    """Return ``(multiplier, info)`` for a customer segment.

    ``n_orders`` is an aggregate count, never a customer record. Segments below the
    k-anonymity floor get no personalisation at all (multiplier 1.0).
    """
    if n_orders < k_min:
        return 1.0, dict(
            segment=segment, suppressed=True, n_orders=int(n_orders), k_min=k_min,
            multiplier=1.0, noise=0.0, epsilon=epsilon,
            reason=f"only {int(n_orders)} orders (< k={k_min}), personalisation suppressed",
        )
    rng = np.random.default_rng(seed)
    noise = laplace_noise(rng, epsilon)
    mult = float(np.clip(base_multiplier + noise, 0.90, 1.10))
    return mult, dict(
        segment=segment, suppressed=False, n_orders=int(n_orders), k_min=k_min,
        multiplier=round(mult, 4), noise=round(noise, 4), epsilon=epsilon,
        reason=f"{int(n_orders)} orders, Laplace noise {noise:+.3f} at epsilon={epsilon}",
    )


def report(segment_rows: list[dict], epsilon_used: float = EPSILON) -> dict:
    """Summary for the governance dashboard."""
    suppressed = [r for r in segment_rows if r["suppressed"]]
    return dict(
        policy=policy(),
        segments=segment_rows,
        suppressed=len(suppressed),
        published=len(segment_rows) - len(suppressed),
        epsilon_used=round(epsilon_used, 3),
        note="Segments under the k-anonymity floor fall back to the standard price. "
             "No customer-level data enters the engine or the LLM prompt.",
    )
