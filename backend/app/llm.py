"""Personalised pricing rationale via SAP Generative AI Hub.

Calls a chat model deployed in SAP AI Core using the Generative AI Hub service key
(OAuth 2.0 client credentials, then the deployment's chat-completions endpoint).
When the environment is not configured, or the call fails, a deterministic local
rationale is returned so the dashboard always has an explanation.

Privacy: the prompt contains SKU-level aggregates only - price, cost, stock cover,
elasticity and the engine's steps. No customer identifiers are sent, matching
``app.privacy``.
"""
from __future__ import annotations

import os
import time

import httpx

AUTH_URL = os.environ.get("AICORE_AUTH_URL", "")
CLIENT_ID = os.environ.get("AICORE_CLIENT_ID", "")
CLIENT_SECRET = os.environ.get("AICORE_CLIENT_SECRET", "")
AI_API_URL = os.environ.get("AICORE_AI_API_URL", "")
DEPLOYMENT_ID = os.environ.get("AICORE_DEPLOYMENT_ID", "")
RESOURCE_GROUP = os.environ.get("AICORE_RESOURCE_GROUP", "default")
API_VERSION = os.environ.get("AICORE_API_VERSION", "2023-05-15")
MODEL = os.environ.get("AICORE_MODEL", "SAP Generative AI Hub deployment")

_token: dict = {"value": None, "exp": 0.0}


def configured() -> bool:
    return all([AUTH_URL, CLIENT_ID, CLIENT_SECRET, AI_API_URL, DEPLOYMENT_ID])


def status() -> dict:
    """Safe to expose: never includes the client secret."""
    return dict(configured=configured(), model=MODEL, deployment=DEPLOYMENT_ID or None,
                resource_group=RESOURCE_GROUP, auth_url=AUTH_URL or None,
                api_version=API_VERSION)


def _access_token() -> str:
    if _token["value"] and time.time() < _token["exp"] - 60:
        return _token["value"]
    r = httpx.post(
        f"{AUTH_URL.rstrip('/')}/oauth/token",
        data=dict(grant_type="client_credentials", client_id=CLIENT_ID, client_secret=CLIENT_SECRET),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=8.0,
    )
    r.raise_for_status()
    body = r.json()
    _token["value"] = body["access_token"]
    _token["exp"] = time.time() + float(body.get("expires_in", 3600))
    return _token["value"]


def chat(messages: list[dict], max_tokens: int = 320, temperature: float = 0.2) -> str:
    url = f"{AI_API_URL.rstrip('/')}/v2/inference/deployments/{DEPLOYMENT_ID}/chat/completions"
    r = httpx.post(
        url,
        params={"api-version": API_VERSION},
        headers={"Authorization": f"Bearer {_access_token()}", "AI-Resource-Group": RESOURCE_GROUP,
                 "Content-Type": "application/json"},
        json=dict(messages=messages, max_tokens=max_tokens, temperature=temperature),
        timeout=15.0,
    )
    r.raise_for_status()
    return str(r.json()["choices"][0]["message"]["content"]).strip()


def _inr(x) -> str:
    return "₹" + f"{float(x):,.0f}"


def local_rationale(product: dict, rec: dict, segment: str) -> str:
    steps = rec.get("steps", [])
    driver = ""
    for st in steps:
        if st["name"].startswith(("Inventory", "Market trend", "Flash")):
            driver = f" The main adjustment is {st['name'].lower()}: {st['note']}."
            break
    seg = next((st for st in steps if st["name"].startswith("Customer segment")), None)
    seg_text = f" For the {segment} segment the price is {seg['note']}." if seg else ""
    return (
        f"{product['name']} is recommended at {_inr(rec['recommended_price'])}, a "
        f"{rec['change_pct']:+.1f}% move from the current {_inr(rec['current_price'])}. "
        f"The model optimum is {_inr(rec['ml_price'])}, blended with the competitor at "
        f"{_inr(rec['comp_price'])}.{driver}{seg_text} "
        f"Expected daily profit moves from {_inr(rec['exp_profit_current'])} to "
        f"{_inr(rec['exp_profit_recommended'])}."
    )


def explain(product: dict, rec: dict, segment: str = "Standard") -> dict:
    base = dict(model=MODEL, configured=configured(), segment=segment, privacy="aggregate SKU data only")
    if not configured():
        return dict(base, source="local-rationale",
                    text=local_rationale(product, rec, segment),
                    note="Set AICORE_* environment variables to generate this with SAP Generative AI Hub.")
    steps = "; ".join(f"{s['name']}: {s['note']}" for s in rec.get("steps", []))
    system = (
        "You are a pricing analyst. Explain a recommended retail price in at most three short sentences. "
        "Use only the numbers provided. Quote prices in Indian rupees with the ₹ symbol. "
        "Never ask for or invent customer data, names or identifiers."
    )
    user = (
        f"Product: {product['name']} ({product['sku']}, {product['category']}). "
        f"Current price {_inr(rec['current_price'])}, recommended {_inr(rec['recommended_price'])} "
        f"({rec['change_pct']:+.1f}%), competitor {_inr(rec['comp_price'])}, unit cost {_inr(product['cost'])}, "
        f"stock cover {rec['days_of_cover']} days, estimated elasticity {rec['est_elasticity']}. "
        f"Customer segment: {segment}. Pricing steps: {steps}. "
        f"Expected daily profit moves from {_inr(rec['exp_profit_current'])} to {_inr(rec['exp_profit_recommended'])}. "
        "Write the explanation for the category manager."
    )
    try:
        text = chat([{"role": "system", "content": system}, {"role": "user", "content": user}])
        return dict(base, source="sap-generative-ai-hub", text=text)
    except Exception as exc:  # network/auth/quota problems must not break the page
        return dict(base, source="local-rationale", text=local_rationale(product, rec, segment),
                    error=f"{type(exc).__name__}: {exc}"[:300])
