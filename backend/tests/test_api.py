import os, tempfile
os.environ["PRICEPULSE_DB"] = os.path.join(tempfile.mkdtemp(), "t.db")
from fastapi.testclient import TestClient
from app import llm
from app.main import app


def llm_configured():
    return llm.configured()


def test_end_to_end():
    with TestClient(app) as c:
        assert c.get("/api/health").json()["status"] == "ok"
        prods = c.get("/api/products").json()["products"]
        assert len(prods) >= 50
        sku = prods[0]["sku"]
        d = c.get(f"/api/products/{sku}").json()
        rec = d["recommendation"]
        assert rec["floor"] <= rec["recommended_price"] <= rec["ceiling"] * 1.16
        assert len(rec["steps"]) == 6
        assert any(s["name"] == "Market trend" for s in rec["steps"])
        curve = c.get(f"/api/products/{sku}/demand-curve").json()["curve"]
        assert curve[0]["units"] >= curve[-1]["units"]          # demand falls as price rises (monotone model)
        assert c.post(f"/api/products/{sku}/apply").status_code == 200
        f = c.post("/api/stream/flash", json={"sku": sku, "orders": 60}).json()
        assert f["flash"] and f["multiplier"] > 1
        assert c.get("/api/dashboard").json()["skus"] == len(prods)
        bt = c.post("/api/simulate/backtest", json={"days": 7}).json()
        assert "revenue" in bt["summary"]
        r = c.post(f"/api/rl/{sku}/train?episodes=200").json()
        assert r["eval"]["rl_reward"] > 0
        # Test Customer Segmentation
        d_seg = c.get(f"/api/products/{sku}?segment=Price-Sensitive").json()
        assert len(d_seg["recommendation"]["steps"]) == 7
        assert any("Customer segment" in s["name"] for s in d_seg["recommendation"]["steps"])

        # Test Model Benchmark (Random Forest vs XGBoost)
        model_m = c.get("/api/model/metrics").json()
        assert model_m["metrics"]["mae"] < 8
        assert "models" in model_m["metrics"]
        assert "random_forest" in model_m["metrics"]["models"]
        assert "xgboost" in model_m["metrics"]["models"]

        # Test Deep Q-Network (DQN) RL Agent
        r_dqn = c.post(f"/api/rl/{sku}/train?episodes=200&algo=dqn").json()
        assert r_dqn["algo"] == "dqn"
        assert r_dqn["eval"]["rl_reward"] > 0

        # Per-SKU pricing conditions (floor / ceiling / max step)
        cost, ref = d["product"]["cost"], d["product"]["ref_price"]
        rule = c.put(f"/api/pricing-rules/{sku}",
                     json={"floor": round(cost * 1.2, 2), "ceiling": round(ref * 1.6, 2),
                           "max_step": 0.05, "note": "test rule"}).json()["rule"]
        assert rule["max_step"] == 0.05
        assert any(r["sku"] == sku for r in c.get("/api/pricing-rules").json()["rules"])
        rec2 = c.get(f"/api/products/{sku}").json()["recommendation"]
        assert rec2["floor"] >= cost * 1.2 - 1
        assert rec2["max_step"] == 0.05
        assert c.put(f"/api/pricing-rules/{sku}", json={"floor": 1.0}).status_code == 400  # below cost
        assert c.put("/api/pricing-rules/NOPE-1", json={"floor": 100.0}).status_code == 404
        c.put(f"/api/pricing-rules/{sku}", json={"floor": None, "ceiling": None, "max_step": None, "note": None})
        assert c.get("/api/pricing-rules").json()["rules"] == []

        # Approval workflow for large automated changes
        c.put("/api/settings", json={"require_approval": True, "approval_threshold": 0.02})
        rep = c.post("/api/reprice").json()
        assert "pending_approval" in rep
        pend = c.get("/api/approvals?status=pending").json()
        if pend:
            aid = pend[0]["id"]
            assert c.post(f"/api/approvals/{aid}/approve").json()["status"] == "approved"
            assert c.post(f"/api/approvals/{aid}/reject").status_code == 409
            assert c.get("/api/approvals?status=decided").json()[0]["status"] == "approved"
        assert c.post("/api/approvals/999999/approve").status_code == 404
        c.put("/api/settings", json={"require_approval": False, "approval_threshold": 0.10})

        # PPO agent (clipped surrogate objective + GAE)
        r_ppo = c.post(f"/api/rl/{sku}/train?episodes=200&algo=ppo").json()
        assert r_ppo["algo"] == "ppo"
        assert r_ppo["eval"]["rl_reward"] > 0
        assert "ppo_weights" in r_ppo and len(r_ppo["policy"]) == 12

        # Non-linear optimisation (SLSQP on a smooth ML demand surface)
        c.put("/api/settings", json={"optimizer": "nonlinear"})
        rec_nl = c.get(f"/api/products/{sku}").json()["recommendation"]
        assert any("SLSQP" in s["name"] for s in rec_nl["steps"])
        assert rec_nl["floor"] <= rec_nl["recommended_price"] <= rec_nl["ceiling"] * 1.16
        c.put("/api/settings", json={"optimizer": "grid"})

        # Live market intelligence: supervised 7-day forecast + live adaptation
        mt = c.get("/api/market/trends").json()
        assert len(mt["trends"]) == 6
        assert all(0.95 <= t["multiplier"] <= 1.05 for t in mt["trends"])
        assert mt["model"]["r2"] is not None and mt["model"]["rows"] > 0
        assert mt["model"]["skill"] is not None and mt["model"]["directional_accuracy"] is not None
        assert len(mt["skus"]) == len(prods)
        assert all(0.95 <= s["multiplier"] <= 1.05 for s in mt["skus"])
        assert mt["adaptation"]["rescore_seconds"] == 10
        assert mt["model"]["drivers"] and mt["model"]["drivers"][0]["feature"]

        # Privacy-first segment pricing
        pr = c.get("/api/privacy/report").json()
        assert pr["policy"]["k_min"] == 20
        assert len(pr["segments"]) == 4
        assert pr["sku_segment_pairs"]["total"] == len(prods) * 4
        from app import privacy
        _, small = privacy.segment_multiplier("VIP", 1.06, 5)
        assert small["suppressed"] and small["multiplier"] == 1.0
        _, big = privacy.segment_multiplier("VIP", 1.06, 500)
        assert not big["suppressed"] and 0.9 <= big["multiplier"] <= 1.1

        # LLM rationale endpoint (local fallback without SAP credentials)
        ins = c.get(f"/api/products/{sku}/insight?segment=Price-Sensitive").json()
        assert ins["text"] and ins["source"] in ("sap-generative-ai-hub", "local-rationale")
        assert ins["llm"]["configured"] == llm_configured()

        c.post("/api/reset")
