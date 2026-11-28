# PricePulse

**Adaptive dynamic pricing and revenue optimisation engine.**

PricePulse recommends, explains, and applies retail prices in real time. It combines an XGBoost demand model, customer-segment pricing, competitor intelligence, inventory and flash-sale rules, guardrails, an approval workflow, and an interactive React dashboard — with an optional Streamlit console and cloud/streaming deployment paths.

> All data in this repository is **synthetic**. PricePulse is a portfolio/demo project, not a production pricing system.

---

## Demo

▶️ **Watch the 66-second narrated walkthrough** (1080p, with voice-over) — click the preview below:

[![PricePulse dashboard preview — click to play the narrated demo](docs/assets/dashboard-overview.png)](docs/assets/pricepulse-demo.mp4)

Direct link: [`docs/assets/pricepulse-demo.mp4`](docs/assets/pricepulse-demo.mp4)

### Screenshots

| Pricing overview | Products |
|:---:|:---:|
| [![Pricing overview](docs/assets/dashboard-overview.png)](docs/assets/dashboard-overview.png) | [![Products](docs/assets/products.png)](docs/assets/products.png) |
| **Pricing overview** — daily revenue, profit uplift, alerts and back-test | **Products** — recommended prices, stock cover and change deltas |

| Product detail | Live market |
|:---:|:---:|
| [![Product detail](docs/assets/product-detail.png)](docs/assets/product-detail.png) | [![Live market](docs/assets/live-market.png)](docs/assets/live-market.png) |
| **Product detail** — how a price is built, step by step | **Live market** — flash-sale windows and market-intelligence tilts |

| Governance | Demand model |
|:---:|:---:|
| [![Governance](docs/assets/governance.png)](docs/assets/governance.png) | [![Demand model](docs/assets/demand-model.png)](docs/assets/demand-model.png) |
| **Governance** — approvals, per-SKU rules, privacy boundary | **Demand model** — RF vs XGBoost benchmark and elasticity |

> Screenshots and the demo video show the React dashboard on `:8000`, captured from the running app with the built-in synthetic data.

---

## Highlights

| Area | What is implemented |
|---|---|
| **Demand forecasting** | Random Forest baseline + XGBoost with monotone constraints on own price and competitor price |
| **Optimisation** | Grid search over 48 candidate prices, or non-linear SLSQP on a smooth log-price demand surface verified against the ML model |
| **Reinforcement learning** | PPO (clipped surrogate + GAE), DQN (experience replay + target network) and tabular Q-learning trained in the market simulator |
| **Personalisation** | Standard, Price-Sensitive, Loyal and VIP segment multipliers, computed from k-anonymous aggregates only |
| **Generative AI** | Per-product pricing rationale from a chat model in **SAP Generative AI Hub**, with a deterministic local fallback |
| **Market intelligence** | Supervised ridge model forecasts 7-day-ahead category demand (time-ordered holdout skill vs naïve), re-scored every 10s on live competitor prices and order velocity into a ±5% per-SKU tilt |
| **Real-time stream** | 5-minute sliding windows (1-minute slide) with flash-sale detection and an emergency multiplier up to 1.25× |
| **Governance** | Per-SKU floor/ceiling/max-step rules, approval queue for large automated changes, audited decisions |
| **Privacy** | k-anonymity floor (k = 20 orders), Laplace differential privacy (ε = 1.0), no customer identifiers stored or sent to the LLM |
| **Dashboards** | React 18 + Recharts on `:8000`, and a Streamlit console on `:8501` |
| **Deployment** | Docker, Render/Railway, AWS SAM (Lambda + API Gateway), EC2 script, production compose with Redis + Kafka |
| **Caching / events** | Redis cache with in-memory fallback; Kafka/MSK producer-consumer; Apache Flink CEP job |

---

## Quick start

**Requirements:** Python 3.10+ (Node 20 only for frontend development or rebuilding the UI).

### 1. One command — React dashboard (recommended)

```bash
./run.sh          # Linux / macOS
run.bat           # Windows
```

The script creates `backend/.venv` on first run, installs dependencies, and starts FastAPI.

- Dashboard: <http://localhost:8000>
- API docs: <http://localhost:8000/docs>

The demand model is trained on first start (roughly 15–40 seconds) and cached in `backend/artifacts/demand_model.joblib`; later starts load it immediately.

### 2. Streamlit console

With the backend running:

```bash
streamlit run streamlit_app.py
```

Visit <http://localhost:8501>. On Windows, `run-dashboard.bat` starts both the API and Streamlit and waits for the API to be ready.

### 3. Docker

```bash
docker compose up --build
```

Production-style stack with Redis, Kafka and Zookeeper:

```bash
docker compose -f deploy/aws/docker-compose.prod.yml up --build
```

### 4. Development mode (hot reload)

```bash
# Terminal 1 — API
cd backend
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# Terminal 2 — UI
cd frontend
npm install
npm run dev          # http://localhost:5173, proxies /api to :8000
```

Rebuild the bundle served by FastAPI after UI changes:

```bash
cd frontend && npm run build   # writes to backend/static/
```

### 5. Free cloud hosting

The repository includes `Dockerfile`, `render.yaml`, `railway.json` and `nixpacks.toml`.

- **Render:** New → Web Service → connect the repository → Runtime **Docker** → Deploy.
- **Railway:** New Project → Deploy from repository; the Dockerfile is detected automatically.

AWS options live in [`deploy/aws/`](deploy/aws): a SAM template (Lambda + API Gateway + S3 + CloudWatch alarms), an EC2 setup script, and the production compose file.

---

## How a price is produced

The engine (`backend/app/engine.py`) runs these steps in order:

1. **ML optimum** — XGBoost forecasts units for 48 candidate prices; the best price for the chosen objective (`balanced`, `growth`, `revenue`, `profit`) is selected. With `optimizer=nonlinear`, SLSQP maximises a quadratic-in-log-price demand surface fitted to the model's predictions, then the proposal is checked against the model.
2. **Competitor blend** — 70% model price + 30% competitor price (configurable).
3. **Customer segment** — Standard ×1.00, Price-Sensitive ×0.94, Loyal ×0.97, VIP ×1.06. Suppressed below the k-anonymity floor.
4. **Inventory rule** — under 3 days of cover raises the price up to +8%; over 30 days discounts up to −8%.
5. **Market trend** — supervised 7-day category demand forecast blended with live order velocity, limited to ±5% and applied to every SKU in the category.
6. **Flash-sale multiplier** — up to 1.25× when a 5-minute window has at least 10 orders and is ≥3× the trailing baseline.
7. **Guardrails** — minimum margin, price ceiling vs reference, and maximum change per update. Per-SKU rules override the global defaults.
8. **Governance** — with *Require approval* on, automated changes above the threshold are queued on the Governance page; approving applies the price and records the decision, rejecting leaves it untouched.

### Default settings

| Setting | Default |
|---|---|
| Objective | `balanced` |
| Competitor weight | 30% |
| Minimum margin | 8% |
| Price ceiling | ×1.35 reference |
| Max change per update | ±15% |
| Approval threshold | ±10% |
| Require approval | Off |
| Optimiser | `grid` (set `nonlinear` for SLSQP) |
| Auto-reprice | Off |

---

## API

Interactive schema: **<http://localhost:8000/docs>**. All routes are prefixed with `/api`.

| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | Service, cache, Kafka, market, LLM and privacy status |
| GET / PUT | `/settings` | Read or update pricing settings |
| GET | `/dashboard` | KPI summary, category revenue, back-test result, alerts count |
| GET | `/products` | Catalog with current, competitor and recommended prices |
| GET | `/products/{sku}` | Full product view, recommendation steps and price log |
| GET | `/products/{sku}/demand-curve` | Revenue, profit and units across the price grid |
| GET | `/products/{sku}/insight` | LLM pricing rationale (SAP hub or local fallback) |
| POST | `/products/{sku}/recommend` | Recompute a recommendation with optional overrides |
| POST | `/products/{sku}/apply` | Apply the recommended or a custom price |
| POST | `/products/{sku}/state` | Set competitor price and/or stock |
| GET | `/competitors/{sku}` | Competitor-price feed (mock external API) |
| POST | `/reprice` | Bulk reprice (queues approvals when enabled) |
| POST | `/orders` | Record an order and update stock |
| POST | `/stream/flash` | Simulate a demand spike |
| GET | `/stream/status` | Sliding-window rows and flash-sale state |
| GET | `/stream/{sku}/timeline` | Orders timeline for one product |
| GET | `/alerts` / `/price-changes` | Alert feed / price-change audit trail |
| GET / PUT | `/pricing-rules`, `/pricing-rules/{sku}` | Per-SKU floor, ceiling, max step, note |
| GET | `/approvals` | Pending, decided, or all approvals |
| POST | `/approvals/{id}/approve` / `reject` | Decide a queued change |
| GET | `/market/trends` | Supervised forecast, live velocity, per-category and per-SKU tilts, model diagnostics |
| GET | `/privacy/report` | k-anonymity and differential-privacy report |
| POST / GET | `/simulate/backtest` | Run or fetch a static-vs-dynamic back-test |
| GET | `/model/metrics` | Model benchmark, feature importance, elasticity scatter |
| POST | `/model/retrain` | Retrain RF + XGBoost on the current catalog |
| POST / GET | `/rl/{sku}/train`, `/rl/{sku}` | Train or fetch a PPO / DQN / tabular agent |
| POST | `/reset` | Restore the demo data and default settings |

---

## Configuration

Environment variables (all optional):

| Variable | Default | Effect |
|---|---|---|
| `PRICEPULSE_DB` | `backend/artifacts/pricepulse.db` | SQLite path for state, changes, alerts and approvals |
| `PRICEPULSE_STATIC` | `backend/static` | Directory of the prebuilt React bundle |
| `PRICEPULSE_API` | `http://localhost:8000/api` | API base used by the Streamlit console |
| `REDIS_URL` | — | Enables Redis caching; falls back to in-process memory |
| `KAFKA_BOOTSTRAP_SERVERS` | — | Enables the Kafka order/price producer |
| `KAFKA_TOPIC_ORDERS` | `pricepulse-orders` | Order topic |
| `KAFKA_TOPIC_ALERTS` | `pricepulse-price-updates` | Price-update topic |
| `AICORE_AUTH_URL` | — | SAP AI Core OAuth URL |
| `AICORE_CLIENT_ID` | — | SAP AI Core client id |
| `AICORE_CLIENT_SECRET` | — | SAP AI Core client secret |
| `AICORE_AI_API_URL` | — | SAP AI Core inference API URL |
| `AICORE_DEPLOYMENT_ID` | — | Generative AI Hub deployment id |
| `AICORE_RESOURCE_GROUP` | `default` | AI Core resource group |
| `AICORE_API_VERSION` | `2023-05-15` | Inference API version |
| `AICORE_MODEL` | `SAP Generative AI Hub deployment` | Label shown in the UI |

### Enabling SAP Generative AI Hub

Set the five required `AICORE_*` variables (`AUTH_URL`, `CLIENT_ID`, `CLIENT_SECRET`, `AI_API_URL`, `DEPLOYMENT_ID`) from your service key and deployment. Without them, `/api/products/{sku}/insight` returns a deterministic local rationale and explains why — the dashboard never breaks. Prompts contain SKU-level aggregates only; no customer data is sent.

---

## Privacy model

- Customer identifiers are never stored: `name`, `email`, `phone`, `address`, device id, IP address, individual purchase history and payment details are explicitly excluded.
- Segment multipliers are derived from aggregated order counts with a **k-anonymity floor of 20**; pairs below the floor are suppressed and priced at the standard level.
- Published multipliers receive **Laplace noise** with sensitivity 0.01 and ε = 1.0.
- The Governance page exposes the live policy and the number of suppressed SKU/segment pairs.

The full policy is in `backend/app/privacy.py` and surfaced by `GET /api/privacy/report`.

---

## Project structure

```
.
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI routes, state store, background loops
│   │   ├── model.py           # Random Forest baseline + XGBoost demand model
│   │   ├── engine.py          # Pricing pipeline, settings, per-SKU guardrails
│   │   ├── optimizer.py       # SLSQP non-linear optimisation
│   │   ├── rl.py              # PPO, DQN and tabular Q-learning
│   │   ├── market.py          # Supervised 7-day market forecast + live scoring
│   │   ├── llm.py             # SAP Generative AI Hub client + local fallback
│   │   ├── privacy.py         # k-anonymity + Laplace differential privacy
│   │   ├── data.py            # Synthetic catalog, history and segments
│   │   ├── stream.py          # Sliding-window aggregator and flash detector
│   │   ├── db.py              # SQLite state, alerts, changes, approvals, rules
│   │   ├── cache.py           # Redis cache with in-memory fallback
│   │   ├── kafka_stream.py    # Kafka / MSK producer-consumer
│   │   ├── lambda_handler.py  # AWS Lambda entry point (Mangum)
│   │   └── sim.py             # Static-vs-dynamic back-test
│   ├── static/                # Prebuilt React bundle served by FastAPI
│   ├── tests/test_api.py      # End-to-end API test suite
│   ├── artifacts/             # Runtime model + SQLite DB (git-ignored)
│   └── requirements.txt
├── frontend/
│   └── src/
│       ├── App.jsx            # Navigation and auto-reprice switch
│       ├── api.js             # Fetch helpers and polling hook
│       ├── ui.jsx             # KPI, delta, toast, switch, feed primitives
│       ├── styles.css         # Responsive dashboard theme
│       └── pages/             # Overview, Products, Live, Simulation,
│                              # Demand model, Governance, Pricing rules
├── deploy/aws/
│   ├── template.yaml          # SAM: Lambda + API Gateway + S3 + alarms
│   ├── ec2-setup.sh           # EC2 Docker setup
│   └── docker-compose.prod.yml# PricePulse + Redis + Kafka + Zookeeper
├── streaming/flink_pricing_job.py  # Flink CEP flash-sale job
├── streamlit_app.py           # Streamlit console
├── docs/assets/               # README screenshots and narrated demo video
├── Dockerfile
├── docker-compose.yml
├── render.yaml / railway.json / nixpacks.toml
├── .github/workflows/ci.yml   # Frontend build + pytest + Docker build
└── run.sh / run.bat           # One-command start
```

---

## Testing and CI

```bash
cd backend
pytest -q
```

The end-to-end suite (using a temporary SQLite database) exercises health, dashboard, product recommendations, price application, demand curves, segmentation, the approval workflow, pricing rules, market intelligence, privacy reporting, back-testing, model metrics, PPO/DQN training, non-linear optimisation, the LLM fallback and demo reset.

GitHub Actions (`.github/workflows/ci.yml`) installs Python 3.11 + Node 20, builds the React bundle, runs pytest, and builds the Docker image.

---

## Notes and limitations

- **Synthetic data:** demand, competitor prices, orders and market momentum are simulated. Uplift figures validate the pipeline, not real-world gains.
- **SQLite + in-process state:** designed for a single instance. Redis and Kafka are optional integrations; without them the app uses in-memory caching and local order counting.
- **SAP Generative AI Hub is optional.** The local rationale is deterministic and contains no customer data.
- **No customer records exist** in the demo; privacy features operate on aggregated order counts.
- **Competitor prices drift** every few seconds while the server is running — this is the mock competitor feed, not a bug. Use *Reset demo data* on the Pricing rules page to restore the starting state.
#   P r i c e P u l s e - A I  
 