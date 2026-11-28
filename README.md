# PricePulse

**Adaptive dynamic pricing and revenue optimisation engine.**

PricePulse is an adaptive retail pricing engine that recommends, explains, and applies prices in real time. It combines an XGBoost demand model, customer-segment pricing, competitor intelligence, inventory-aware pricing, flash-sale detection, governance guardrails, and an approval workflow — backed by an interactive React dashboard.

It also includes an optional Streamlit console, reinforcement-learning agents, streaming integrations, and cloud deployment options.

> **Disclaimer:** All data in this repository is synthetic. PricePulse is a portfolio/demo project, not a production pricing system.

---

## Demo

▶️ **Watch the 66-second narrated walkthrough** (1080p, with voice-over).

[![PricePulse dashboard preview — click to play the narrated demo](docs/assets/dashboard-overview.png)](docs/assets/pricepulse-demo.mp4)

[Watch the PricePulse Demo](docs/assets/pricepulse-demo.mp4)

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
| **Governance** — approvals, per-SKU rules and privacy boundaries | **Demand model** — Random Forest vs XGBoost benchmark and elasticity |

> Screenshots and the demo video show the React dashboard running on port `8000`, captured from the application using its built-in synthetic data.

---

## Highlights

| Area | Implementation |
|---|---|
| **Demand forecasting** | Random Forest baseline and XGBoost with monotone constraints on own price and competitor price |
| **Optimisation** | Grid search over 48 candidate prices, or nonlinear SLSQP optimisation on a smooth log-price demand surface verified against the ML model |
| **Reinforcement learning** | PPO (clipped surrogate + GAE), DQN (experience replay + target network) and tabular Q-learning trained in the market simulator |
| **Personalisation** | Standard, Price-Sensitive, Loyal and VIP segment multipliers computed from k-anonymous aggregates |
| **Generative AI** | Per-product pricing rationale using a chat model through SAP Generative AI Hub, with deterministic local fallback |
| **Market intelligence** | Supervised ridge model forecasts 7-day category demand, re-scored every 10 seconds using live competitor prices and order velocity to generate a ±5% per-SKU tilt |
| **Real-time stream** | 5-minute sliding windows with a 1-minute slide, flash-sale detection and emergency multipliers up to 1.25× |
| **Governance** | Per-SKU floor, ceiling and maximum-step rules; approval queue for large automated changes; audited decisions |
| **Privacy** | k-anonymity floor (k = 20 orders), Laplace differential privacy (ε = 1.0), no customer identifiers stored or sent to the LLM |
| **Dashboards** | React 18 + Recharts on port `8000`, with an optional Streamlit console on port `8501` |
| **Deployment** | Docker, Render, Railway, AWS SAM (Lambda + API Gateway), EC2 setup script and production Compose |
| **Caching & events** | Redis cache with in-memory fallback, Kafka/MSK producer-consumer and Apache Flink CEP job |

---

## Quick Start

**Requirements:** Python 3.10+ (Node.js 20 only for frontend development or rebuilding the UI).

### 1. Run the React dashboard (recommended)

**Linux / macOS**

```bash
./run.sh
```

**Windows**

```bat
run.bat
```

The startup script creates `backend/.venv` on first run, installs dependencies and starts FastAPI.

- **Dashboard:** http://localhost:8000
- **API documentation:** http://localhost:8000/docs

The demand model is trained on first startup (approximately 15–40 seconds) and cached in `backend/artifacts/demand_model.joblib`. Subsequent startups load the cached model.

### 2. Streamlit console

With the backend running:

```bash
streamlit run streamlit_app.py
```

Visit http://localhost:8501.

On Windows, `run-dashboard.bat` starts both the API and Streamlit and waits for the API to become ready.

### 3. Docker

```bash
docker compose up --build
```

Production-style stack with Redis, Kafka and Zookeeper:

```bash
docker compose -f deploy/aws/docker-compose.prod.yml up --build
```

### 4. Development mode (hot reload)

**Terminal 1 — Backend**

```bash
cd backend

python -m venv .venv
```

Activate the environment:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

Install dependencies and start the API:

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

**Terminal 2 — Frontend**

```bash
cd frontend
npm install
npm run dev
```

Frontend development server: http://localhost:5173 (proxies `/api` to port `8000`).

Rebuild the bundle served by FastAPI after frontend changes:

```bash
cd frontend
npm run build
```

The build writes the bundle to `backend/static/`.

### 5. Free cloud hosting

The repository includes `Dockerfile`, `render.yaml`, `railway.json` and `nixpacks.toml`.

- **Render:** New → Web Service → Connect repository → Runtime: Docker → Deploy.
- **Railway:** New Project → Deploy from repository. The Dockerfile is detected automatically.

AWS deployment options are available in [`deploy/aws/`](deploy/aws), including:

- SAM template (Lambda + API Gateway + S3 + CloudWatch alarms)
- EC2 setup script
- Production Docker Compose configuration

---

## How Pricing Works

The pricing engine (`backend/app/engine.py`) executes the following pipeline:

1. **ML optimisation** — XGBoost forecasts units for 48 candidate prices. The engine selects the best price for the configured objective: `balanced`, `growth`, `revenue` or `profit`. With `optimizer=nonlinear`, SLSQP maximises a quadratic-in-log-price demand surface fitted to model predictions, then verifies the proposal against the ML model.

2. **Competitor blend** — Combines 70% model price and 30% competitor price. The weighting is configurable.

3. **Customer segment** — Applies segment multipliers:
   - Standard: ×1.00
   - Price-Sensitive: ×0.94
   - Loyal: ×0.97
   - VIP: ×1.06

   Segment-based pricing is suppressed when aggregate data falls below the k-anonymity threshold.

4. **Inventory rule** — Less than 3 days of inventory cover can raise prices by up to 8%. More than 30 days of cover can trigger discounts up to 8%.

5. **Market trend** — Blends a supervised 7-day category demand forecast with live order velocity, applying a category-level tilt limited to ±5%.

6. **Flash-sale multiplier** — Applies up to 1.25× when a 5-minute window records at least 10 orders and order velocity is at least 3× the trailing baseline.

7. **Guardrails** — Enforces minimum margin, price ceiling relative to reference price and maximum price-change limits. Per-SKU rules override global defaults.

8. **Governance** — When approval is enabled, automated changes exceeding the configured threshold are queued on the Governance page. Approved changes are applied and audited; rejected changes remain unapplied.

### Default Settings

| Setting | Default |
|---|---|
| Objective | `balanced` |
| Competitor weight | 30% |
| Minimum margin | 8% |
| Price ceiling | ×1.35 reference price |
| Maximum change per update | ±15% |
| Approval threshold | ±10% |
| Require approval | Off |
| Optimiser |
