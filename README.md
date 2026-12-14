# GovSim AI — Multi-Country Policy & 2027 Fiscal Budget Microsimulation Platform

**Author:** Samuel Martin  
**Public GitHub Repository:** [https://github.com/samuelm436/budgetsim](https://github.com/samuelm436/budgetsim)

GovSim AI is a polyglot, microservices-based macroeconomic microsimulation platform that translates free-form natural-language policy proposals and multi-page legislative reform documents into auditable, double-entry-consistent budget simulations across **Germany (2027 Draft)** and **Spain (2027 Estimated Consolidated State & Social Security Budget)**.

---

## Repository Structure

```text
budgetsim/
├── presentation/
│   └── GovSim_AI_Final_Presentation.pdf   # Final 5-slide architecture & demo presentation
├── src/                                   # Full reproducible application source code
│   ├── fiscal_ai_engine/                  # Microservice 1: Python 3.12 + FastAPI + NumPy + AI SDKs
│   ├── gateway_service/                   # Microservice 2: Node.js 22 + TypeScript + Fastify + SQLite + SPA
│   ├── keycloak/                          # Keycloak 26 OIDC/OAuth2 realm configuration & setup helper
│   ├── docker/                            # All-in-one container entrypoint & supervisord config
│   ├── data/                              # Persistent SQLite volume mount (.gitkeep tracked; DB untracked)
│   ├── scripts/                           # Admin role utility script
│   ├── .env.example                       # Environment variable template
│   ├── Dockerfile.all-in-one              # Unified container bundling FastAPI + Fastify + Keycloak + SQLite
│   ├── docker-compose.yml                 # Default All-in-One standard deployment (+ optional `--profile split`)
│   └── README.md                          # Source-level setup & API verification guide
├── .env.example                           # Root environment template
├── .gitignore                             # Excludes node_modules, dist, .venv, __pycache__, *.sqlite3, .env, *.zip
└── README.md                              # Project documentation & installation guide
```

---

## Architecture & Microservices

```mermaid
flowchart LR
    SPA["Browser SPA (Port 3000)<br/>HTML5 / Vanilla JS / CSS3<br/>• DE / ES Flag Switcher<br/>• Stacked Bars & Before/After Table<br/>• Policy Chat & PDF Package Upload"]
    GW["API Gateway (:3000)<br/>Node.js + TypeScript + Fastify<br/>• Scenario & Country Orchestration<br/>• JWT / OIDC Auth & Tier Quotas"]
    DB[("SQLite 3<br/>users, saved_scenarios,<br/>daily_usage, app_settings")]
    KC["Keycloak 26 IAM (:8080)<br/>OIDC / OAuth2 / RBAC"]
    FA["Fiscal AI Engine (:8000)<br/>Python + FastAPI + Pydantic v2<br/>• LLM Policy Deconstructor<br/>• Zero-Base Macro Auditor<br/>• NumPy 10-Decile Core"]
    LLM["External LLMs & Search<br/>OpenAI (gpt-6-luna, gpt-6.2-sol)<br/>Google GenAI (gemini-4-hydrogen, gemini-4-neon)"]

    SPA <-->|"REST JSON + JWT"| GW
    GW <--> DB
    GW -.->|"OIDC / Token Exchange"| KC
    GW <-->|"Internal REST (/api/v1/*)"| FA
    FA <-->|"Structured Outputs + Grounding"| LLM
```

### Supported 2027 National Baselines
- **Germany (`DE`)**: Official 2027 Federal Budget Draft — **€555.4B** core expenditures, **€436.7B** non-credit revenues, **€118.7B** net borrowing, 68.8M adults.
- **Spain (`ES`)**: Estimated 2027 Consolidated State & Social Security Budget (*PGE 2027 Est.*, aligned with AIReF / *Ministerio de Hacienda*) — **€496.0B** consolidated expenditures, **€451.5B** revenues & social contributions, **€44.5B** deficit (~2.57% GDP), 40.8M adults.

---

## Prerequisites & Required Software

- **Local Manual / Unified Run**:
  - **Python** `3.11+` (tested on `3.12` / `3.13`) with `pip`
  - **Node.js** `20+` (tested on `22 LTS`) with `npm`
  - *(Optional for local Keycloak)* **Java JDK 21+** and `node src/keycloak/setup-keycloak.js`
- **Containerized Run**:
  - **Docker** & **Docker Compose** v2+
- **API Credentials**:
  - `OPENAI_API_KEY` (for `gpt-6-luna` and `gpt-6.2-sol`) and/or `GEMINI_API_KEY` (for `gemini-4-hydrogen` and `gemini-4-neon`).

---

## Required Environment Variables

Create a `.env` file in `src/` (or the repository root) from `.env.example`:

```env
# AI Providers (provide at least one; both supported dynamically)
OPENAI_API_KEY=your_openai_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
ACTIVE_MODEL=gpt-6-luna
GEMINI_MODEL=gemini-4-hydrogen

# Gateway & Microservice Routing
PORT=3000
FISCAL_ENGINE_URL=http://127.0.0.1:8000
UPSTREAM_TIMEOUT_MS=120000
DB_PATH=./data/govsim.sqlite3
JWT_SECRET=govsim-ai-secret-key-2027-change-in-production
INTERNAL_API_KEY=govsim-internal-service-key-2027
LOG_LEVEL=INFO

# Optional Keycloak OIDC Federation
KEYCLOAK_URL=http://localhost:8080
KEYCLOAK_REALM=govsim
KEYCLOAK_CLIENT_ID=govsim-web
KEYCLOAK_ADMIN=admin
KEYCLOAK_ADMIN_PASSWORD=admin
```

---

## Installation & Starting Services

### Standard Method: All-in-One Docker Container (Recommended)

The standard installation runs the complete stack (**Python FastAPI Engine + Node.js Fastify Gateway + Keycloak 26 IAM + persistent SQLite volume**) inside a single container:

```bash
cd src
docker compose up --build
```

- **Web Client & API Gateway**: **[http://localhost:3000](http://localhost:3000)**
- **Python FastAPI OpenAPI / Swagger Docs**: **[http://localhost:8000/docs](http://localhost:8000/docs)**
- **Keycloak IAM Admin Console**: **[http://localhost:8080](http://localhost:8080)** (`admin` / `admin`)
- **Persistent Data**: Stored on the host inside `src/data/` (`govsim.sqlite3` and Keycloak H2).

*(Optional split multi-container mode for service-by-service development: `docker compose --profile split up --build`.)*

---

### Option A: Local Two-Terminal Setup (Without Docker)

1. **Install Python Dependencies & Start Backend Engine (`fiscal_ai_engine` on Port 8000)**
   ```bash
   cd src
   python -m venv .venv
   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   # macOS/Linux:        source .venv/bin/activate
   pip install -r fiscal_ai_engine/requirements.txt

   python -m uvicorn fiscal_ai_engine.main:app --host 127.0.0.1 --port 8000 --reload
   ```
   OpenAPI / Swagger documentation is served automatically at **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)**.

2. **Install Node.js Dependencies & Start API Gateway + Web UI (`gateway_service` on Port 3000)**
   In a second terminal:
   ```bash
   cd src/gateway_service
   npm install
   npm run build
   npm start
   ```
   *(Or use `npm run dev` during active development.)*

3. **Access the Web Client**
   Open **[http://localhost:3000](http://localhost:3000)** in your browser. Use the **DE / ES flag switcher** in the executive toolbar to toggle live between the Germany 2027 Draft and Spain 2027 Estimated Budget.

---

## Authentication & Protected APIs

GovSim AI enforces defense-in-depth authentication across both microservices:

- **Signed Bearer JWT + Bcrypt Passwords**: Local accounts (`/api/auth/register`, `/api/auth/login`) hash credentials with `bcryptjs` and issue 7-day signed HS256 JWTs (`JWT_SECRET`).
- **Keycloak 26 OIDC Federation**: External Bearer tokens are verified live against Keycloak's OIDC `userinfo` endpoint (`/api/auth/keycloak/login` & `/callback`).
- **Role-Based & Tier-Based Access Control (RBAC)**:
  - **Public / Guest**: `/health`, `/api/diagram/*`, `/api/scenarios/run` (standard model `gpt-6-luna`, `low` reasoning only).
  - **Protected User APIs (`requireAuthHook` → `401 Unauthorized` without valid JWT)**: `/api/scenarios/saves/*`, `/api/scenarios`, `/api/packages/assess`, `/api/packages/apply-corrections`, `/api/packages/export`, `/api/packages/import`, and `/api/chat/upload-package` (`403` unless `expert`/`admin`).
  - **Protected Admin APIs (`requireAdminHook` → `401` / `403 Forbidden`)**: `/api/admin/model`, `/api/auth/tier`, `/api/auth/social`.
  - **Protected Internal Microservice API (`X-Internal-API-Key` → `401 Unauthorized`)**: Direct compute endpoints on `fiscal_ai_engine` (`POST /api/v1/simulate`, `/api/v1/assess-package`, `/api/v1/extract-document`, `/api/v1/model`).

---

## Testing & Verifying the APIs

Once both services are running, verify health, protected endpoints, baselines, country switching, and simulations:

```bash
# 1. Gateway & Upstream Health Check
curl http://localhost:3000/health

# 2. Verify Protected API Rejects Unauthenticated Access (Returns 401 Unauthorized)
curl -i http://localhost:3000/api/scenarios/saves

# 3. Register User & Capture Bearer JWT
curl -X POST http://localhost:3000/api/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email":"analyst@example.com","password":"password123","name":"Fiscal Analyst"}'

# 4. Call Protected Endpoint With Valid JWT (Returns 200 OK)
curl http://localhost:3000/api/scenarios/saves \
  -H "Authorization: Bearer <YOUR_JWT_TOKEN>"

# 5. Fetch Germany 2027 & Spain 2027 Baselines from Python Engine
curl "http://127.0.0.1:8000/api/v1/baseline?country_code=DE"
curl "http://127.0.0.1:8000/api/v1/baseline?country_code=ES"

# 6. Switch Active Country Baseline to Spain (ES) via Gateway & Run Simulation
curl -X POST http://localhost:3000/api/diagram/country \
  -H "Content-Type: application/json" \
  -d '{"country_code":"ES"}'

curl -X POST http://localhost:3000/api/scenarios/run \
  -H "Content-Type: application/json" \
  -d '{"raw_prompt":"Increase defense spending by 5B EUR and cut IRPF by 3B EUR","country_code":"ES"}'

# 7. Verify Python Internal Endpoint Rejects Missing API Key (Returns 401 when INTERNAL_API_KEY is set)
curl -i -X POST http://127.0.0.1:8000/api/v1/model \
  -H "Content-Type: application/json" \
  -d '{"model_name":"gpt-6-luna"}'
```

---

## Cloud Deployment Strategy

The repository is container-native via `src/Dockerfile.all-in-one` and split `Dockerfile`s (`src/fiscal_ai_engine/Dockerfile`, `src/gateway_service/Dockerfile`). It can be deployed directly to **Google Cloud Run**, **AWS ECS / App Runner**, or **Azure Container Apps** by:
1. Providing `OPENAI_API_KEY`, `GEMINI_API_KEY`, and a strong `JWT_SECRET` as managed cloud secrets.
2. Mounting persistent block/file storage on `/app/data` (or migrating SQLite to Cloud SQL / PostgreSQL in multi-replica deployments).
3. Exposing port `3000` behind a TLS load balancer (HTTPS), with `FISCAL_ENGINE_URL` routed internally over private VPC networking in the split microservice topology.
