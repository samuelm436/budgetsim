# GovSim AI — Source Code & Reproduction Guide (`src/`)

This folder contains the complete source code for **GovSim AI**, a two-microservice fiscal microsimulation platform built with **Python (FastAPI + NumPy)** and **Node.js / TypeScript (Fastify + SQLite)** plus optional **Keycloak 26 IAM**.

---

## Services & Ports

| Service | Tech Stack | Default Port | Responsibility |
| :--- | :--- | :--- | :--- |
| `fiscal_ai_engine/` | Python 3.12, FastAPI, Pydantic v2, NumPy, OpenAI & Google GenAI SDKs, `pypdf`, `python-docx` | `8000` | Natural-language & PDF policy decomposition, DE/ES 2027 baseline microsimulation, Zero-Base Macroeconomic Audit (`http://127.0.0.1:8000/docs`) |
| `gateway_service/` | Node.js 22 LTS, TypeScript, Fastify 5, `better-sqlite3`, `jsonwebtoken`, `bcryptjs` | `3000` | Serves SPA (`public/index.html`), manages country state & multi-scenario saves in SQLite, enforces tier quotas, verifies JWT / OIDC tokens |
| `keycloak/` | Keycloak 26.0.0 (Quarkus) | `8080` | Optional OAuth2 / OpenID Connect federation (`govsim-realm.json`) |

---

## Required Software

- **Node.js** `>= 20.0.0` (includes `npm`)
- **Python** `>= 3.11` (includes `pip` & `venv`)
- **OR** Docker Engine & Docker Compose v2+

---

## Environment Variables

Copy `.env.example` to `.env` inside `src/` (or repository root):

```bash
cp .env.example .env
```

Required / supported variables:
- `OPENAI_API_KEY` — OpenAI API key for `gpt-6-luna` and `gpt-6.2-sol`
- `GEMINI_API_KEY` — Google Gemini API key for `gemini-4-hydrogen` and `gemini-4-neon`
- `ACTIVE_MODEL` — Default model (`gpt-6-luna`, `gpt-6.2-sol`, `gemini-4-hydrogen`, or `gemini-4-neon`)
- `PORT` — Gateway HTTP port (default `3000`)
- `FISCAL_ENGINE_URL` — Internal FastAPI URL (default `http://127.0.0.1:8000`)
- `DB_PATH` — SQLite file path (default `./data/govsim.sqlite3`)
- `JWT_SECRET` — Secret used to sign session JWTs
- `INTERNAL_API_KEY` — Shared secret protecting internal FastAPI endpoints (`X-Internal-API-Key`)

---

## Standard Installation: All-in-One Docker Container (Recommended)

From inside `src/`:

```bash
docker compose up --build
```

This starts the **Python FastAPI Engine (`:8000/docs`)**, **Node.js Fastify Gateway & Web UI (`:3000`)**, **Keycloak 26 IAM (`:8080`, `admin`/`admin`)**, and persistent SQLite/Keycloak storage (`govsim_data` Docker volume at `/app/data`) inside one container.

*(Optional split multi-container topology: `docker compose --profile split up --build`.)*

---

## Option A: Local Two-Terminal Setup (Without Docker)

### 1. Start Python Backend (`fiscal_ai_engine`)
```bash
# Run from inside src/
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r fiscal_ai_engine/requirements.txt
python -m uvicorn fiscal_ai_engine.main:app --host 127.0.0.1 --port 8000 --reload
```
Verify FastAPI OpenAPI docs at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### 2. Start Node.js Gateway & Web Client (`gateway_service`)
Open a second terminal inside `src/gateway_service`:
```bash
cd gateway_service
npm install
npm run build
npm start
```
*(Or run `npm run dev` for hot reload via `tsx watch`.)*

### 3. Access the Web Application
Open **[http://localhost:3000](http://localhost:3000)** in any modern browser.
- Switch countries seamlessly using the **DE / ES** flag toggle in the toolbar.
- Enter policy proposals in the left console or sign up to unlock Gemini 4 Hydrogen, Medium reasoning, saved drafts, and protected package endpoints.

---

## API & Auth Quick Verification Commands

```bash
# Health check (verifies Gateway + Python Engine + DE & ES support)
curl http://localhost:3000/health

# Verify protected endpoint rejects unauthenticated calls (401 Unauthorized)
curl -i http://localhost:3000/api/scenarios/saves

# Register a user to obtain a signed Bearer JWT
curl -X POST http://localhost:3000/api/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email":"analyst@example.com","password":"password123","name":"Fiscal Analyst"}'

# Germany 2027 Draft & Spain 2027 Estimated Baselines
curl "http://127.0.0.1:8000/api/v1/baseline?country_code=DE"
curl "http://127.0.0.1:8000/api/v1/baseline?country_code=ES"

# Switch Active Country via Gateway
curl -X POST http://localhost:3000/api/diagram/country \
  -H "Content-Type: application/json" \
  -d '{"country_code":"ES"}'

# Run Policy Simulation
curl -X POST http://localhost:3000/api/scenarios/run \
  -H "Content-Type: application/json" \
  -d '{"raw_prompt":"Increase defense spending by 5B EUR and cut IRPF by 3B EUR","country_code":"ES"}'
```

---

## Cloud Deployment Strategy

The repository is container-native via `Dockerfile.all-in-one` and split `Dockerfile`s (`fiscal_ai_engine/Dockerfile`, `gateway_service/Dockerfile`). It can be deployed directly to **Google Cloud Run**, **AWS ECS / App Runner**, or **Azure Container Apps** by:
1. Supplying `OPENAI_API_KEY`, `GEMINI_API_KEY`, `JWT_SECRET`, and `INTERNAL_API_KEY` as managed cloud secrets.
2. Mounting persistent storage on `/app/data` (or migrating SQLite to Cloud SQL / PostgreSQL for multi-replica scaling).
3. Exposing port `3000` behind an HTTPS load balancer, keeping internal FastAPI traffic protected via `X-Internal-API-Key`.
