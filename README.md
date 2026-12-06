# Hire Pivot Agents (`codesnooper-agents`)

> Python FastAPI + LangGraph microservice for PII-safe career-profile parsing, profile synchronization, and automated ATS resume & portfolio curation — deployed on [Modal.com](https://modal.com).

For full cross-repo schemas and payloads, see [`../DATA_CONTRACTS.md`](../DATA_CONTRACTS.md).
For frontend context, see [`docs/FRONTEND_CONTEXT.md`](./docs/FRONTEND_CONTEXT.md).

---

## Tech Stack

| Layer | Technology |
|:---|:---|
| **API** | FastAPI (async, Python 3.12+) |
| **Agents** | LangChain + LangGraph |
| **LLM** | Google Gemini (`gemini-3.5-flash-lite`), Mistral fallback (`ministral-8b-latest`) |
| **PII Protection** | Custom `PIIVault` (`app/core/pii_anonymizer.py`: anonymize → LLM → restore) |
| **Database** | Firebase Firestore (`firebase-admin`) |
| **Deployment** | Modal.com (`modal_app.py`) |
| **Tooling** | UV · Pyright (strict) · Ruff · Sentry · LangSmith · pytest |

---

## Local Setup

```bash
uv sync --all-extras
cp .env.example .env
```

Required `.env` keys (see [`../LOCAL_DEV_SETUP.md`](../LOCAL_DEV_SETUP.md) for the full matrix):

```env
GOOGLE_APPLICATION_CREDENTIALS=./serviceAccountKey.json
GOOGLE_API_KEY=your-gemini-api-key
CHAT_MISTRAL_API_KEY=your-mistral-api-key
M2M_SIGNING_SECRET=your-shared-hmac-secret         # Preferred M2M auth
API_GATEWAY_TOKEN=your-shared-gateway-token       # Fallback static token
BRIGHTDATA_API_KEY=your-brightdata-api-key        # LinkedIn extraction
CAREER_PROFILE_BLOB_STORE_ID=store_id_from_vercel
CAREER_PROFILE_BLOB_READ_WRITE_TOKEN=vercel_blob_token
APP_ENV=development
APP_DEBUG=true
```

Run locally:

```bash
uv run fastapi dev app/main.py
# → http://localhost:8000 (Swagger UI at /docs when APP_DEBUG=true)
```

---

## Quality Checks

```bash
uv run ruff format --check . && uv run ruff check . && uv run pyright && uv run pytest -v
```

---

## Deployment to Modal.com

```bash
uv run modal setup
uv run modal serve modal_app.py   # Ephemeral test deploy
uv run modal deploy modal_app.py  # Production deploy
```

- Production secrets live in Modal Secret **`codesnooper-secrets`**.
- CI/CD deploys automatically on merge to `main` via `.github/workflows/deploy-modal.yml` (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`).

---

## Code Structure

```text
codesnooper-agents/
├── app/
│   ├── main.py                      # FastAPI app factory, routers & middleware
│   ├── brand.py                     # Central brand constants ("Hire Pivot Agents")
│   ├── config.py                    # Pydantic settings
│   ├── agents/                      # LangGraph workflows & scrapers
│   │   ├── base.py
│   │   ├── linkedin_scraper.py
│   │   ├── portfolio_generator_agent.py
│   │   ├── resume_generator_agent.py
│   │   ├── resume_parser_agent.py
│   │   └── vercel_blob_source.py
│   ├── controllers/                 # Orchestration, PIIVault & Firestore persistence
│   ├── core/                        # middleware (HMAC/token), pii_anonymizer, resume_jobs, sentry
│   ├── models/                      # Pydantic DTOs (resume, resume_generator, portfolio)
│   ├── prompts/                     # Versioned prompt templates (resume_parser, resume_generator, portfolio_generator)
│   ├── repositories/                # firebase_client.py (Firestore async CRUD)
│   └── views/                       # FastAPI routers (/health, /resume, /portfolio)
├── docs/FRONTEND_CONTEXT.md         # Companion Next.js app context
├── modal_app.py                     # Modal ASGI & background job runner
└── tests/                           # pytest unit & integration tests
```

---

## Live API Endpoints

| Method | Path | Auth | Purpose |
|:---|:---|:---|:---|
| `GET` | `/api/v1/hello` | No | Service greeting & version |
| `GET` | `/api/v1/health` | No | Health check + Firebase connectivity |
| `POST` | `/api/v1/resume/parse` | Yes | Async resume/LinkedIn parse (`202`) |
| `POST` | `/api/v1/resume/combine` | Yes | Async import + merge into `profile/{uid}` (`202`) |
| `POST` | `/api/v1/resume/sync` | Yes | Async `authoritative` / `additive` profile sync (`202`) |
| `POST` | `/api/v1/resume/generate` | Yes | Async ATS resume generation (`202`) |
| `GET` / `DELETE` | `/api/v1/resume/jobs/{job_id}` | Yes | Poll status / clean up resume job |
| `POST` | `/api/v1/portfolio/generate` | Yes | Async PortfolioV2 draft curation (`202`) |
| `POST` | `/api/v1/portfolio/enhance` | Yes | Sync section rewrite (`200`) |
| `GET` / `DELETE` | `/api/v1/portfolio/jobs/{job_id}` | Yes | Poll status / clean up portfolio job |

See [`../DATA_CONTRACTS.md`](../DATA_CONTRACTS.md) for full request/response contracts.
