# ResearchPilot

Upload research paper PDFs, ask questions across one or several papers, and inspect verified answers with exact page-and-passage click-to-source citations.

> **Current status:** Phase 1 complete (scaffold, Docker Compose, config, database models + initial Alembic migration, `/health` & `/ready`, structured JSON logging, unified errors, CI).

## Quick start (Docker Compose)

1. Copy `.env.example` to `.env` and fill in `SECRET_KEY`, `POSTGRES_PASSWORD`, and `GEMINI_API_KEY`:
   ```bash
   cp .env.example .env
   ```
2. Start the stack:
   ```bash
   docker compose -f deploy/docker-compose.yml --env-file .env up --build
   ```
3. Open:
   - App: `http://localhost:8080`
   - Health: `http://localhost:8080/api/v1/health`
   - Readiness: `http://localhost:8080/api/v1/ready`
   - OpenAPI docs: `http://localhost:8080/api/v1/docs`

## Local checks (no Docker)

Backend:
```bash
cd backend
ruff check app alembic ../tests/backend
mypy app
pytest
```

ML service:
```bash
cd ml
ruff check app ../tests/ml
mypy app
pytest
```

## Licensing & Privacy Notes

- **PyMuPDF (planned in Phase 3)** is licensed under the **GNU AGPL v3.0**. Deploying this application as a closed-source commercial SaaS requires a commercial licence from Artifex Software.
- **Gemini free tier:** Content sent to the free-tier Gemini API may be reviewed and used by Google to improve its products.
