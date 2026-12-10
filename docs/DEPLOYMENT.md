# Deployment

## Option 1 – local Python (verified)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
PYTHONPATH=. python -m supplyiq.services.pipeline --fast   # or without --fast for the full model set
PYTHONPATH=. streamlit run app/streamlit_app.py             # http://localhost:8501
PYTHONPATH=. uvicorn api.main:app --port 8000               # http://localhost:8000/docs
```

Default storage is SQLite at `data/supplyiq.db`. The UI's *Data Management → Reset demo data* re-runs the pipeline.

## Option 2 – local PostgreSQL (verified)

```bash
createdb supplyiq
export DATABASE_URL=postgresql+psycopg2://<user>@localhost:5432/supplyiq
PYTHONPATH=. python -m supplyiq.services.pipeline --fast
```

Verified during the build against PostgreSQL 16 (pipeline + API).

## Option 3 – Docker Compose (written, not executed in the build environment)

```bash
cp .env.example .env          # optionally set ANTHROPIC_API_KEY and POSTGRES_PASSWORD
docker compose up --build
```

Services: `db` (PostgreSQL 16, health-checked) → `pipeline` (one-off, `--fast` by default) → `api` (:8000) and
`app` (:8501). Data volumes `pgdata` and `appdata`. For the full model set, edit the pipeline `command` in
`docker-compose.yml` to drop `--fast`.

⚠️ No Docker daemon was available while building, so the images were not built and compose was not run. Expect to
check: image build time (scientific Python wheels), the pipeline's runtime on the container's CPUs, and the
`service_completed_successfully` dependency on your Compose version (v2.20+).

## Option 4 – Streamlit Community Cloud / any PaaS (steps, not performed)

1. Push the repository to GitHub (see below).
2. Create an app pointing to `app/streamlit_app.py`; Python 3.12.
3. Add secrets (`ANTHROPIC_API_KEY`, optionally `DATABASE_URL` for a managed PostgreSQL).
4. The first start has no data: open *Data Management → Reset demo data* (fast mode) once, or pre-build the SQLite
   file in CI.

## Publishing to GitHub (to be done by the owner)

The repository is committed locally. GitHub credentials were not available in the build environment, so it has not
been pushed. To publish:

```bash
gh repo create supplyiq --public --source . --remote origin   # or create it on github.com
git push -u origin main
```

Before pushing, confirm `git status` shows no `.env` file and no `data/*.db` (both are git-ignored).

## Production hardening checklist

* Authentication (SSO) and role-based approval limits.
* Managed PostgreSQL with backups; Alembic migrations.
* Scheduled pipeline (daily) with alerting on `FAILED` runs.
* Secrets in a vault / platform secret store, never in images.
* HTTPS, CORS restricted to the UI origin, request logging without payloads.
