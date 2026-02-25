# CRDC 2021-22 Data Analysis Bootstrap

This repository now includes a **dual-stack data analysis setup**:

- **Python** workspace for pandas-based analysis
- **TypeScript** workspace for Node-based data tooling
- **Docker + Postgres** for local database-backed experiments

The source data files in `data/raw` (for example `data/raw/SCH/*.csv` and `data/raw/LEA/*.csv`) are used by the smoke-test and seeding scripts.

## Repository Layout

```text
.
├── data/
│   ├── raw/
│   │   ├── LEA/
│   │   └── SCH/
├── python/
│   ├── pyproject.toml
│   ├── seed_pg.py
│   ├── reset_pg_seed_state.py
│   └── smoke_test.py
├── typescript/
│   ├── package.json
│   ├── tsconfig.json
│   └── src/
│       └── smoke-test.ts
├── docker/
│   └── postgres/
│       └── init/
│           └── 001_create_schema.sql
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

## 1) Python Smoke Test

```bash
# install uv once if needed: https://docs.astral.sh/uv/getting-started/installation/
uv sync --project python
uv run --project python python python/smoke_test.py
```

## 2) TypeScript Smoke Test

```bash
npm --prefix typescript install
npm --prefix typescript run smoke
```

## 3) Start Postgres with Docker

```bash
cp .env.example .env
docker compose up -d pg
```

Useful checks:

```bash
docker compose ps
docker compose logs -f pg
```

## 4) Seed Postgres from `data/raw`

Preview table mappings (no DB writes):

```bash
uv run --project python python python/seed_pg.py --dry-run --limit 5
```

Load all CSVs into schema `raw`:

```bash
uv run --project python python python/seed_pg.py
```

Useful options:

```bash
# only load files that match a substring
uv run --project python python python/seed_pg.py --only "SCH/Advanced" --only "LEA"

# load into a custom schema
uv run --project python python python/seed_pg.py --schema crdc_raw

# append instead of replacing each table
uv run --project python python python/seed_pg.py --append
```

Reset seed state (drops raw + metadata schemas and recreates metadata table):

```bash
uv run --project python python python/reset_pg_seed_state.py
```

Connection defaults:

- Host: `localhost`
- Port: `5432`
- Database: `crdc`
- User: `crdc`
- Password: `crdc`

Override values in `.env` as needed.

## Optional: Launch a Dev Container with both runtimes

The compose file also defines an `analysis` service (profile `dev`) built from `Dockerfile`.

```bash
docker compose --profile dev up -d analysis
```

This mounts the full repository at `/workspace` and keeps the container alive for interactive work.
