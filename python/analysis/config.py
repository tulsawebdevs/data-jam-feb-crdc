from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = REPO_ROOT / "outputs"
FIGURES_STATIC_DIR = OUTPUTS_DIR / "figures" / "static"
FIGURES_INTERACTIVE_DIR = OUTPUTS_DIR / "figures" / "interactive"
DATA_EXPORT_DIR = OUTPUTS_DIR / "tables"
DOCS_DIR = REPO_ROOT / "docs"
REPORT_PATH = DOCS_DIR / "analysis.md"


def database_url() -> str:
    env_url = os.getenv("DATABASE_URL")
    if env_url:
        return env_url

    user = os.getenv("POSTGRES_USER", "crdc")
    password = os.getenv("POSTGRES_PASSWORD", "crdc")
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    database = os.getenv("POSTGRES_DB", "crdc")
    return f"postgresql://{user}:{password}@{host}:{port}/{database}"
