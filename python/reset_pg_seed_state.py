from __future__ import annotations

import argparse
import os

import psycopg
from psycopg import sql


def resolve_database_url(explicit_url: str | None) -> str:
    if explicit_url:
        return explicit_url

    env_url = os.getenv("DATABASE_URL")
    if env_url:
        return env_url

    user = os.getenv("POSTGRES_USER", "crdc")
    password = os.getenv("POSTGRES_PASSWORD", "crdc")
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    database = os.getenv("POSTGRES_DB", "crdc")
    return f"postgresql://{user}:{password}@{host}:{port}/{database}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Drop/recreate schemas used by CRDC seeding scripts"
    )
    parser.add_argument("--database-url", default=None)
    parser.add_argument(
        "--raw-schema",
        default="raw",
        help="Schema containing seeded CSV tables",
    )
    parser.add_argument(
        "--analysis-schema",
        default="analysis",
        help="Schema containing ingestion metadata",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    database_url = resolve_database_url(args.database_url)

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                    sql.Identifier(args.raw_schema)
                )
            )
            cur.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                    sql.Identifier(args.analysis_schema)
                )
            )
            cur.execute(
                sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(
                    sql.Identifier(args.analysis_schema)
                )
            )
            cur.execute(
                sql.SQL(
                    """
                    CREATE TABLE IF NOT EXISTS {}.ingestion_runs (
                      id BIGSERIAL PRIMARY KEY,
                      source_name TEXT NOT NULL,
                      row_count INTEGER NOT NULL,
                      started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                      finished_at TIMESTAMPTZ
                    )
                    """
                ).format(sql.Identifier(args.analysis_schema))
            )
        conn.commit()

    print(
        f"Reset complete. Dropped/recreated schemas: {args.raw_schema}, {args.analysis_schema}"
    )


if __name__ == "__main__":
    main()
