from __future__ import annotations

import argparse
import csv
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import psycopg
from psycopg import sql

MAX_IDENTIFIER_LEN = 63


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_data_dir() -> Path:
    return repo_root() / "data" / "raw"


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


def discover_csv_files(data_dir: Path) -> list[Path]:
    files: list[Path] = []
    for segment in ("SCH", "LEA"):
        segment_dir = data_dir / segment
        if segment_dir.exists():
            files.extend(sorted(segment_dir.glob("*.csv")))
    return files


def sanitize_identifier(raw: str, fallback: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_]+", "_", raw.strip().lower())
    value = re.sub(r"_+", "_", value).strip("_")
    if not value:
        value = fallback
    if value[0].isdigit():
        value = f"c_{value}"
    return value[:MAX_IDENTIFIER_LEN]


def make_unique_identifier(base: str, used: set[str]) -> str:
    candidate = base[:MAX_IDENTIFIER_LEN]
    if candidate not in used:
        used.add(candidate)
        return candidate

    suffix = 2
    while True:
        suffix_text = f"_{suffix}"
        head = base[: MAX_IDENTIFIER_LEN - len(suffix_text)]
        candidate = f"{head}{suffix_text}"
        if candidate not in used:
            used.add(candidate)
            return candidate
        suffix += 1


def header_to_columns(header: list[str]) -> list[str]:
    if not header:
        raise ValueError("CSV header is empty")

    seen: set[str] = set()
    columns: list[str] = []
    for idx, name in enumerate(header, start=1):
        base = sanitize_identifier(name, fallback=f"col_{idx}")
        columns.append(make_unique_identifier(base, seen))
    return columns


def table_name_for(csv_path: Path, used: set[str]) -> str:
    folder = sanitize_identifier(csv_path.parent.name, fallback="raw")
    stem = sanitize_identifier(csv_path.stem, fallback="dataset")
    base = f"{folder}_{stem}"
    return make_unique_identifier(base, used)


def read_header(csv_path: Path) -> list[str]:
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
    if not header:
        raise ValueError(f"Missing header row in {csv_path}")
    return header


def ensure_metadata_table(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute("CREATE SCHEMA IF NOT EXISTS analysis")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis.ingestion_runs (
              id BIGSERIAL PRIMARY KEY,
              source_name TEXT NOT NULL,
              row_count INTEGER NOT NULL,
              started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
              finished_at TIMESTAMPTZ
            )
            """
        )


def ensure_destination_table(
    conn: psycopg.Connection,
    schema: str,
    table: str,
    columns: list[str],
    append: bool,
) -> None:
    column_defs = sql.SQL(", ").join(
        sql.SQL("{} TEXT").format(sql.Identifier(col)) for col in columns
    )
    create_stmt = sql.SQL("CREATE TABLE IF NOT EXISTS {}.{} ({})").format(
        sql.Identifier(schema),
        sql.Identifier(table),
        column_defs,
    )

    with conn.cursor() as cur:
        cur.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
        if not append:
            cur.execute(
                sql.SQL("DROP TABLE IF EXISTS {}.{}")
                .format(sql.Identifier(schema), sql.Identifier(table))
            )
        cur.execute(create_stmt)


def table_row_count(conn: psycopg.Connection, schema: str, table: str) -> int:
    with conn.cursor() as cur:
        cur.execute(
            sql.SQL("SELECT COUNT(*) FROM {}.{}")
            .format(sql.Identifier(schema), sql.Identifier(table))
        )
        count = cur.fetchone()
    return int(count[0]) if count else 0


def copy_csv(
    conn: psycopg.Connection,
    csv_path: Path,
    schema: str,
    table: str,
    columns: list[str],
    append: bool,
) -> int:
    column_list = sql.SQL(", ").join(sql.Identifier(col) for col in columns)
    copy_stmt = sql.SQL(
        "COPY {}.{} ({}) FROM STDIN WITH (FORMAT csv, HEADER true)"
    ).format(sql.Identifier(schema), sql.Identifier(table), column_list)

    before_count = table_row_count(conn, schema, table) if append else 0

    with conn.cursor() as cur:
        with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
            with cur.copy(copy_stmt) as copy:
                while chunk := handle.read(1024 * 1024):
                    copy.write(chunk)

    after_count = table_row_count(conn, schema, table)
    return max(0, after_count - before_count)


def record_ingestion_run(
    conn: psycopg.Connection,
    source_name: str,
    row_count: int,
    started_at: datetime,
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO analysis.ingestion_runs (source_name, row_count, started_at, finished_at)
            VALUES (%s, %s, %s, NOW())
            """,
            (source_name, row_count, started_at),
        )


def seed(
    conn: psycopg.Connection | None,
    data_dir: Path,
    schema: str,
    append: bool,
    only_filters: list[str],
    limit: int | None,
    dry_run: bool,
) -> None:
    csv_files = discover_csv_files(data_dir)
    if only_filters:
        lowered = [part.lower() for part in only_filters]
        csv_files = [
            file
            for file in csv_files
            if any(part in str(file.relative_to(data_dir)).lower() for part in lowered)
        ]

    if limit is not None:
        csv_files = csv_files[:limit]

    if not csv_files:
        raise SystemExit(f"No CSV files found in {data_dir}")

    used_tables: set[str] = set()

    for csv_path in csv_files:
        relative = csv_path.relative_to(data_dir)
        header = read_header(csv_path)
        columns = header_to_columns(header)
        table = table_name_for(csv_path, used_tables)

        if dry_run:
            print(f"[dry-run] {relative} -> {schema}.{table} ({len(columns)} columns)")
            continue

        if conn is None:
            raise RuntimeError("Database connection is required when dry-run is disabled")

        started_at = datetime.now(timezone.utc)
        try:
            ensure_destination_table(conn, schema, table, columns, append=append)
            row_count = copy_csv(conn, csv_path, schema, table, columns, append=append)
            record_ingestion_run(conn, str(relative), row_count, started_at)
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        print(f"Seeded {relative} -> {schema}.{table} ({row_count} rows)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Seed Postgres tables from CRDC CSV files under data/raw"
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Postgres connection string. Falls back to DATABASE_URL or POSTGRES_* vars.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data_dir(),
        help="Path containing SCH/ and LEA/ CSV directories.",
    )
    parser.add_argument("--schema", default="raw", help="Destination schema name.")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to existing tables instead of truncating before each load.",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Substring filter for relative CSV path (repeatable).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N CSV files after filtering.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print file-to-table mappings without writing to Postgres.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    data_dir: Path = args.data_dir
    if not data_dir.exists():
        raise SystemExit(f"Data directory does not exist: {data_dir}")

    if args.dry_run:
        seed(
            conn=None,
            data_dir=data_dir,
            schema=args.schema,
            append=args.append,
            only_filters=args.only,
            limit=args.limit,
            dry_run=True,
        )
        return

    database_url = resolve_database_url(args.database_url)
    with psycopg.connect(database_url) as conn:
        ensure_metadata_table(conn)
        seed(
            conn=conn,
            data_dir=data_dir,
            schema=args.schema,
            append=args.append,
            only_filters=args.only,
            limit=args.limit,
            dry_run=False,
        )


if __name__ == "__main__":
    main()
