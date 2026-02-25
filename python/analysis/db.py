from __future__ import annotations

import io
from typing import Iterable

import pandas as pd
import psycopg
from psycopg import sql

from analysis.config import database_url


def connect(url: str | None = None) -> psycopg.Connection:
    return psycopg.connect(url or database_url())


def query_df(conn: psycopg.Connection, query: str) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(query)
        rows = cur.fetchall()
        columns = [desc.name for desc in cur.description]
    return pd.DataFrame(rows, columns=columns)


def ensure_schema(conn: psycopg.Connection, schema: str) -> None:
    with conn.cursor() as cur:
        cur.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
    conn.commit()


def _sql_type(dtype: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(dtype):
        return "BOOLEAN"
    if pd.api.types.is_numeric_dtype(dtype):
        return "DOUBLE PRECISION"
    return "TEXT"


def replace_table(conn: psycopg.Connection, schema: str, table: str, df: pd.DataFrame) -> None:
    ensure_schema(conn, schema)

    if len(df.columns) == 0:
        with conn.cursor() as cur:
            cur.execute(
                sql.SQL("DROP TABLE IF EXISTS {}.{}").format(
                    sql.Identifier(schema), sql.Identifier(table)
                )
            )
            cur.execute(
                sql.SQL("CREATE TABLE {}.{} (_empty BOOLEAN)").format(
                    sql.Identifier(schema), sql.Identifier(table)
                )
            )
        conn.commit()
        return

    column_defs = [
        sql.SQL("{} {}").format(sql.Identifier(col), sql.SQL(_sql_type(df[col])))
        for col in df.columns
    ]

    with conn.cursor() as cur:
        cur.execute(
            sql.SQL("DROP TABLE IF EXISTS {}.{}").format(
                sql.Identifier(schema), sql.Identifier(table)
            )
        )
        cur.execute(
            sql.SQL("CREATE TABLE {}.{} ({})").format(
                sql.Identifier(schema),
                sql.Identifier(table),
                sql.SQL(", ").join(column_defs),
            )
        )

        if len(df.index) > 0:
            buffer = io.StringIO()
            df.to_csv(buffer, index=False, header=False, na_rep="")
            buffer.seek(0)
            cols = sql.SQL(", ").join(sql.Identifier(c) for c in df.columns)
            copy_stmt = sql.SQL(
                "COPY {}.{} ({}) FROM STDIN WITH (FORMAT csv, NULL '')"
            ).format(sql.Identifier(schema), sql.Identifier(table), cols)
            with cur.copy(copy_stmt) as cp:
                while chunk := buffer.read(1024 * 1024):
                    cp.write(chunk)

    conn.commit()


def export_tables(conn: psycopg.Connection, schema: str, tables: Iterable[str]) -> dict[str, pd.DataFrame]:
    return {
        table: query_df(conn, f"SELECT * FROM {schema}.{table}")
        for table in tables
    }
