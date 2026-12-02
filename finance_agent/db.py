"""Tiny data-warehouse layer. SQLite here; swap the connection for Postgres in production.

Production swap (one line):  sqlalchemy.create_engine("postgresql://user:pwd@host/db")
and use pandas.to_sql / read_sql exactly as below.
"""
import sqlite3

import pandas as pd

from finance_agent.config import DB_PATH


def connect():
    return sqlite3.connect(DB_PATH)


def save(df: pd.DataFrame, table: str, if_exists="replace"):
    with connect() as con:
        df.to_sql(table, con, if_exists=if_exists, index=False)


def load(table_or_sql: str) -> pd.DataFrame:
    sql = table_or_sql if " " in table_or_sql else f"SELECT * FROM {table_or_sql}"
    with connect() as con:
        return pd.read_sql(sql, con)


def tables():
    with connect() as con:
        return [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
