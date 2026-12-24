"""Creates the database and tables. Run once: python setup_db.py"""
import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
import app

url = app.env("DATABASE_URL")
if not url:
    raise SystemExit("Add DATABASE_URL to .env first.")
name = conninfo_to_dict(url)["dbname"]
try:
    psycopg.connect(url).close()
except psycopg.OperationalError:
    with psycopg.connect(make_conninfo(url, dbname="postgres"), autocommit=True) as conn:
        conn.execute(sql.SQL("create database {}").format(sql.Identifier(name)))
with psycopg.connect(url) as conn:
    if conn.execute("select to_regclass('budgets')").fetchone()[0]:
        raise SystemExit("Tables already exist. Nothing changed.")
    conn.execute((app.ROOT / "database" / "schema.sql").read_text())
print("Database ready.")
