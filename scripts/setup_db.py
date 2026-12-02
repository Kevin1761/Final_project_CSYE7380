"""
One-stop database setup. Run from the repo root:
    python scripts/setup_db.py

1. creates the database named in DATABASE_URL if it doesn't exist;
2. creates any missing tables, with all current columns;
3. adds newer columns to tables that existed before (runs every file in
   migrations/, in name order).

Safe to run as many times as you like.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pymysql  # noqa: E402
from sqlalchemy import create_engine, inspect  # noqa: E402
from sqlalchemy.engine import make_url  # noqa: E402
from sqlalchemy.exc import OperationalError  # noqa: E402

from practice.database import DATABASE_URL  # noqa: E402
from practice.models import Base  # noqa: E402

MIGRATIONS = sorted((ROOT / "migrations").glob("*.sql"))


def create_database(url) -> None:
    try:
        conn = pymysql.connect(
            host=url.host or "localhost",
            port=url.port or 3306,
            user=url.username,
            password=url.password or "",
            charset="utf8mb4",
        )
    except pymysql.err.OperationalError as exc:
        code = exc.args[0] if exc.args else None
        if code == 2003:
            sys.exit(
                f"Cannot reach MySQL at {url.host}:{url.port or 3306}.\n"
                "Is MySQL installed and its service running?  (PowerShell: Get-Service *mysql*)"
            )
        if code == 1045:
            sys.exit(f"MySQL rejected user '{url.username}': check the password in practice/database.py.")
        raise
    with conn.cursor() as cur:
        cur.execute(
            f"CREATE DATABASE IF NOT EXISTS `{url.database}` "
            "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        )
    conn.commit()
    conn.close()
    print(f"Database `{url.database}` ready")


def migration_statements(path):
    # Drop comment lines first, so a ";" inside a comment can't split a statement.
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if not l.strip().startswith("--")]
    for chunk in "\n".join(lines).split(";"):
        stmt = chunk.strip()
        if stmt:
            yield stmt


def main():
    url = make_url(DATABASE_URL)
    create_database(url)

    engine = create_engine(DATABASE_URL)
    before = set(inspect(engine).get_table_names())
    Base.metadata.create_all(engine)
    created = set(inspect(engine).get_table_names()) - before
    print(f"Created tables: {', '.join(sorted(created)) or 'none (all existed)'}")

    # Tables that existed before create_all may lack newer columns.
    for path in MIGRATIONS:
        for stmt in migration_statements(path):
            first_line = stmt.splitlines()[0]
            try:
                with engine.begin() as conn:
                    conn.exec_driver_sql(stmt)
                print(f"Migrated ({path.name}): {first_line}")
            except OperationalError as exc:
                if "Duplicate column" not in str(exc):
                    raise
                # columns already there: nothing to do

    insp = inspect(engine)
    for table in ("verification_task", "claim", "evidence"):
        cols = [c["name"] for c in insp.get_columns(table)]
        print(f"\n{table}: {', '.join(cols)}")
    print("\nDone.")


if __name__ == "__main__":
    main()