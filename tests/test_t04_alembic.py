"""Alembic migration tests for T04 on throwaway local Postgres databases."""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest
from psycopg.rows import dict_row

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from t04_helpers import (
    REPO_ROOT,
    USER_A,
    USER_B,
    maintenance_dsn,
    psycopg_dsn,
    run_alembic,
    run_alembic_ok,
    temp_db_url,
)

REVISION = "0001_t04_history"
TABLES = {"prediction_runs", "prediction_items", "bookmarks"}


@pytest.fixture
def temp_db():
    name = f"multi_aop_t04_alembic_{os.getpid()}"
    admin = psycopg.connect(maintenance_dsn(), autocommit=True)
    admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
    admin.execute(f'CREATE DATABASE "{name}"')
    admin.close()
    url = temp_db_url(name)
    try:
        yield SimpleNamespace(name=name, url=url)
    finally:
        admin = psycopg.connect(maintenance_dsn(), autocommit=True)
        admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        admin.execute('DROP ROLE IF EXISTS "t04_rls_tester"')
        admin.close()


def _query(url: str, sql: str, params=()):
    with psycopg.connect(
        psycopg_dsn(url), row_factory=dict_row, autocommit=True
    ) as conn:
        return conn.execute(sql, params).fetchall()


def _public_tables(url: str) -> set[str]:
    rows = _query(
        url,
        "SELECT tablename FROM pg_tables WHERE schemaname = 'public'",
    )
    return {row["tablename"] for row in rows}


def test_alembic_upgrade_downgrade_roundtrip_and_schema(temp_db):
    run_alembic_ok(temp_db.url, "upgrade", "head")
    assert TABLES <= _public_tables(temp_db.url)
    version = _query(temp_db.url, "SELECT version_num FROM alembic_version")
    assert [row["version_num"] for row in version] == [REVISION]

    columns = {
        (row["table_name"], row["column_name"]): row["data_type"]
        for row in _query(
            temp_db.url,
            "SELECT table_name, column_name, data_type "
            "FROM information_schema.columns WHERE table_schema = 'public'",
        )
    }
    expected_types = {
        ("prediction_runs", "id"): "uuid",
        ("prediction_runs", "user_id"): "uuid",
        ("prediction_runs", "client_claim_id"): "text",
        ("prediction_runs", "origin"): "text",
        ("prediction_runs", "mode"): "text",
        ("prediction_runs", "title"): "text",
        ("prediction_runs", "status"): "text",
        ("prediction_runs", "input_count"): "integer",
        ("prediction_runs", "aop_count"): "integer",
        ("prediction_runs", "threshold"): "double precision",
        ("prediction_runs", "model_version"): "text",
        ("prediction_runs", "model_sha256"): "text",
        ("prediction_runs", "input_hash"): "text",
        ("prediction_runs", "processing_ms"): "integer",
        ("prediction_runs", "error_message"): "text",
        ("prediction_runs", "created_at"): "timestamp with time zone",
        ("prediction_items", "id"): "uuid",
        ("prediction_items", "run_id"): "uuid",
        ("prediction_items", "seq_index"): "integer",
        ("prediction_items", "sequence"): "text",
        ("prediction_items", "length"): "integer",
        ("prediction_items", "probability"): "double precision",
        ("prediction_items", "prediction"): "smallint",
        ("prediction_items", "is_aop"): "boolean",
        ("prediction_items", "confidence"): "text",
        ("prediction_items", "is_out_of_domain"): "boolean",
        ("prediction_items", "known_dataset_hit"): "text",
        ("prediction_items", "descriptors"): "jsonb",
        ("prediction_items", "created_at"): "timestamp with time zone",
        ("bookmarks", "id"): "uuid",
        ("bookmarks", "user_id"): "uuid",
        ("bookmarks", "sequence"): "text",
        ("bookmarks", "note"): "text",
        ("bookmarks", "wet_lab_label"): "text",
        ("bookmarks", "created_at"): "timestamp with time zone",
    }
    for key, expected in expected_types.items():
        assert columns.get(key) == expected, key

    constraints = {
        row["conname"]: row
        for row in _query(
            temp_db.url,
            "SELECT conname, contype, conrelid::regclass::text AS table_name, "
            "confdeltype, pg_get_constraintdef(oid) AS definition "
            "FROM pg_constraint WHERE connamespace = 'public'::regnamespace",
        )
    }
    expected_checks = {
        "ck_prediction_runs_origin": "prediction_runs",
        "ck_prediction_runs_mode": "prediction_runs",
        "ck_prediction_runs_status": "prediction_runs",
        "ck_prediction_runs_input_count": "prediction_runs",
        "ck_prediction_runs_aop_count": "prediction_runs",
        "ck_prediction_runs_threshold": "prediction_runs",
        "ck_prediction_items_seq_index": "prediction_items",
        "ck_prediction_items_length": "prediction_items",
        "ck_prediction_items_probability": "prediction_items",
        "ck_prediction_items_prediction": "prediction_items",
        "ck_prediction_items_confidence": "prediction_items",
        "ck_bookmarks_wet_lab_label": "bookmarks",
    }
    for name, table in expected_checks.items():
        assert name in constraints, name
        assert constraints[name]["contype"] == "c"
        assert constraints[name]["table_name"] == table

    origin_def = constraints["ck_prediction_runs_origin"]["definition"]
    assert "server_verified" in origin_def and "client_claimed" in origin_def
    probability_def = constraints["ck_prediction_items_probability"][
        "definition"
    ]
    assert "probability" in probability_def
    assert ">= (0)" in probability_def
    assert "<= (1)" in probability_def
    assert "prediction" in constraints["ck_prediction_items_prediction"][
        "definition"
    ]

    assert constraints["uq_prediction_runs_user_client_claim_id"]["contype"] == "u"
    assert constraints["uq_prediction_items_run_seq"]["contype"] == "u"
    assert constraints["uq_bookmarks_user_sequence"]["contype"] == "u"
    item_fk = constraints["fk_prediction_items_run_id_prediction_runs"]
    assert item_fk["contype"] == "f"
    assert item_fk["confdeltype"] == "c"
    assert "prediction_runs" in item_fk["definition"]

    indexes = {
        row["indexname"]: row["indexdef"]
        for row in _query(
            temp_db.url,
            "SELECT indexname, indexdef FROM pg_indexes "
            "WHERE schemaname = 'public'",
        )
    }
    assert "ix_prediction_runs_user_created_at" in indexes
    runs_index = indexes["ix_prediction_runs_user_created_at"].upper()
    assert "USER_ID" in runs_index and "CREATED_AT DESC" in runs_index
    assert "ix_prediction_items_run_aop_prob" in indexes
    items_index = indexes["ix_prediction_items_run_aop_prob"].upper()
    assert "RUN_ID" in items_index and "IS_AOP" in items_index
    assert "PROBABILITY DESC" in items_index
    assert "ix_bookmarks_user_created_at" in indexes
    assert "CREATED_AT DESC" in indexes[
        "ix_bookmarks_user_created_at"
    ].upper()

    # Plain local Postgres has no auth schema: RLS and auth FKs are skipped.
    rls = {
        row["relname"]: row["relrowsecurity"]
        for row in _query(
            temp_db.url,
            "SELECT relname, relrowsecurity FROM pg_class "
            "WHERE relname IN ('prediction_runs','prediction_items','bookmarks')",
        )
    }
    assert rls == {table: False for table in TABLES}
    assert _query(
        temp_db.url, "SELECT count(*) AS c FROM pg_policies WHERE schemaname='public'"
    )[0]["c"] == 0
    assert "fk_prediction_runs_user_id_auth_users" not in constraints
    assert "fk_bookmarks_user_id_auth_users" not in constraints

    run_alembic_ok(temp_db.url, "downgrade", "base")
    assert TABLES.isdisjoint(_public_tables(temp_db.url))
    run_alembic_ok(temp_db.url, "upgrade", "head")
    assert TABLES <= _public_tables(temp_db.url)


def test_alembic_requires_database_url():
    env = os.environ.copy()
    env.pop("DATABASE_URL", None)
    env.pop("SUPABASE_URL", None)
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "current"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "DATABASE_URL is not configured" in result.stderr


def test_supabase_conditional_fks_and_rls_policies(temp_db):
    # First apply on a plain database (RLS skipped), then add a Supabase-like
    # auth schema and re-run the migration from base.
    run_alembic_ok(temp_db.url, "upgrade", "head")
    with psycopg.connect(
        psycopg_dsn(temp_db.url), row_factory=dict_row, autocommit=True
    ) as conn:
        conn.execute("CREATE SCHEMA auth")
        conn.execute("CREATE TABLE auth.users (id uuid PRIMARY KEY)")
        conn.execute(
            """
            CREATE FUNCTION auth.uid() RETURNS uuid
            LANGUAGE sql STABLE AS $$
                SELECT NULLIF(current_setting('request.jwt.claim.sub', true), '')::uuid
            $$
            """
        )
        conn.execute('DROP ROLE IF EXISTS "t04_rls_tester"')
        conn.execute('CREATE ROLE "t04_rls_tester" NOLOGIN')
        conn.execute('GRANT USAGE ON SCHEMA public, auth TO "t04_rls_tester"')
    run_alembic_ok(temp_db.url, "downgrade", "base")
    run_alembic_ok(temp_db.url, "upgrade", "head")

    constraints = {
        row["conname"]: row
        for row in _query(
            temp_db.url,
            "SELECT conname, contype, confdeltype, "
            "pg_get_constraintdef(oid) AS definition FROM pg_constraint "
            "WHERE connamespace = 'public'::regnamespace",
        )
    }
    for name in (
        "fk_prediction_runs_user_id_auth_users",
        "fk_bookmarks_user_id_auth_users",
    ):
        assert name in constraints, name
        assert constraints[name]["contype"] == "f"
        assert constraints[name]["confdeltype"] == "c"
        assert "auth.users" in constraints[name]["definition"]

    rls = {
        row["relname"]: row["relrowsecurity"]
        for row in _query(
            temp_db.url,
            "SELECT relname, relrowsecurity FROM pg_class "
            "WHERE relname IN ('prediction_runs','prediction_items','bookmarks')",
        )
    }
    assert rls == {table: True for table in TABLES}

    policies = {
        (row["tablename"], row["policyname"]): row
        for row in _query(
            temp_db.url,
            "SELECT tablename, policyname, cmd, qual, with_check "
            "FROM pg_policies WHERE schemaname = 'public'",
        )
    }
    expected_policies = set()
    for table in ("prediction_runs", "bookmarks", "prediction_items"):
        for action in ("select", "insert", "update", "delete"):
            expected_policies.add((table, f"{table}_{action}_own"))
    assert set(policies) == expected_policies
    assert len(policies) == 12

    for table in ("prediction_runs", "bookmarks"):
        row = policies[(table, f"{table}_select_own")]
        assert row["cmd"] == "SELECT"
        assert "user_id = auth.uid()" in row["qual"]
        insert_row = policies[(table, f"{table}_insert_own")]
        assert insert_row["cmd"] == "INSERT"
        assert "user_id = auth.uid()" in insert_row["with_check"]
        update_row = policies[(table, f"{table}_update_own")]
        assert "user_id = auth.uid()" in update_row["qual"]
        assert "user_id = auth.uid()" in update_row["with_check"]
        delete_row = policies[(table, f"{table}_delete_own")]
        assert "user_id = auth.uid()" in delete_row["qual"]

    for action in ("select", "insert", "update", "delete"):
        row = policies[("prediction_items", f"prediction_items_{action}_own")]
        expression = row["qual"] if action in ("select", "update", "delete") else row["with_check"]
        assert "EXISTS" in expression.upper()
        assert "prediction_runs" in expression
        assert "auth.uid()" in expression
        if action == "update":
            assert "EXISTS" in row["with_check"].upper()

    # Behavioural RLS check with a non-superuser role and a stub auth.uid().
    with psycopg.connect(
        psycopg_dsn(temp_db.url), row_factory=dict_row, autocommit=True
    ) as conn:
        conn.execute(
            "GRANT SELECT, INSERT, UPDATE, DELETE ON prediction_runs, "
            "prediction_items, bookmarks TO \"t04_rls_tester\""
        )
        conn.execute(
            "INSERT INTO auth.users (id) VALUES (%s), (%s)",
            (str(USER_A), str(USER_B)),
        )
        run_a = conn.execute(
            "INSERT INTO prediction_runs "
            "(user_id, origin, input_count, model_version, model_sha256, input_hash) "
            "VALUES (%s, 'server_verified', 1, 'v2', 'sha', 'hash') RETURNING id",
            (str(USER_A),),
        ).fetchone()["id"]
        run_b = conn.execute(
            "INSERT INTO prediction_runs "
            "(user_id, origin, input_count, model_version, model_sha256, input_hash) "
            "VALUES (%s, 'server_verified', 1, 'v2', 'sha', 'hash') RETURNING id",
            (str(USER_B),),
        ).fetchone()["id"]
        for run_id in (run_a, run_b):
            conn.execute(
                "INSERT INTO prediction_items "
                "(run_id, seq_index, sequence, length, probability, prediction, "
                "is_aop, confidence, is_out_of_domain) "
                "VALUES (%s, 0, 'AC', 2, 0.9, 1, true, 'high', false)",
                (str(run_id),),
            )

    with psycopg.connect(
        psycopg_dsn(temp_db.url), row_factory=dict_row, autocommit=True
    ) as conn:
        conn.execute('SET ROLE "t04_rls_tester"')
        conn.execute(
            "SELECT set_config('request.jwt.claim.sub', %s, false)",
            (str(USER_A),),
        )
        visible_runs = conn.execute(
            "SELECT user_id FROM prediction_runs"
        ).fetchall()
        assert [str(row["user_id"]) for row in visible_runs] == [str(USER_A)]
        visible_items = conn.execute(
            "SELECT run_id FROM prediction_items"
        ).fetchall()
        assert [str(row["run_id"]) for row in visible_items] == [str(run_a)]

        updated_other = conn.execute(
            "UPDATE prediction_runs SET title = 'hijack' WHERE id = %s",
            (str(run_b),),
        )
        assert updated_other.rowcount == 0
        deleted_other = conn.execute(
            "DELETE FROM prediction_runs WHERE id = %s", (str(run_b),)
        )
        assert deleted_other.rowcount == 0
        deleted_other_items = conn.execute(
            "DELETE FROM prediction_items WHERE run_id = %s", (str(run_b),)
        )
        assert deleted_other_items.rowcount == 0

        with pytest.raises(psycopg.Error):
            conn.execute(
                "INSERT INTO prediction_runs "
                "(user_id, origin, input_count, model_version, model_sha256, input_hash) "
                "VALUES (%s, 'server_verified', 1, 'v2', 'sha', 'hash')",
                (str(USER_B),),
            )

        own_insert = conn.execute(
            "INSERT INTO prediction_runs "
            "(user_id, origin, input_count, model_version, model_sha256, input_hash) "
            "VALUES (%s, 'server_verified', 1, 'v2', 'sha', 'hash') RETURNING id",
            (str(USER_A),),
        ).fetchone()
        assert own_insert and own_insert["id"]
