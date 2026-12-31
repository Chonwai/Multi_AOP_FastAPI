"""Create prediction history schema (runs, items, bookmarks).

Revision ID: 0001_t04_history
Revises:
Create Date: 2027-01-01

Supabase-only hardening is applied conditionally so the same migration runs on
plain local Postgres:

* When ``auth.users`` exists, ``user_id`` columns get ON DELETE CASCADE FKs to
  ``auth.users(id)``.
* When ``auth.uid()`` exists, RLS is enabled on all three tables with per-user
  policies (``user_id = auth.uid()``; items via EXISTS over prediction_runs).

Without the Supabase ``auth`` schema both blocks are skipped and application
level ``user_id`` filtering remains the active guard.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0001_t04_history"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "prediction_runs",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("client_claim_id", sa.Text(), nullable=True),
        sa.Column("origin", sa.Text(), nullable=False),
        sa.Column(
            "mode",
            sa.Text(),
            server_default=sa.text("'single'"),
            nullable=False,
        ),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column(
            "status",
            sa.Text(),
            server_default=sa.text("'completed'"),
            nullable=False,
        ),
        sa.Column("input_count", sa.Integer(), nullable=False),
        sa.Column(
            "aop_count",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "threshold",
            postgresql.DOUBLE_PRECISION(),
            server_default=sa.text("0.5"),
            nullable=False,
        ),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column("model_sha256", sa.Text(), nullable=False),
        sa.Column("input_hash", sa.Text(), nullable=False),
        sa.Column("processing_ms", sa.Integer(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            postgresql.TIMESTAMP(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "user_id",
            "client_claim_id",
            name="uq_prediction_runs_user_client_claim_id",
        ),
        sa.CheckConstraint(
            "origin IN ('server_verified','client_claimed')",
            name="ck_prediction_runs_origin",
        ),
        sa.CheckConstraint(
            "mode IN ('single','batch','sliding_window')",
            name="ck_prediction_runs_mode",
        ),
        sa.CheckConstraint(
            "status IN ('queued','running','completed','failed')",
            name="ck_prediction_runs_status",
        ),
        sa.CheckConstraint(
            "input_count >= 0", name="ck_prediction_runs_input_count"
        ),
        sa.CheckConstraint("aop_count >= 0", name="ck_prediction_runs_aop_count"),
        sa.CheckConstraint(
            "threshold >= 0 AND threshold <= 1",
            name="ck_prediction_runs_threshold",
        ),
    )

    op.create_table(
        "bookmarks",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("sequence", sa.Text(), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("wet_lab_label", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            postgresql.TIMESTAMP(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "user_id", "sequence", name="uq_bookmarks_user_sequence"
        ),
        sa.CheckConstraint(
            "wet_lab_label IS NULL OR wet_lab_label IN "
            "('confirmed_aop','confirmed_non_aop','unknown')",
            name="ck_bookmarks_wet_lab_label",
        ),
    )

    op.create_table(
        "prediction_items",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("run_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("seq_index", sa.Integer(), nullable=False),
        sa.Column("sequence", sa.Text(), nullable=False),
        sa.Column("length", sa.Integer(), nullable=False),
        sa.Column(
            "probability", postgresql.DOUBLE_PRECISION(), nullable=False
        ),
        sa.Column("prediction", sa.SmallInteger(), nullable=False),
        sa.Column("is_aop", sa.Boolean(), nullable=False),
        sa.Column("confidence", sa.Text(), nullable=False),
        sa.Column("is_out_of_domain", sa.Boolean(), nullable=False),
        sa.Column("known_dataset_hit", sa.Text(), nullable=True),
        sa.Column("descriptors", postgresql.JSONB(), nullable=True),
        sa.Column(
            "created_at",
            postgresql.TIMESTAMP(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["prediction_runs.id"],
            name="fk_prediction_items_run_id_prediction_runs",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("run_id", "seq_index", name="uq_prediction_items_run_seq"),
        sa.CheckConstraint("seq_index >= 0", name="ck_prediction_items_seq_index"),
        sa.CheckConstraint("length >= 1", name="ck_prediction_items_length"),
        sa.CheckConstraint(
            "probability >= 0 AND probability <= 1",
            name="ck_prediction_items_probability",
        ),
        sa.CheckConstraint(
            "prediction IN (0,1)", name="ck_prediction_items_prediction"
        ),
        sa.CheckConstraint(
            "confidence IN ('low','medium','high')",
            name="ck_prediction_items_confidence",
        ),
    )

    op.execute(
        "CREATE INDEX ix_prediction_runs_user_created_at "
        "ON prediction_runs (user_id, created_at DESC)"
    )
    op.execute(
        "CREATE INDEX ix_bookmarks_user_created_at "
        "ON bookmarks (user_id, created_at DESC)"
    )
    op.execute(
        "CREATE INDEX ix_prediction_items_run_aop_prob "
        "ON prediction_items (run_id, is_aop, probability DESC)"
    )

    # Supabase-only FK hardening: skipped when auth.users is absent (local PG).
    op.execute(
        """
        DO $$
        BEGIN
            IF to_regclass('auth.users') IS NOT NULL THEN
                ALTER TABLE prediction_runs
                    ADD CONSTRAINT fk_prediction_runs_user_id_auth_users
                    FOREIGN KEY (user_id) REFERENCES auth.users(id)
                    ON DELETE CASCADE;
                ALTER TABLE bookmarks
                    ADD CONSTRAINT fk_bookmarks_user_id_auth_users
                    FOREIGN KEY (user_id) REFERENCES auth.users(id)
                    ON DELETE CASCADE;
            END IF;
        END
        $$;
        """
    )

    # Supabase-only RLS: enabled only when auth.uid() exists. On plain local
    # Postgres the policies are intentionally skipped (application-side
    # user_id filters remain the guard).
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (
                SELECT 1
                FROM pg_proc p
                JOIN pg_namespace n ON n.oid = p.pronamespace
                WHERE n.nspname = 'auth' AND p.proname = 'uid'
            ) THEN
                ALTER TABLE prediction_runs ENABLE ROW LEVEL SECURITY;
                DROP POLICY IF EXISTS prediction_runs_select_own ON prediction_runs;
                CREATE POLICY prediction_runs_select_own ON prediction_runs
                    FOR SELECT USING (user_id = auth.uid());
                DROP POLICY IF EXISTS prediction_runs_insert_own ON prediction_runs;
                CREATE POLICY prediction_runs_insert_own ON prediction_runs
                    FOR INSERT WITH CHECK (user_id = auth.uid());
                DROP POLICY IF EXISTS prediction_runs_update_own ON prediction_runs;
                CREATE POLICY prediction_runs_update_own ON prediction_runs
                    FOR UPDATE USING (user_id = auth.uid())
                    WITH CHECK (user_id = auth.uid());
                DROP POLICY IF EXISTS prediction_runs_delete_own ON prediction_runs;
                CREATE POLICY prediction_runs_delete_own ON prediction_runs
                    FOR DELETE USING (user_id = auth.uid());

                ALTER TABLE bookmarks ENABLE ROW LEVEL SECURITY;
                DROP POLICY IF EXISTS bookmarks_select_own ON bookmarks;
                CREATE POLICY bookmarks_select_own ON bookmarks
                    FOR SELECT USING (user_id = auth.uid());
                DROP POLICY IF EXISTS bookmarks_insert_own ON bookmarks;
                CREATE POLICY bookmarks_insert_own ON bookmarks
                    FOR INSERT WITH CHECK (user_id = auth.uid());
                DROP POLICY IF EXISTS bookmarks_update_own ON bookmarks;
                CREATE POLICY bookmarks_update_own ON bookmarks
                    FOR UPDATE USING (user_id = auth.uid())
                    WITH CHECK (user_id = auth.uid());
                DROP POLICY IF EXISTS bookmarks_delete_own ON bookmarks;
                CREATE POLICY bookmarks_delete_own ON bookmarks
                    FOR DELETE USING (user_id = auth.uid());

                ALTER TABLE prediction_items ENABLE ROW LEVEL SECURITY;
                DROP POLICY IF EXISTS prediction_items_select_own ON prediction_items;
                CREATE POLICY prediction_items_select_own ON prediction_items
                    FOR SELECT USING (EXISTS (
                        SELECT 1 FROM prediction_runs r
                        WHERE r.id = prediction_items.run_id
                          AND r.user_id = auth.uid()
                    ));
                DROP POLICY IF EXISTS prediction_items_insert_own ON prediction_items;
                CREATE POLICY prediction_items_insert_own ON prediction_items
                    FOR INSERT WITH CHECK (EXISTS (
                        SELECT 1 FROM prediction_runs r
                        WHERE r.id = prediction_items.run_id
                          AND r.user_id = auth.uid()
                    ));
                DROP POLICY IF EXISTS prediction_items_update_own ON prediction_items;
                CREATE POLICY prediction_items_update_own ON prediction_items
                    FOR UPDATE USING (EXISTS (
                        SELECT 1 FROM prediction_runs r
                        WHERE r.id = prediction_items.run_id
                          AND r.user_id = auth.uid()
                    )) WITH CHECK (EXISTS (
                        SELECT 1 FROM prediction_runs r
                        WHERE r.id = prediction_items.run_id
                          AND r.user_id = auth.uid()
                    ));
                DROP POLICY IF EXISTS prediction_items_delete_own ON prediction_items;
                CREATE POLICY prediction_items_delete_own ON prediction_items
                    FOR DELETE USING (EXISTS (
                        SELECT 1 FROM prediction_runs r
                        WHERE r.id = prediction_items.run_id
                          AND r.user_id = auth.uid()
                    ));
            END IF;
        END
        $$;
        """
    )


def downgrade() -> None:
    policy_specs = (
        ("prediction_runs", "prediction_runs"),
        ("bookmarks", "bookmarks"),
        ("prediction_items", "prediction_items"),
    )
    for table, prefix in policy_specs:
        for action in ("select", "insert", "update", "delete"):
            op.execute(
                f"DROP POLICY IF EXISTS {prefix}_{action}_own ON {table}"
            )
    for table in ("prediction_items", "prediction_runs", "bookmarks"):
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
    op.drop_table("prediction_items")
    op.drop_table("prediction_runs")
    op.drop_table("bookmarks")
