"""glass-box trace persistence

Adds:
- `runs.trace_json` — the ordered glass-box pipeline events (retrieve/decompose/
  route/rerank) captured for a run, so the Experiments UI can show exactly what a
  system did without re-executing (and re-billing) the query. Populated only on
  `run-experiment --trace` runs; NULL for every plain run, so the controlled
  comparison and historical rows are unaffected.

Idempotent (`IF NOT EXISTS`): the column was first added by a manual ALTER during
development before this migration existed, so `alembic upgrade head` must be safe
whether the physical column is already present (that DB) or absent (a fresh DB).

Revision ID: 0005_run_trace_json
Revises: 0004_ceiling_and_failure
Create Date: 2026-07-09

"""
from alembic import op


revision = "0005_run_trace_json"
down_revision = "0004_ceiling_and_failure"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE runs ADD COLUMN IF NOT EXISTS trace_json JSONB")


def downgrade() -> None:
    op.execute("ALTER TABLE runs DROP COLUMN IF EXISTS trace_json")
