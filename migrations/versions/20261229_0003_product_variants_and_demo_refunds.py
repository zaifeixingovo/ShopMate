"""Add product variants and simulated refund records.

Revision ID: 20261229_0003
Revises: 20261216_0002
Create Date: 2026-12-29
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261229_0003"
down_revision: str | Sequence[str] | None = "20261216_0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "demo_products",
        sa.Column("variants", sa.JSON(), nullable=False, server_default=sa.text("'[]'")),
    )
    op.create_table(
        "demo_refund_requests",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("order_id", sa.String(length=48), nullable=False),
        sa.Column("customer_id", sa.String(length=80), nullable=False),
        sa.Column("amount", sa.Numeric(10, 2), nullable=False),
        sa.Column("reason", sa.String(length=320), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("real_payment_changed", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["order_id"], ["demo_orders.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("order_id", name="uq_demo_refund_order"),
    )
    op.create_index("ix_demo_refund_requests_order_id", "demo_refund_requests", ["order_id"])
    op.create_index("ix_demo_refund_requests_customer_id", "demo_refund_requests", ["customer_id"])


def downgrade() -> None:
    op.drop_index("ix_demo_refund_requests_customer_id", table_name="demo_refund_requests")
    op.drop_index("ix_demo_refund_requests_order_id", table_name="demo_refund_requests")
    op.drop_table("demo_refund_requests")
    op.drop_column("demo_products", "variants")
