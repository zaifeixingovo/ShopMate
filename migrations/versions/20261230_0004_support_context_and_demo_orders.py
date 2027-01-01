"""Persist bounded support context and richer demo-order facts.

Revision ID: 20261230_0004
Revises: 20261229_0003
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261230_0004"
down_revision: str | Sequence[str] | None = "20261229_0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        sa.text(
            "UPDATE demo_refund_requests SET status = 'application_recorded' "
            "WHERE status = 'simulated_success'"
        )
    )
    op.add_column("support_sessions", sa.Column("context_summary", sa.Text(), nullable=True))
    op.add_column(
        "support_sessions",
        sa.Column("context_summary_through_message_id", sa.Integer(), nullable=True),
    )
    op.add_column("demo_orders", sa.Column("product_sku", sa.String(length=32), nullable=True))
    op.add_column("demo_orders", sa.Column("color", sa.String(length=24), nullable=True))
    op.add_column("demo_orders", sa.Column("size", sa.String(length=16), nullable=True))
    op.add_column(
        "demo_orders",
        sa.Column("quantity", sa.Integer(), server_default="1", nullable=False),
    )
    op.add_column(
        "demo_orders",
        sa.Column("tracking_events", sa.JSON(), server_default=sa.text("'[]'"), nullable=False),
    )
    op.create_index("ix_demo_orders_product_sku", "demo_orders", ["product_sku"])


def downgrade() -> None:
    op.drop_index("ix_demo_orders_product_sku", table_name="demo_orders")
    op.drop_column("demo_orders", "tracking_events")
    op.drop_column("demo_orders", "quantity")
    op.drop_column("demo_orders", "size")
    op.drop_column("demo_orders", "color")
    op.drop_column("demo_orders", "product_sku")
    op.drop_column("support_sessions", "context_summary_through_message_id")
    op.drop_column("support_sessions", "context_summary")
