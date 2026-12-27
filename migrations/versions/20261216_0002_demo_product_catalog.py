"""Add a seeded demo clothing catalog.

Revision ID: 20261216_0002
Revises: 20261211_0001
Create Date: 2026-12-26
"""
from __future__ import annotations

from typing import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "20261216_0002"
down_revision: str | Sequence[str] | None = "20261211_0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "demo_products",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("sku", sa.String(length=32), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("category", sa.String(length=48), nullable=False),
        sa.Column("description", sa.String(length=320), nullable=False),
        sa.Column("price", sa.Numeric(10, 2), nullable=False),
        sa.Column("stock", sa.Integer(), nullable=False),
        sa.Column("keywords", sa.JSON(), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_demo_products_sku", "demo_products", ["sku"], unique=True)
    op.create_index("ix_demo_products_name", "demo_products", ["name"])
    op.create_index("ix_demo_products_category", "demo_products", ["category"])
    op.create_index("ix_demo_products_enabled", "demo_products", ["enabled"])


def downgrade() -> None:
    op.drop_index("ix_demo_products_enabled", table_name="demo_products")
    op.drop_index("ix_demo_products_category", table_name="demo_products")
    op.drop_index("ix_demo_products_name", table_name="demo_products")
    op.drop_index("ix_demo_products_sku", table_name="demo_products")
    op.drop_table("demo_products")
