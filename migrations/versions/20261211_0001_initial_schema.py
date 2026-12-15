"""Create initial customer support schema.

Revision ID: 20261211_0001
Revises:
Create Date: 2026-12-11
"""
from __future__ import annotations

from typing import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "20261211_0001"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "support_sessions",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("title", sa.String(length=160), nullable=False),
        sa.Column("customer_id", sa.String(length=80), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "chat_messages",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("session_id", sa.String(length=36), sa.ForeignKey("support_sessions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("intent", sa.String(length=48), nullable=True),
        sa.Column("sources", sa.JSON(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_chat_messages_session_id", "chat_messages", ["session_id"])
    op.create_table(
        "knowledge_entries",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("title", sa.String(length=180), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("keywords", sa.JSON(), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    for column in ("title", "category", "enabled"):
        op.create_index(f"ix_knowledge_entries_{column}", "knowledge_entries", [column])
    op.create_table(
        "review_questions",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("session_id", sa.String(length=36), nullable=True),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("intent", sa.String(length=48), nullable=False),
        sa.Column("reason", sa.String(length=240), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("resolution", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    for column in ("session_id", "status"):
        op.create_index(f"ix_review_questions_{column}", "review_questions", [column])
    op.create_table(
        "demo_orders",
        sa.Column("id", sa.String(length=48), primary_key=True),
        sa.Column("customer_id", sa.String(length=80), nullable=False),
        sa.Column("item_name", sa.String(length=180), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("amount", sa.Float(), nullable=False),
        sa.Column("tracking_number", sa.String(length=80), nullable=True),
        sa.Column("placed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("delivered_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_demo_orders_customer_id", "demo_orders", ["customer_id"])
    op.create_index("ix_demo_orders_status", "demo_orders", ["status"])


def downgrade() -> None:
    op.drop_index("ix_demo_orders_status", table_name="demo_orders")
    op.drop_index("ix_demo_orders_customer_id", table_name="demo_orders")
    op.drop_table("demo_orders")
    op.drop_index("ix_review_questions_status", table_name="review_questions")
    op.drop_index("ix_review_questions_session_id", table_name="review_questions")
    op.drop_table("review_questions")
    op.drop_index("ix_knowledge_entries_enabled", table_name="knowledge_entries")
    op.drop_index("ix_knowledge_entries_category", table_name="knowledge_entries")
    op.drop_index("ix_knowledge_entries_title", table_name="knowledge_entries")
    op.drop_table("knowledge_entries")
    op.drop_index("ix_chat_messages_session_id", table_name="chat_messages")
    op.drop_table("chat_messages")
    op.drop_table("support_sessions")
