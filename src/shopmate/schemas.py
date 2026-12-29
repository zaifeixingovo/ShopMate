from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field


class SessionCreate(BaseModel):
    customer_id: str = Field(default="demo-customer", min_length=1, max_length=80)


class SessionRead(BaseModel):
    id: str
    title: str
    customer_id: str
    created_at: datetime
    updated_at: datetime
    last_message: str | None = None
    needs_attention: bool = False


class MessageCreate(BaseModel):
    content: str = Field(min_length=1, max_length=2000)


class AgentMessageCreate(BaseModel):
    content: str = Field(min_length=1, max_length=2000)


class MessageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    role: str
    content: str
    intent: str | None
    sources: list[dict]
    metadata_json: dict
    created_at: datetime


class KnowledgeCreate(BaseModel):
    title: str = Field(min_length=2, max_length=180)
    category: str = Field(min_length=2, max_length=64)
    content: str = Field(min_length=10, max_length=6000)
    keywords: list[str] = Field(default_factory=list, max_length=30)
    enabled: bool = True


class KnowledgeRead(KnowledgeCreate):
    id: int
    updated_at: datetime


class ReviewRead(BaseModel):
    id: int
    session_id: str | None
    question: str
    intent: str
    reason: str
    status: str
    resolution: str | None
    created_at: datetime


class ReviewResolve(BaseModel):
    answer: str = Field(min_length=10, max_length=6000)
    title: str = Field(min_length=2, max_length=180)
    category: str = Field(min_length=2, max_length=64)
    keywords: list[str] = Field(default_factory=list, max_length=30)


class ProductRead(BaseModel):
    id: int
    sku: str
    name: str
    category: str
    description: str
    price: Decimal
    stock: int
    variants: list[dict] = Field(default_factory=list)
    keywords: list[str]
    enabled: bool
    updated_at: datetime
