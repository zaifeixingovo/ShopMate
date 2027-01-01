from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sqlalchemy import delete, desc, select, text
from sqlalchemy.orm import Session, selectinload

from .config import cors_origins, model_config
from .database import SessionLocal, engine, get_session
from .models import (
    ChatMessage,
    DemoProduct,
    DemoRefundRequest,
    KnowledgeEntry,
    ReviewQuestion,
    SupportSession,
)
from .rag import rag_store
from .schemas import (
    AgentMessageCreate,
    KnowledgeCreate,
    KnowledgeRead,
    MessageCreate,
    MessageRead,
    ProductRead,
    ReviewRead,
    ReviewResolve,
    SessionCreate,
    SessionRead,
)
from .seed import initialize_database
from .workflow import _manage_context, execute_support_turn

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("shopmate.api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_database()
    try:
        with SessionLocal() as session:
            entries = list(
                session.scalars(select(KnowledgeEntry).where(KnowledgeEntry.enabled.is_(True)))
            )
            rag_store.synchronize(entries)
    except Exception:
        logger.warning(
            "Local semantic index could not be initialized; lexical retrieval remains available",
            exc_info=True,
        )
    yield


app = FastAPI(
    title="ShopMate Support API",
    description="Evidence-grounded e-commerce customer support agent",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
)


def _session_read(
    session: SupportSession, open_review_sessions: set[str] | None = None
) -> SessionRead:
    latest = session.messages[-1] if session.messages else None
    needs_attention = bool(
        latest
        and latest.role == "assistant"
        and (
            latest.metadata_json.get("awaiting_order_number")
            or session.id in (open_review_sessions or set())
        )
    )
    return SessionRead(
        id=session.id,
        title=session.title,
        customer_id=session.customer_id,
        created_at=session.created_at,
        updated_at=session.updated_at,
        last_message=latest.content if latest else None,
        needs_attention=needs_attention,
    )


@app.get("/health")
def health() -> dict[str, str]:
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return {"status": "ok", "database": "ok"}
    except Exception:
        logger.exception("Health check failed")
        raise HTTPException(status_code=503, detail="Database is unavailable")


@app.get("/api/config")
def public_config() -> dict[str, Any]:
    config = model_config()
    return {
        "model_enabled": config is not None,
        "model": config["model"] if config else "规则/检索演示模式",
        "provider": "DeepSeek" if config else "local-demo",
    }


@app.get("/api/sessions", response_model=list[SessionRead])
def list_sessions(
    needs_attention: bool | None = Query(default=None),
    session: Session = Depends(get_session),
) -> list[SessionRead]:
    rows = session.scalars(
        select(SupportSession)
        .options(selectinload(SupportSession.messages))
        .order_by(desc(SupportSession.updated_at))
    ).all()
    session_ids = [row.id for row in rows]
    open_review_sessions = (
        set(
            session.scalars(
                select(ReviewQuestion.session_id).where(
                    ReviewQuestion.status == "open",
                    ReviewQuestion.session_id.in_(session_ids),
                )
            ).all()
        )
        if session_ids
        else set()
    )
    items = [_session_read(row, open_review_sessions) for row in rows]
    if needs_attention is not None:
        items = [item for item in items if item.needs_attention is needs_attention]
    return items


@app.post("/api/sessions", response_model=SessionRead, status_code=status.HTTP_201_CREATED)
def create_session(payload: SessionCreate, session: Session = Depends(get_session)) -> SessionRead:
    row = SupportSession(id=str(uuid.uuid4()), customer_id=payload.customer_id)
    session.add(row)
    session.commit()
    session.refresh(row)
    return _session_read(row)


@app.delete("/api/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(session_id: str, session: Session = Depends(get_session)) -> Response:
    row = session.get(SupportSession, session_id)
    if not row:
        raise HTTPException(status_code=404, detail="会话不存在")
    session.execute(delete(ReviewQuestion).where(ReviewQuestion.session_id == session_id))
    session.delete(row)
    session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/api/sessions/{session_id}/messages", response_model=list[MessageRead])
def list_messages(session_id: str, session: Session = Depends(get_session)) -> list[ChatMessage]:
    if not session.get(SupportSession, session_id):
        raise HTTPException(status_code=404, detail="会话不存在")
    return list(
        session.scalars(
            select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.id)
        )
    )


@app.post(
    "/api/sessions/{session_id}/agent-messages",
    response_model=MessageRead,
    status_code=status.HTTP_201_CREATED,
)
def send_agent_message(
    session_id: str,
    payload: AgentMessageCreate,
    session: Session = Depends(get_session),
) -> ChatMessage:
    conversation = session.get(SupportSession, session_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="会话不存在")

    content = payload.content.strip()
    if not content:
        raise HTTPException(status_code=422, detail="人工回复不能为空")

    messages = list(
        session.scalars(
            select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.id)
        )
    )
    handoff_indices = [
        index
        for index, message in enumerate(messages)
        if message.role == "assistant" and message.metadata_json.get("handoff")
    ]
    last_handoff_index = handoff_indices[-1] if handoff_indices else -1
    last_agent_index = next(
        (index for index in range(len(messages) - 1, -1, -1) if messages[index].role == "agent"),
        -1,
    )
    if last_handoff_index < 0 or last_agent_index > last_handoff_index:
        raise HTTPException(status_code=409, detail="当前会话没有等待人工回复的转接")

    handoff_message = messages[last_handoff_index]
    reply = ChatMessage(
        session_id=session_id,
        role="agent",
        content=content,
        intent="human_reply",
        sources=[],
        metadata_json={
            "human_agent": True,
            "responds_to_handoff_message_id": handoff_message.id,
        },
    )
    session.add(reply)

    review_question = session.scalars(
        select(ReviewQuestion)
        .where(ReviewQuestion.session_id == session_id, ReviewQuestion.status == "open")
        .order_by(desc(ReviewQuestion.created_at))
    ).first()
    if review_question:
        review_question.status = "answered"
        review_question.resolution = content

    conversation.updated_at = datetime.now(timezone.utc)
    session.commit()
    session.refresh(reply)
    return reply


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/sessions/{session_id}/messages/stream")
async def send_message(
    session_id: str,
    payload: MessageCreate,
    session: Session = Depends(get_session),
) -> StreamingResponse:
    conversation = session.get(SupportSession, session_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="会话不存在")
    customer_id = conversation.customer_id
    question = payload.content.strip()
    if not question:
        raise HTTPException(status_code=422, detail="消息不能为空")
    last_summary_message_id = conversation.context_summary_through_message_id or 0
    history = (
        [{"role": "summary", "content": conversation.context_summary}]
        if conversation.context_summary
        else []
    )
    new_context_messages = list(
        session.scalars(
            select(ChatMessage)
            .where(
                ChatMessage.session_id == session_id,
                ChatMessage.id > last_summary_message_id,
            )
            .order_by(ChatMessage.id.desc())
            .limit(40)
        )
    )
    history.extend(
        {
            "id": item.id,
            "role": item.role,
            "content": item.content,
            "metadata_json": item.metadata_json,
        }
        for item in reversed(new_context_messages)
    )
    user_message = ChatMessage(session_id=session_id, role="user", content=question)
    session.add(user_message)
    if conversation.title == "新对话":
        conversation.title = question[:64]
    conversation.updated_at = datetime.now(timezone.utc)
    session.commit()
    session.close()

    trace_id = uuid.uuid4().hex
    loop = asyncio.get_running_loop()
    events: asyncio.Queue[tuple[str, dict]] = asyncio.Queue()

    def publish(event: str, data: dict) -> None:
        try:
            loop.call_soon_threadsafe(events.put_nowait, (event, data))
        except RuntimeError:
            logger.info(
                "SSE client disconnected trace_id=%s; worker continues to persist", trace_id
            )

    def run_agent_turn() -> None:
        result: dict
        try:
            with SessionLocal() as agent_session:
                result = execute_support_turn(
                    agent_session,
                    question,
                    history,
                    customer_id=customer_id,
                    on_token=lambda value: publish("delta", {"text": value}),
                    trace_id=trace_id,
                    session_id=session_id,
                )
                assistant_message = ChatMessage(
                    session_id=session_id,
                    role="assistant",
                    content=result["answer"],
                    intent=result["intent"],
                    sources=result["sources"],
                    metadata_json={
                        "handoff": result["handoff"],
                        "handoff_reason": result["handoff_reason"],
                        "agent_name": result.get("agent_name", "fallback_agent"),
                        "review_created": result.get("review_created", False),
                        "awaiting_order_number": result["awaiting_order_number"],
                        "awaiting_intent": result["awaiting_intent"],
                        "trace_id": trace_id,
                        "tool_calls": result.get("tool_calls", []),
                    },
                )
                agent_session.add(assistant_message)
                support_session = agent_session.get(SupportSession, session_id)
                if support_session:
                    support_session.updated_at = datetime.now(timezone.utc)
                if result["handoff"] and not result.get("review_created"):
                    agent_session.add(
                        ReviewQuestion(
                            session_id=session_id,
                            question=question,
                            intent=result["intent"],
                            reason=result["handoff_reason"] or "需要人工复核",
                        )
                    )
                stored_message_id = assistant_message.id
                if support_session:
                    context_items = [
                        *history,
                        {
                            "id": user_message.id,
                            "role": "user",
                            "content": question,
                            "metadata_json": {},
                        },
                        {
                            "id": assistant_message.id,
                            "role": "assistant",
                            "content": assistant_message.content,
                            "metadata_json": assistant_message.metadata_json,
                        },
                    ]
                    compacted = _manage_context(context_items)
                    summary = next(
                        (item for item in compacted if item.get("role") == "summary"), None
                    )
                    if summary:
                        compacted_raw_count = max(
                            0,
                            len([item for item in context_items if item.get("role") != "summary"])
                            - 8,
                        )
                        if compacted_raw_count:
                            raw_context = [
                                item for item in context_items if item.get("role") != "summary"
                            ]
                            support_session.context_summary = summary["content"]
                            support_session.context_summary_through_message_id = raw_context[
                                compacted_raw_count - 1
                            ].get("id", last_summary_message_id)
                persisted = {
                    **result,
                    "message_id": stored_message_id,
                    "created_at": datetime.now(timezone.utc),
                }
                agent_session.commit()
                if persisted["message_id"] is None:
                    persisted["message_id"] = assistant_message.id
            result = persisted
        except Exception:
            logger.exception("Agent turn failed trace_id=%s", trace_id)
            result = {
                "intent": "unknown",
                "agent_name": "fallback_agent",
                "answer": "客服服务暂时遇到问题，请稍后重试或联系人工客服。",
                "sources": [],
                "confidence": 0.0,
                "handoff": True,
                "handoff_reason": "Agent 工作流异常",
                "awaiting_order_number": False,
                "awaiting_intent": None,
            }
            with SessionLocal() as agent_session:
                assistant_message = ChatMessage(
                    session_id=session_id,
                    role="assistant",
                    content=result["answer"],
                    intent=result["intent"],
                    sources=[],
                    metadata_json={
                        "handoff": True,
                        "handoff_reason": result["handoff_reason"],
                        "agent_name": result["agent_name"],
                        "trace_id": trace_id,
                    },
                )
                agent_session.add(assistant_message)
                agent_session.add(
                    ReviewQuestion(
                        session_id=session_id,
                        question=question,
                        intent=result["intent"],
                        reason=result["handoff_reason"],
                    )
                )
                support_session = agent_session.get(SupportSession, session_id)
                if support_session:
                    support_session.updated_at = datetime.now(timezone.utc)
                agent_session.commit()
                result["message_id"] = assistant_message.id

        logger.info(
            "support_turn trace_id=%s session_id=%s intent=%s source_count=%d handoff=%s",
            trace_id,
            session_id,
            result["intent"],
            len(result["sources"]),
            result["handoff"],
        )
        publish("sources", {"items": result["sources"]})
        publish(
            "done",
            {
                "message_id": result["message_id"],
                "intent": result["intent"],
                "agent_name": result.get("agent_name", "fallback_agent"),
                "handoff": result["handoff"],
                "awaiting_order_number": result["awaiting_order_number"],
                "awaiting_intent": result["awaiting_intent"],
                "confidence": result["confidence"],
                "trace_id": trace_id,
                "tool_calls": result.get("tool_calls", []),
            },
        )

    async def stream():
        yield _sse("meta", {"trace_id": trace_id, "status": "started"})
        publish("status", {"stage": "正在识别问题并选择处理流程"})
        worker = asyncio.create_task(asyncio.to_thread(run_agent_turn))
        while not worker.done() or not events.empty():
            try:
                event, data = await asyncio.wait_for(events.get(), timeout=12)
                yield _sse(event, data)
            except TimeoutError:
                if not worker.done():
                    yield ": keep-alive\n\n"
        try:
            await worker
        except Exception:
            logger.exception("Agent worker task escaped error handling trace_id=%s", trace_id)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/knowledge", response_model=list[KnowledgeRead])
def list_knowledge(
    include_disabled: bool = False,
    session: Session = Depends(get_session),
) -> list[KnowledgeEntry]:
    query = select(KnowledgeEntry).order_by(KnowledgeEntry.category, KnowledgeEntry.title)
    if not include_disabled:
        query = query.where(KnowledgeEntry.enabled.is_(True))
    return list(session.scalars(query))


@app.get("/api/rag/status")
def rag_status() -> dict[str, Any]:
    return rag_store.status()


@app.get("/api/catalog/products", response_model=list[ProductRead])
def list_catalog_products(session: Session = Depends(get_session)) -> list[DemoProduct]:
    query = (
        select(DemoProduct)
        .where(DemoProduct.enabled.is_(True))
        .order_by(DemoProduct.category, DemoProduct.name)
    )
    return list(session.scalars(query))


@app.post("/api/knowledge", response_model=KnowledgeRead, status_code=status.HTTP_201_CREATED)
def create_knowledge(
    payload: KnowledgeCreate, session: Session = Depends(get_session)
) -> KnowledgeEntry:
    row = KnowledgeEntry(**payload.model_dump())
    session.add(row)
    session.commit()
    session.refresh(row)
    rag_store.invalidate()
    return row


@app.patch("/api/knowledge/{entry_id}", response_model=KnowledgeRead)
def update_knowledge(
    entry_id: int,
    payload: KnowledgeCreate,
    session: Session = Depends(get_session),
) -> KnowledgeEntry:
    row = session.get(KnowledgeEntry, entry_id)
    if not row:
        raise HTTPException(status_code=404, detail="知识条目不存在")
    for key, value in payload.model_dump().items():
        setattr(row, key, value)
    session.commit()
    session.refresh(row)
    rag_store.invalidate()
    return row


@app.delete("/api/knowledge/{entry_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_knowledge(entry_id: int, session: Session = Depends(get_session)) -> Response:
    row = session.get(KnowledgeEntry, entry_id)
    if not row:
        raise HTTPException(status_code=404, detail="知识条目不存在")
    session.delete(row)
    session.commit()
    rag_store.invalidate()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/api/review-questions", response_model=list[ReviewRead])
def list_review_questions(
    include_resolved: bool = False,
    session: Session = Depends(get_session),
) -> list[ReviewQuestion]:
    query = select(ReviewQuestion).order_by(desc(ReviewQuestion.created_at))
    if not include_resolved:
        query = query.where(ReviewQuestion.status == "open")
    return list(session.scalars(query))


@app.post("/api/review-questions/{question_id}/resolve", response_model=ReviewRead)
def resolve_review_question(
    question_id: int,
    payload: ReviewResolve,
    session: Session = Depends(get_session),
) -> ReviewQuestion:
    row = session.get(ReviewQuestion, question_id)
    if not row:
        raise HTTPException(status_code=404, detail="待复核问题不存在")
    session.add(
        KnowledgeEntry(
            title=payload.title,
            category=payload.category,
            content=payload.answer,
            keywords=payload.keywords,
            enabled=True,
        )
    )
    row.status = "resolved"
    row.resolution = payload.answer
    session.commit()
    session.refresh(row)
    rag_store.invalidate()
    return row


@app.get("/api/demo/orders")
def list_demo_orders(
    customer_id: str = Query(default="demo-customer", min_length=1, max_length=80),
) -> list[dict]:
    from .database import SessionLocal
    from .models import DemoOrder

    with SessionLocal() as session:
        orders = session.scalars(
            select(DemoOrder)
            .where(DemoOrder.customer_id == customer_id)
            .order_by(desc(DemoOrder.placed_at))
        ).all()
        return [
            {
                "id": order.id,
                "customer_id": order.customer_id,
                "item_name": order.item_name,
                "product_sku": order.product_sku,
                "color": order.color,
                "size": order.size,
                "quantity": order.quantity,
                "status": order.status,
                "amount": order.amount,
                "tracking_number": order.tracking_number,
                "tracking_events": order.tracking_events or [],
            }
            for order in orders
        ]


@app.get("/api/demo/refunds")
def list_demo_refunds(
    customer_id: str = Query(default="demo-customer", min_length=1, max_length=80),
    session: Session = Depends(get_session),
) -> list[dict]:
    records = session.scalars(
        select(DemoRefundRequest)
        .where(DemoRefundRequest.customer_id == customer_id)
        .order_by(desc(DemoRefundRequest.created_at))
    ).all()
    return [
        {
            "id": record.id,
            "order_id": record.order_id,
            "customer_id": record.customer_id,
            "amount": record.amount,
            "reason": record.reason,
            "status": record.status,
            "real_payment_changed": record.real_payment_changed,
            "created_at": record.created_at,
            "demo_only": True,
        }
        for record in records
    ]
