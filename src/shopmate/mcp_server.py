from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from decimal import Decimal

from mcp.server.fastmcp import FastMCP
from sqlalchemy import select

from .database import SessionLocal
from .models import (
    DemoOrder,
    DemoProduct,
    DemoRefundRequest,
    KnowledgeEntry,
    ReviewQuestion,
    SupportSession,
)

mcp = FastMCP("ShopMate demo store tools")


def _json(value: dict | list) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _normalized(value: str) -> str:
    return re.sub(r"[\s，。！？!?、,.：:]+", "", value).casefold()


def _delivery_days(order: DemoOrder) -> int | None:
    if not order.delivered_at:
        return None
    delivered_at = order.delivered_at
    if delivered_at.tzinfo is None:
        delivered_at = delivered_at.replace(tzinfo=timezone.utc)
    return max(0, (datetime.now(timezone.utc) - delivered_at).days)


def _order_dict(order: DemoOrder) -> dict:
    return {
        "found": True,
        "order_id": order.id,
        "customer_id": order.customer_id,
        "item_name": order.item_name,
        "status": order.status,
        "amount": float(order.amount),
        "tracking_number": order.tracking_number,
        "placed_at": order.placed_at.isoformat() if order.placed_at else None,
        "delivered_at": order.delivered_at.isoformat() if order.delivered_at else None,
        "demo_record": True,
    }


@mcp.tool()
def search_products(query: str = "", size: str = "", color: str = "", limit: int = 24) -> str:
    """Search the local demo clothing catalog and optionally filter a size/color variant."""
    normalized_query = _normalized(query)
    with SessionLocal() as session:
        products = list(
            session.scalars(
                select(DemoProduct)
                .where(DemoProduct.enabled.is_(True))
                .order_by(DemoProduct.category, DemoProduct.name)
            )
        )
        exact_name_matches = [
            product
            for product in products
            if normalized_query and _normalized(product.name) in normalized_query
        ]
        if exact_name_matches:
            products = exact_name_matches
        matches = []
        for product in products:
            searchable = _normalized(" ".join([product.name, product.category, *(product.keywords or [])]))
            if normalized_query and not any(
                token and token in searchable
                for token in re.findall(r"[\u3400-\u9fff]{2,}|[a-z0-9]+", query.casefold())
            ) and not any(keyword and _normalized(keyword) in normalized_query for keyword in product.keywords or []):
                continue
            variants = list(product.variants or [])
            if size:
                variants = [variant for variant in variants if _normalized(variant.get("size", "")) == _normalized(size)]
            if color:
                variants = [variant for variant in variants if _normalized(variant.get("color", "")) == _normalized(color)]
            matches.append(
                {
                    "id": product.id,
                    "sku": product.sku,
                    "name": product.name,
                    "category": product.category,
                    "description": product.description,
                    "price": str(product.price),
                    "stock": product.stock,
                    "variants": variants,
                    "keywords": product.keywords or [],
                }
            )
        return _json({"products": matches[: max(1, min(limit, 50))], "total": len(matches), "demo_data": True})


@mcp.tool()
def get_variant_stock(variant_sku: str) -> str:
    """Look up exact inventory for one product SKU, color, and size combination."""
    with SessionLocal() as session:
        products = session.scalars(select(DemoProduct).where(DemoProduct.enabled.is_(True))).all()
        for product in products:
            for variant in product.variants or []:
                if variant.get("sku", "").casefold() == variant_sku.casefold():
                    return _json({"product": product.name, "price": str(product.price), **variant, "demo_data": True})
    return _json({"found": False, "variant_sku": variant_sku, "demo_data": True})


@mcp.tool()
def get_order(order_id: str, customer_id: str = "demo-customer") -> str:
    """Read a demo order scoped to the supplied customer ID."""
    with SessionLocal() as session:
        order = session.scalar(
            select(DemoOrder).where(DemoOrder.id == order_id, DemoOrder.customer_id == customer_id)
        )
        return _json(_order_dict(order) if order else {"found": False, "demo_record": True})


@mcp.tool()
def get_recent_order(customer_id: str = "demo-customer") -> str:
    """Read the most recently placed demo order for a customer."""
    with SessionLocal() as session:
        order = session.scalar(
            select(DemoOrder)
            .where(DemoOrder.customer_id == customer_id)
            .order_by(DemoOrder.placed_at.desc())
            .limit(1)
        )
        return _json(_order_dict(order) if order else {"found": False, "demo_record": True})


@mcp.tool()
def search_customer_orders(
    customer_id: str = "demo-customer",
    item_hint: str = "",
    order_id: str = "",
    limit: int = 10,
) -> str:
    """Search a customer's demo orders by exact order ID or mentioned product name."""
    with SessionLocal() as session:
        orders = list(
            session.scalars(
                select(DemoOrder)
                .where(DemoOrder.customer_id == customer_id)
                .order_by(DemoOrder.placed_at.desc())
            )
        )
        if order_id:
            orders = [order for order in orders if order.id.casefold() == order_id.casefold()]
        elif item_hint:
            hint = _normalized(item_hint)
            products = session.scalars(
                select(DemoProduct).where(DemoProduct.enabled.is_(True))
            ).all()
            matched_product_names = {
                _normalized(product.name)
                for product in products
                if any(
                    alias and _normalized(alias) in hint
                    for alias in (product.name, product.category, *(product.keywords or []))
                )
            }
            if matched_product_names:
                orders = [
                    order
                    for order in orders
                    if any(name in _normalized(order.item_name) for name in matched_product_names)
                ]
            else:
                orders = [order for order in orders if hint in _normalized(order.item_name)]
        selected = orders[: max(1, min(limit, 20))]
        return _json(
            {
                "orders": [_order_dict(order) for order in selected],
                "total": len(orders),
                "item_hint": item_hint,
                "order_id_query": order_id,
                "demo_records": True,
            }
        )


@mcp.tool()
def search_policy_articles(query: str, limit: int = 8) -> str:
    """Search enabled store policy and service articles using local lexical matching."""
    terms = list(dict.fromkeys(re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", query.casefold())))
    with SessionLocal() as session:
        entries = list(
            session.scalars(select(KnowledgeEntry).where(KnowledgeEntry.enabled.is_(True)))
        )
        ranked = []
        for entry in entries:
            text = " ".join([entry.title, entry.category, entry.content, *(entry.keywords or [])]).casefold()
            score = sum(text.count(term) for term in terms if term)
            if score:
                ranked.append((score, entry))
        ranked.sort(key=lambda item: (item[0], item[1].id), reverse=True)
        return _json(
            {
                "articles": [
                    {
                        "id": entry.id,
                        "title": entry.title,
                        "category": entry.category,
                        "content": entry.content,
                        "keywords": entry.keywords or [],
                        "lexical_score": score,
                    }
                    for score, entry in ranked[: max(1, min(limit, 20))]
                ],
                "demo_data": True,
            }
        )


@mcp.tool()
def check_refund_eligibility(order_id: str, customer_id: str = "demo-customer") -> str:
    """Check the demo store's refund application rules without changing any records."""
    with SessionLocal() as session:
        order = session.scalar(
            select(DemoOrder).where(DemoOrder.id == order_id, DemoOrder.customer_id == customer_id)
        )
        if not order:
            return _json({"eligible": False, "reason": "演示订单不存在", "demo_record": True})
        days = _delivery_days(order)
        prior_request = session.scalar(
            select(DemoRefundRequest).where(DemoRefundRequest.order_id == order_id)
        )
        eligible = order.status == "delivered" and days is not None and days <= 7 and prior_request is None
        if prior_request:
            reason = "该演示订单已有退款模拟记录"
        elif order.status != "delivered":
            reason = "订单尚未显示为已送达"
        elif days is None:
            reason = "缺少送达时间，无法核验申请期限"
        elif days > 7:
            reason = "已超过演示规则中的签收后 7 天申请时间范围"
        else:
            reason = "符合演示规则中的申请条件，仍需人工审核"
        return _json(
            {
                "eligible": eligible,
                "reason": reason,
                "order_id": order.id,
                "item_name": order.item_name,
                "days_since_delivery": days,
                "amount": float(order.amount),
                "demo_record": True,
                "real_payment_changed": False,
            }
        )


@mcp.tool()
def simulate_refund(order_id: str, customer_id: str = "demo-customer", reason: str = "顾客申请退款") -> str:
    """Persist an idempotent demo refund success record; never contacts a payment provider."""
    with SessionLocal() as session:
        order = session.scalar(
            select(DemoOrder).where(DemoOrder.id == order_id, DemoOrder.customer_id == customer_id)
        )
        if not order:
            return _json({"success": False, "reason": "演示订单不存在", "demo_only": True})
        prior_request = session.scalar(
            select(DemoRefundRequest).where(DemoRefundRequest.order_id == order_id)
        )
        if prior_request:
            return _json(
                {
                    "success": True,
                    "refund_id": prior_request.id,
                    "status": prior_request.status,
                    "amount": str(prior_request.amount),
                    "demo_only": True,
                    "real_payment_changed": prior_request.real_payment_changed,
                    "message": "该订单已有退款模拟记录；未发生真实资金变动。",
                }
            )
        days = _delivery_days(order)
        if order.status != "delivered" or days is None or days > 7:
            return _json(
                {
                    "success": False,
                    "reason": "订单不符合当前演示退款申请条件，请转人工核实。",
                    "demo_only": True,
                    "real_payment_changed": False,
                }
            )
        request = DemoRefundRequest(
            id=f"RF-DEMO-{uuid.uuid4().hex[:10].upper()}",
            order_id=order.id,
            customer_id=customer_id,
            amount=Decimal(str(order.amount)),
            reason=reason[:320],
            status="simulated_success",
            real_payment_changed=False,
        )
        session.add(request)
        session.commit()
        return _json(
            {
                "success": True,
                "refund_id": request.id,
                "order_id": order.id,
                "amount": str(request.amount),
                "status": request.status,
                "demo_only": True,
                "real_payment_changed": False,
                "message": "退款模拟已成功写入演示记录；没有连接支付渠道，也没有发生真实资金变动。",
            }
        )


@mcp.tool()
def create_handoff_record(session_id: str, question: str, intent: str, reason: str) -> str:
    """Create or reuse one open human-review item for a support conversation."""
    with SessionLocal() as session:
        if not session.get(SupportSession, session_id):
            return _json({"created": False, "reason": "会话不存在", "demo_record": True})
        existing = session.scalar(
            select(ReviewQuestion).where(
                ReviewQuestion.session_id == session_id,
                ReviewQuestion.status == "open",
                ReviewQuestion.question == question,
            )
        )
        if existing:
            return _json({"created": True, "review_id": existing.id, "reused": True, "demo_record": True})
        record = ReviewQuestion(
            session_id=session_id,
            question=question[:2000],
            intent=intent[:48],
            reason=reason[:240],
        )
        session.add(record)
        session.commit()
        return _json({"created": True, "review_id": record.id, "reused": False, "demo_record": True})


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
