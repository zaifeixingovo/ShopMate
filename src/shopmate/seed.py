from __future__ import annotations

from datetime import timedelta

from sqlalchemy import select

from .database import SessionLocal, upgrade_schema
from .models import DemoOrder, KnowledgeEntry, utcnow

KNOWLEDGE = [
    {
        "title": "配送时效与运费",
        "category": "配送政策",
        "keywords": ["邮费", "快递费", "包邮", "发货", "物流"],
        "content": "订单实付满 99 元可享普通快递包邮；未满 99 元的普通订单收取 8 元运费。偏远地区可能产生额外费用，下单页结算金额为准。现货订单通常在付款后 1 个工作日内发出。",
    },
    {
        "title": "退货与退款规则",
        "category": "售后政策",
        "keywords": ["退款", "退货", "退换", "七天无理由", "售后"],
        "content": "商品签收后 7 天内可申请七天无理由退货，商品需保持完好且配件齐全。定制商品及已拆封的个人护理类商品不支持无理由退货。退款申请需要人工审核；本演示系统不会自动提交或承诺退款到账时间。",
    },
    {
        "title": "订单发票申请",
        "category": "发票服务",
        "keywords": ["发票", "开票", "电子票", "抬头"],
        "content": "订单完成后可在订单详情中申请电子普通发票。个人抬头填写姓名，企业抬头需填写公司名称和纳税人识别号。发票通常在申请审核通过后的 3 个工作日内发送至预留邮箱。",
    },
    {
        "title": "商品质量问题处理",
        "category": "售后政策",
        "keywords": ["质量", "损坏", "故障", "维修", "换货"],
        "content": "收到商品存在质量问题时，请保留商品、包装及问题照片，并联系人工客服登记。客服会根据商品类型安排换货、维修或退款审核；在核验前不要寄送到非官方地址。",
    },
    {
        "title": "修改收货地址",
        "category": "订单服务",
        "keywords": ["地址", "改地址", "收件人", "手机号"],
        "content": "订单尚未发货时，可联系人工客服尝试修改收货信息。订单进入发货或运输状态后通常无法更改地址，请联系承运方或人工客服核实。系统不会在未核验身份时直接改写订单信息。",
    },
    {
        "title": "商品保修范围",
        "category": "商品服务",
        "keywords": ["保修", "质保", "维修期", "保修多久"],
        "content": "不同商品的保修期限和范围以商品详情页及随箱保修卡为准。人为损坏、未经授权拆修及耗材通常不在免费保修范围内；需要核对具体商品时请提供订单号并联系人工客服。",
    },
]


def initialize_database() -> None:
    upgrade_schema()
    with SessionLocal() as session:
        existing_titles = set(session.scalars(select(KnowledgeEntry.title)).all())
        session.add_all(
            KnowledgeEntry(**item)
            for item in KNOWLEDGE
            if item["title"] not in existing_titles
        )
        now = utcnow()
        demo_orders = [
            DemoOrder(
                id="OD-240801",
                customer_id="demo-customer",
                item_name="无线降噪耳机",
                status="delivered",
                amount=399.0,
                tracking_number="SF-DEMO-801",
                placed_at=now - timedelta(days=5),
                delivered_at=now - timedelta(days=2),
            ),
            DemoOrder(
                id="OD-240802",
                customer_id="demo-customer",
                item_name="便携充电器",
                status="shipped",
                amount=129.0,
                tracking_number="YT-DEMO-802",
                placed_at=now - timedelta(days=1),
            ),
            DemoOrder(
                id="OD-240803",
                customer_id="demo-customer",
                item_name="Type-C 数据线",
                status="processing",
                amount=39.0,
                tracking_number=None,
                placed_at=now,
            ),
            DemoOrder(
                id="OD-240804",
                customer_id="demo-customer",
                item_name="蓝牙键盘",
                status="delivered",
                amount=219.0,
                tracking_number="SF-DEMO-804",
                placed_at=now - timedelta(days=16),
                delivered_at=now - timedelta(days=12),
            ),
        ]
        for order in demo_orders:
            if not session.get(DemoOrder, order.id):
                session.add(order)
        session.commit()
