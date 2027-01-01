import os
import sys
from types import ModuleType
from unittest.mock import patch

from langchain_core.messages import AIMessage

from shopmate.config import rag_config
from shopmate.database import SessionLocal
from shopmate.models import SupportSession
from shopmate.seed import initialize_database
from shopmate.workflow import (
    INTENT_TO_AGENT,
    IntentResult,
    _context_window,
    _langfuse_callback,
    _langfuse_client,
    _manage_context,
    _retrieval_query,
    execute_support_turn,
)


def test_policy_answer_returns_knowledge_citation(client):
    initialize_database()
    with SessionLocal() as session:
        result = execute_support_turn(session, "邮费是多少？", [])
    assert result["intent"] == "shipping_policy"
    assert result["agent_name"] == "store_qa_agent"
    assert result["sources"]
    assert "配送时效与运费" in result["answer"]
    assert not result["handoff"]


def test_express_shipping_fee_question_is_not_routed_to_order_tracking(client):
    initialize_database()
    with SessionLocal() as session:
        result = execute_support_turn(session, "普通快递运费是多少？", [])
    assert result["intent"] == "shipping_policy"
    assert any(source["title"] == "配送时效与运费" for source in result["sources"])
    assert "99 元" in result["answer"]


def test_unknown_low_risk_question_is_handed_off_when_evidence_is_missing(client):
    with SessionLocal() as session:
        result = execute_support_turn(session, "我的宠物能登机吗？", [])
    assert result["handoff"]
    assert result["sources"] == []
    assert "人工客服" in result["answer"]
    assert "证据" in result["handoff_reason"]


def test_rag_status_exposes_local_embedding_and_vector_store(client):
    response = client.get("/api/rag/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["provider"] == "ollama"
    assert payload["model"] == "bge-m3"
    assert payload["vector_store"] == "milvus"


def test_rag_config_targets_standalone_milvus(monkeypatch):
    monkeypatch.delenv("MILVUS_URI", raising=False)
    config = rag_config()
    assert config["milvus_uri"] == "http://127.0.0.1:19530"
    assert config["milvus_collection"] == "shopmate_knowledge"


def test_fine_intents_route_to_six_domain_agents():
    assert len(INTENT_TO_AGENT) == 10
    assert set(INTENT_TO_AGENT.values()) == {
        "other_agent",
        "store_qa_agent",
        "product_consult_agent",
        "order_query_agent",
        "after_sales_agent",
        "complaint_human_agent",
    }
    with SessionLocal() as session:
        invoice = execute_support_turn(session, "企业发票的抬头怎么填写？", [])
        refund = execute_support_turn(session, "七天无理由退货有什么条件？", [])
    assert invoice["intent"] == "invoice"
    assert refund["intent"] == "refund_policy"
    assert invoice["sources"]
    assert refund["sources"]


def test_fine_intent_expansion_adds_domain_terms_before_rag_retrieval():
    assert "七天无理由" in _retrieval_query("签收后还能寄回去吗", "refund_policy")
    assert "纳税人识别号" in _retrieval_query("企业发票抬头", "invoice")
    assert _retrieval_query("店铺里有没有客服电话", "knowledge") == "店铺里有没有客服电话"
    with SessionLocal() as session:
        result = execute_support_turn(session, "签收后发现不合适，还能把衣服寄回去吗", [])
    assert result["intent"] == "refund_policy"
    assert result["sources"]


def test_policy_react_agent_retrieves_evidence_before_composing_reply(client):
    captured = {}

    class StructuredRouter:
        def invoke(self, _messages):
            return IntentResult(intent="shipping_policy", reason="查询运费规则")

    class FakeBoundModel:
        def __init__(self):
            self.step = 0

        def invoke(self, messages):
            if self.step == 0:
                self.step += 1
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_store_knowledge",
                            "args": {"query": "普通快递运费是多少"},
                            "id": "policy-search-1",
                            "type": "tool_call",
                        }
                    ],
                )
            captured["tool_result"] = next(
                message.content for message in messages if getattr(message, "type", "") == "tool"
            )
            return AIMessage(content="普通订单满 99 元包邮，未满收取 8 元运费。")

    class FakeModel:
        def with_structured_output(self, _schema):
            return StructuredRouter()

        def bind_tools(self, tools):
            captured["tool_names"] = [tool.name for tool in tools]
            return FakeBoundModel()

    with (
        SessionLocal() as session,
        patch("shopmate.workflow._configured_model", return_value=FakeModel()),
    ):
        result = execute_support_turn(session, "普通快递运费是多少？", [])

    assert "search_store_knowledge" in captured["tool_names"]
    assert "配送时效与运费" in captured["tool_result"]
    assert "8 元运费" in result["answer"]
    assert result["sources"][0]["title"] == "配送时效与运费"


def test_langfuse_callback_uses_base_url_as_host_without_sending_trace(monkeypatch):
    captured = {}

    class FakeLangfuseClient:
        def __init__(self, *, public_key, secret_key, host):
            captured["client"] = (public_key, secret_key, host)

    class FakeCallbackHandler:
        def __init__(self, *, public_key, trace_context):
            captured["public_key"] = public_key
            captured["trace_context"] = trace_context

    langfuse_package = ModuleType("langfuse")
    langfuse_package.__path__ = []
    langfuse_package.Langfuse = FakeLangfuseClient
    langchain_module = ModuleType("langfuse.langchain")
    langchain_module.CallbackHandler = FakeCallbackHandler
    monkeypatch.setitem(sys.modules, "langfuse", langfuse_package)
    monkeypatch.setitem(sys.modules, "langfuse.langchain", langchain_module)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
    _langfuse_client.cache_clear()

    callback = _langfuse_callback("a" * 32)

    assert isinstance(callback, FakeCallbackHandler)
    assert captured["public_key"] == "pk-test"
    assert captured["client"] == ("pk-test", "sk-test", "https://cloud.langfuse.com")
    assert captured["trace_context"] == {"trace_id": "a" * 32}
    assert os.environ["LANGFUSE_HOST"] == "https://cloud.langfuse.com"
    _langfuse_client.cache_clear()


def test_langfuse_callback_stays_disabled_without_both_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    assert _langfuse_callback() is None


def test_context_management_keeps_recent_raw_turns_and_compacts_older_history():
    history = [
        {"role": "user", "content": f"Earlier question {index} with order OD-24080{index}."}
        for index in range(12)
    ]
    managed = _manage_context(history, raw_turns=4, summary_chars=400)
    assert managed[0]["role"] == "summary"
    assert "OD-240807" in managed[0]["content"]
    assert managed[-4:] == history[-4:]
    assert len(managed[0]["content"]) <= 430


def test_context_window_keeps_summary_and_eight_latest_raw_messages():
    history = [
        {"role": "summary", "content": "较早对话摘要：顾客提过法式碎花连衣裙。"},
        *[{"role": "user", "content": f"Recent message {index}"} for index in range(10)],
    ]

    context = _context_window(history)

    assert context[0] == history[0]
    assert context[1:] == history[-8:]
    assert len(context) == 9


def test_greeting_and_identity_do_not_create_handoff(client):
    with SessionLocal() as session:
        greeting = execute_support_turn(session, "你好", [])
        identity = execute_support_turn(session, "你是谁？", [])
    assert greeting["intent"] == "small_talk"
    assert not greeting["handoff"]
    assert "ShopMate" in greeting["answer"]
    assert identity["intent"] == "small_talk"
    assert not identity["handoff"]
    assert "智能客服助手" in identity["answer"]


def test_small_talk_agent_generates_a_contextual_reply_when_model_is_available(client):
    captured = {}

    class StructuredRouter:
        def invoke(self, _messages):
            return IntentResult(intent="small_talk", reason="顾客打招呼")

    class FakeModel:
        def with_structured_output(self, _schema):
            return StructuredRouter()

        def invoke(self, messages):
            captured["messages"] = messages
            return AIMessage(content="你好呀，欢迎来到 ShopMate。今天想看看哪类衣服？")

    with (
        SessionLocal() as session,
        patch("shopmate.workflow._configured_model", return_value=FakeModel()),
    ):
        result = execute_support_turn(session, "你好呀", [])

    assert result["agent_name"] == "other_agent"
    assert result["answer"] == "你好呀，欢迎来到 ShopMate。今天想看看哪类衣服？"
    assert captured["messages"][-1].content == "你好呀"


def test_product_request_reads_the_demo_clothing_catalog(client):
    with SessionLocal() as session:
        result = execute_support_turn(session, "你们有连衣裙吗？", [])
    assert result["intent"] == "product_inquiry"
    assert result["agent_name"] == "product_consult_agent"
    assert not result["handoff"]
    assert "法式碎花连衣裙" in result["answer"]
    assert "239" in result["answer"]
    assert "库存 8 件" in result["answer"]
    assert result["sources"][0]["source_type"] == "product"


def test_product_catalog_lists_clothing_variants_and_inventory(client):
    response = client.get("/api/catalog/products")
    assert response.status_code == 200
    products = response.json()
    assert len(products) >= 60
    assert all(
        "sku" in item and "price" in item and "stock" in item and item["variants"]
        for item in products
    )
    assert all(
        {"sku", "color", "size", "stock"}.issubset(variant)
        for item in products
        for variant in item["variants"]
    )
    assert any(item["stock"] == 0 for item in products)
    with SessionLocal() as session:
        result = execute_support_turn(session, "你们有哪些衣服？", [])
    assert not result["handoff"]
    assert all(item["name"] in result["answer"] for item in products)


def test_order_catalog_has_product_variants_tracking_events_and_customer_scope(client):
    orders = client.get("/api/demo/orders?customer_id=demo-customer").json()
    assert len(orders) >= 50
    assert all(
        {"product_sku", "color", "size", "quantity", "tracking_events"}.issubset(order)
        for order in orders
    )
    assert {order["status"] for order in orders} >= {
        "pending_payment",
        "processing",
        "shipped",
        "delivered",
        "cancelled",
        "refund_pending",
        "returned",
    }
    assert client.get("/api/demo/orders?customer_id=demo-customer-02").json()
    assert client.get("/api/demo/orders?customer_id=demo-customer-999").json() == []


def test_store_knowledge_seed_covers_common_apparel_questions(client):
    initialize_database()
    entries = client.get("/api/knowledge").json()

    assert len(entries) >= 65
    titles = {entry["title"] for entry in entries}
    assert {
        "服装尺码选择与测量",
        "颜色与商品图片说明",
        "换货申请流程",
        "退款审核与到账说明",
    } <= titles
    assert any("账户" in entry["category"] or "隐私" in entry["title"] for entry in entries)


def test_unknown_catalog_product_asks_for_clarification(client):
    with SessionLocal() as session:
        result = execute_support_turn(session, "有羊绒大衣吗？", [])
    assert not result["handoff"]
    assert "商品名称或货号" in result["answer"]


def test_product_agent_checks_exact_size_color_stock_through_mcp(client):
    with SessionLocal() as session:
        result = execute_support_turn(session, "宽松连帽卫衣灰色M码有货吗？", [])

    assert result["intent"] == "product_inquiry"
    assert not result["handoff"]
    assert "灰色 M码" in result["answer"]
    assert result["sources"][0]["title"] == "宽松连帽卫衣"


def test_product_react_agent_uses_mcp_variant_tool_then_writes_reply(client):
    captured = {}

    class StructuredRouter:
        def invoke(self, _messages):
            return IntentResult(intent="product_inquiry", reason="查商品规格库存")

    class FakeBoundModel:
        def __init__(self):
            self.step = 0

        def invoke(self, messages):
            if self.step == 0:
                self.step += 1
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_products",
                            "args": {
                                "query": "宽松连帽卫衣",
                                "size": "M",
                                "color": "灰色",
                                "limit": 10,
                            },
                            "id": "product-search-1",
                            "type": "tool_call",
                        }
                    ],
                )
            captured["tool_result"] = next(
                message.content for message in messages if getattr(message, "type", "") == "tool"
            )
            return AIMessage(content="宽松连帽卫衣灰色 M 码有货，库存 2 件。")

    class FakeModel:
        def with_structured_output(self, _schema):
            return StructuredRouter()

        def bind_tools(self, tools):
            captured["tool_names"] = [tool.name for tool in tools]
            return FakeBoundModel()

    with (
        SessionLocal() as session,
        patch("shopmate.workflow._configured_model", return_value=FakeModel()),
    ):
        result = execute_support_turn(session, "宽松连帽卫衣灰色M码有货吗？", [])

    assert "search_products" in captured["tool_names"]
    assert "SWT-002-GY-M" in captured["tool_result"]
    assert result["answer"] == "宽松连帽卫衣灰色 M 码有货，库存 2 件。"
    assert result["sources"][0]["title"] == "宽松连帽卫衣"


def test_mcp_product_search_exposes_variant_sku_and_inventory(client):
    from shopmate.workflow import _mcp_tool_call

    result = _mcp_tool_call(
        "search_products", {"query": "连帽卫衣", "size": "M", "color": "灰色", "limit": 10}
    )

    assert "demo_data" not in result
    product = next(item for item in result["products"] if item["sku"] == "SWT-002")
    assert product["variants"] == [
        {"sku": "SWT-002-GY-M", "color": "灰色", "size": "M", "stock": 2}
    ]


def test_recent_purchase_question_uses_recent_order_and_conversation_context(client):
    with SessionLocal() as session:
        first = execute_support_turn(session, "订单 OD-240802 到哪里了？", [])
        result = execute_support_turn(
            session,
            "你不记得我上次买的是什么了吗？",
            [
                {"role": "user", "content": "订单 OD-240802 到哪里了？", "metadata_json": {}},
                {"role": "assistant", "content": first["answer"], "metadata_json": {}},
            ],
        )
    assert result["intent"] == "order_status"
    assert "OD-240802" in result["answer"]
    assert "宽松连帽卫衣" in result["answer"]
    assert not result["handoff"]


def test_recent_purchase_question_without_order_number_uses_demo_customer_history(client):
    with SessionLocal() as session:
        first = execute_support_turn(session, "我上次买的是什么？", [])
        follow_up = execute_support_turn(
            session,
            "你不记得我上次买的是什么了吗？",
            [
                {"role": "user", "content": "我上次买的是什么？", "metadata_json": {}},
                {"role": "assistant", "content": first["answer"], "metadata_json": {}},
            ],
        )
    assert first["intent"] == follow_up["intent"] == "order_status"
    assert "OD-240803" in first["answer"]
    assert "高腰直筒牛仔裤" in first["answer"]
    assert "高腰直筒牛仔裤" in follow_up["answer"]
    assert not first["handoff"]
    assert not follow_up["handoff"]


def test_order_question_matches_the_mentioned_item_instead_of_latest_order(client):
    with SessionLocal() as session, patch("shopmate.workflow._configured_model", return_value=None):
        result = execute_support_turn(session, "我之前买的卫衣送到哪里了？", [])

    assert result["intent"] == "order_status"
    assert result["agent_name"] == "order_query_agent"
    assert "OD-240802" in result["answer"]
    assert "宽松连帽卫衣" in result["answer"]
    assert "运输中" in result["answer"]


def test_mcp_order_search_extracts_product_alias_from_full_user_sentence(client):
    from shopmate.workflow import _mcp_tool_call

    result = _mcp_tool_call(
        "search_customer_orders",
        {
            "customer_id": "demo-customer",
            "item_hint": "我之前买了件卫衣送到哪里了？",
        },
    )

    assert result["total"] == 1
    assert result["orders"][0]["order_id"] == "OD-240802"
    assert result["orders"][0]["item_name"] == "宽松连帽卫衣"


def test_order_react_agent_calls_mcp_search_before_composing_reply(client):
    captured = {}

    class StructuredRouter:
        def invoke(self, _messages):
            return IntentResult(intent="order_status", reason="用户问卫衣订单物流")

    class FakeBoundModel:
        def invoke(self, messages):
            tool_messages = [
                message for message in messages if getattr(message, "type", "") == "tool"
            ]
            if not tool_messages:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_customer_orders",
                            "args": {"item_hint": "我之前买了件卫衣送到哪里了？", "order_id": ""},
                            "id": "order-search-1",
                            "type": "tool_call",
                        }
                    ],
                )
            captured["tool_result"] = tool_messages[-1].content
            return AIMessage(
                content="我查到你的宽松连帽卫衣订单正在运输中，物流单号是 YT-DEMO-802。"
            )

    class FakeModel:
        def with_structured_output(self, _schema):
            return StructuredRouter()

        def bind_tools(self, tools):
            captured["tool_names"] = [tool.name for tool in tools]
            return FakeBoundModel()

    with (
        SessionLocal() as session,
        patch("shopmate.workflow._configured_model", return_value=FakeModel()),
    ):
        result = execute_support_turn(session, "我之前买的卫衣送到哪里了？", [])

    assert "search_customer_orders" in captured["tool_names"]
    assert "OD-240802" in captured["tool_result"]
    assert result["agent_name"] == "order_query_agent"
    assert result["answer"] == "我查到你的宽松连帽卫衣订单正在运输中，物流单号是 YT-DEMO-802。"


def test_llm_intent_router_receives_recent_conversation_turns(client):
    captured = {}

    class StructuredRouter:
        def invoke(self, messages):
            captured["messages"] = messages
            return IntentResult(intent="order_status", reason="顾客在追问刚提到的订单")

    class FakeModel:
        def with_structured_output(self, _schema):
            return StructuredRouter()

    history = [
        {"role": "user", "content": "订单 OD-240802 到哪里了？", "metadata_json": {}},
        {"role": "assistant", "content": "订单 OD-240802 正在运输中。", "metadata_json": {}},
    ]
    with (
        SessionLocal() as session,
        patch("shopmate.workflow._configured_model", return_value=FakeModel()),
    ):
        result = execute_support_turn(session, "我刚才说的是哪一单？", history)
    assert result["intent"] == "order_status"
    assert "OD-240802" in result["answer"]
    assert "宽松连帽卫衣" in result["answer"]
    assert any(
        getattr(message, "content", "") == history[0]["content"] for message in captured["messages"]
    )


def test_llm_intent_router_receives_compacted_older_summary(client):
    captured = {}

    class StructuredRouter:
        def invoke(self, messages):
            captured["messages"] = messages
            return IntentResult(intent="knowledge", reason="一般店铺问题")

    class FakeModel:
        def with_structured_output(self, _schema):
            return StructuredRouter()

    history = [
        {"role": "user", "content": f"Earlier customer detail {index}", "metadata_json": {}}
        for index in range(12)
    ]
    with (
        SessionLocal() as session,
        patch("shopmate.workflow._configured_model", return_value=FakeModel()),
    ):
        execute_support_turn(session, "补充问一下这个怎么处理？", history)

    contents = [getattr(message, "content", "") for message in captured["messages"]]
    assert any(
        "较早对话摘要" in content and "Earlier customer detail 0" in content for content in contents
    )
    assert history[-1]["content"] in contents


def test_product_follow_up_uses_summary_for_matching_and_llm_answer(client):
    captured = {}

    class StructuredRouter:
        def invoke(self, _messages):
            return IntentResult(intent="product_inquiry", reason="追问商品价格")

    class FakeModel:
        def with_structured_output(self, _schema):
            return StructuredRouter()

        def invoke(self, messages):
            captured["messages"] = messages
            return AIMessage(content="法式碎花连衣裙售价 ¥239。")

    history = [
        {"role": "user", "content": "我想看法式碎花连衣裙。", "metadata_json": {}},
        *[
            {"role": "user", "content": f"后续对话细节 {index}", "metadata_json": {}}
            for index in range(11)
        ],
    ]
    with (
        SessionLocal() as session,
        patch("shopmate.workflow._configured_model", return_value=FakeModel()),
    ):
        result = execute_support_turn(session, "这个多少钱？", history)

    assert not result["handoff"]
    assert "法式碎花连衣裙" in result["answer"]
    prompt_text = "\n".join(getattr(message, "content", "") for message in captured["messages"])
    assert "较早对话摘要" in prompt_text
    assert "我想看法式碎花连衣裙" in prompt_text


def test_explicit_human_request_and_high_risk_issue_are_handed_off(client):
    with SessionLocal() as session:
        human = execute_support_turn(session, "我要找人工客服", [])
        safety = execute_support_turn(session, "充电器正在冒烟，有安全危险", [])
    assert human["intent"] == "complaint"
    assert human["handoff"]
    assert safety["intent"] == "complaint"
    assert safety["handoff"]


def test_negated_risk_words_do_not_trigger_automatic_handoff(client):
    with SessionLocal() as session:
        result = execute_support_turn(session, "充电器没有冒烟，也没有漏电", [])
    assert result["handoff"]
    assert result["intent"] == "knowledge"
    assert result["handoff_reason"] == "知识库没有检索到足够证据"


def test_asking_for_customer_service_contact_uses_store_service_knowledge(client):
    with SessionLocal() as session:
        result = execute_support_turn(session, "客服电话是多少？", [])
    assert not result["handoff"]
    assert result["intent"] == "knowledge"
    assert "转人工" in result["answer"]
    assert result["sources"]


def test_order_flow_asks_for_id_and_resumes_after_customer_reply(client):
    initialize_database()
    with SessionLocal() as session:
        first = execute_support_turn(session, "帮我查下物流", [])
        second = execute_support_turn(
            session,
            "240802",
            [
                {
                    "role": "assistant",
                    "content": first["answer"],
                    "metadata_json": {"awaiting_order_number": True},
                }
            ],
        )
    assert first["awaiting_order_number"]
    assert first["agent_name"] == "order_query_agent"
    assert "订单号" in first["answer"]
    assert "YT-DEMO-802" in second["answer"]
    assert second["intent"] == "order_status"


def test_follow_up_pronoun_reuses_previous_order_context(client):
    initialize_database()
    with SessionLocal() as session:
        result = execute_support_turn(
            session,
            "那它能退吗？",
            [{"role": "user", "content": "订单 OD-240801 现在怎么样？", "metadata_json": {}}],
        )
    assert result["intent"] == "order_action"
    assert "OD-240801" in result["answer"]
    assert not result["handoff"]


def test_order_tool_does_not_cross_demo_customer_boundary(client):
    initialize_database()
    with SessionLocal() as session:
        result = execute_support_turn(
            session, "查下订单 OD-240801 的物流", [], customer_id="other-customer"
        )
    assert result["handoff"]
    assert "没有查到" in result["answer"]


def test_refund_follow_up_keeps_pending_intent_after_order_id_clarification(client):
    initialize_database()
    with SessionLocal() as session:
        first = execute_support_turn(session, "我想申请退款", [])
        second = execute_support_turn(
            session,
            "OD-240801",
            [
                {
                    "role": "assistant",
                    "content": first["answer"],
                    "metadata_json": {
                        "awaiting_order_number": first["awaiting_order_number"],
                        "awaiting_intent": first["awaiting_intent"],
                    },
                }
            ],
        )
    assert first["awaiting_order_number"]
    assert first["awaiting_intent"] == "order_action"
    assert "已签收" in second["answer"]
    assert "符合签收后 7 天申请时间范围" in second["answer"]
    assert not second["sources"]


def test_refund_eligibility_does_not_treat_old_delivery_as_in_window(client):
    initialize_database()
    with SessionLocal() as session:
        result = execute_support_turn(session, "订单 OD-240804 还能退吗？", [])
    assert "已超过" in result["answer"]
    assert result["handoff"] is False


def test_explicit_refund_action_creates_only_a_simulated_success_record(client):
    initialize_database()
    with SessionLocal() as session:
        result = execute_support_turn(session, "帮我申请退款，订单 OD-240801", [])

    assert result["intent"] == "order_action"
    assert not result["handoff"]
    assert "退款申请已登记" in result["answer"]
    assert "待售后审核" in result["answer"]
    assert "已到账" not in result["answer"]
    records = client.get("/api/demo/refunds").json()
    refund = next(item for item in records if item["order_id"] == "OD-240801")
    assert refund["status"] == "application_recorded"
    assert refund["real_payment_changed"] is False
    from shopmate.models import DemoRefundRequest

    with SessionLocal() as session:
        session.delete(session.get(DemoRefundRequest, refund["id"]))
        session.commit()


def test_refund_eligibility_question_does_not_create_refund_record(client):
    with SessionLocal() as session:
        result = execute_support_turn(session, "订单 OD-240801 可以退款吗？", [])

    assert "如果你明确要申请" in result["answer"]
    assert not any(
        item["order_id"] == "OD-240801" for item in client.get("/api/demo/refunds").json()
    )


def test_customer_can_request_human_while_order_id_is_pending(client):
    with SessionLocal() as session:
        result = execute_support_turn(
            session,
            "我要找人工客服",
            [
                {
                    "role": "assistant",
                    "content": "请提供订单号",
                    "metadata_json": {
                        "awaiting_order_number": True,
                        "awaiting_intent": "order_status",
                    },
                }
            ],
        )
    assert result["intent"] == "complaint"
    assert result["handoff"]


def test_api_stream_saves_messages_citations_and_handoff_ticket(client):
    session = client.post("/api/sessions", json={"customer_id": "demo-customer"}).json()
    response = client.post(
        f"/api/sessions/{session['id']}/messages/stream",
        json={"content": "我要投诉，这个问题一直没人处理"},
    )
    assert response.status_code == 200
    assert "event: delta" in response.text
    assert "event: done" in response.text
    messages = client.get(f"/api/sessions/{session['id']}/messages").json()
    assert [item["role"] for item in messages] == ["user", "assistant"]
    assert messages[-1]["metadata_json"]["handoff"]
    assert messages[-1]["metadata_json"]["agent_name"] == "complaint_human_agent"
    assert messages[-1]["metadata_json"]["review_created"] is True
    assert len(client.get("/api/review-questions").json()) >= 1


def test_api_persists_bounded_context_summary_for_long_sessions(client):
    conversation = client.post("/api/sessions", json={"customer_id": "demo-customer"}).json()
    try:
        for _ in range(5):
            response = client.post(
                f"/api/sessions/{conversation['id']}/messages/stream",
                json={"content": "你好"},
            )
            assert response.status_code == 200
        with SessionLocal() as session:
            stored = session.get(SupportSession, conversation["id"])
            assert stored is not None
            assert stored.context_summary
            assert len(stored.context_summary) <= 2400
            assert stored.context_summary_through_message_id is not None
            assert stored.context_summary_through_message_id < stored.messages[-1].id
    finally:
        client.delete(f"/api/sessions/{conversation['id']}")


def test_human_agent_uses_mcp_handoff_tool_and_composes_model_reply(client):
    conversation = client.post("/api/sessions", json={"customer_id": "demo-customer"}).json()
    captured = {}

    class FakeBoundModel:
        def __init__(self):
            self.step = 0

        def invoke(self, messages):
            if self.step == 0:
                self.step += 1
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "create_handoff_record",
                            "args": {},
                            "id": "handoff-create-1",
                            "type": "tool_call",
                        }
                    ],
                )
            captured["tool_result"] = next(
                message.content for message in messages if getattr(message, "type", "") == "tool"
            )
            return AIMessage(content="我已把这件事转交人工客服跟进。")

    class FakeModel:
        def bind_tools(self, tools):
            captured["tool_names"] = [tool.name for tool in tools]
            return FakeBoundModel()

    try:
        with (
            SessionLocal() as session,
            patch("shopmate.workflow._configured_model", return_value=FakeModel()),
        ):
            result = execute_support_turn(
                session,
                "我想找人工客服帮忙",
                [],
                session_id=conversation["id"],
            )

        assert "create_handoff_record" in captured["tool_names"]
        assert '"created": true' in captured["tool_result"]
        assert result["review_created"] is True
        assert result["answer"] == "我已把这件事转交人工客服跟进。"
    finally:
        client.delete(f"/api/sessions/{conversation['id']}")


def test_agent_can_reply_to_handoff_and_close_the_waiting_item(client):
    conversation = client.post("/api/sessions", json={"customer_id": "demo-customer"}).json()
    client.post(
        f"/api/sessions/{conversation['id']}/messages/stream",
        json={"content": "我要投诉，这个问题一直没人处理"},
    )
    review = next(
        item
        for item in client.get("/api/review-questions").json()
        if item["session_id"] == conversation["id"]
    )
    knowledge_count = len(client.get("/api/knowledge").json())

    response = client.post(
        f"/api/sessions/{conversation['id']}/agent-messages",
        json={"content": "您好，我已核对您的反馈，会为您跟进处理。"},
    )
    assert response.status_code == 201
    assert response.json()["role"] == "agent"
    assert response.json()["content"] == "您好，我已核对您的反馈，会为您跟进处理。"

    messages = client.get(f"/api/sessions/{conversation['id']}/messages").json()
    assert [item["role"] for item in messages][-1] == "agent"
    assert messages[-1]["metadata_json"]["human_agent"]
    assert len(client.get("/api/knowledge").json()) == knowledge_count
    assert not any(
        item["id"] == review["id"] for item in client.get("/api/review-questions").json()
    )
    answered = next(
        item
        for item in client.get("/api/review-questions?include_resolved=true").json()
        if item["id"] == review["id"]
    )
    assert answered["status"] == "answered"
    sessions = client.get("/api/sessions").json()
    assert not next(item for item in sessions if item["id"] == conversation["id"])[
        "needs_attention"
    ]

    repeated = client.post(
        f"/api/sessions/{conversation['id']}/agent-messages",
        json={"content": "重复发送不应成功。"},
    )
    assert repeated.status_code == 409


def test_agent_reply_requires_an_existing_handoff(client):
    conversation = client.post("/api/sessions", json={"customer_id": "demo-customer"}).json()
    response = client.post(
        f"/api/sessions/{conversation['id']}/agent-messages",
        json={"content": "这是没有转接时的人工回复。"},
    )
    assert response.status_code == 409


def test_review_resolution_adds_knowledge_and_closes_item(client):
    conversation = client.post("/api/sessions", json={"customer_id": "demo-customer"}).json()
    client.post(
        f"/api/sessions/{conversation['id']}/messages/stream",
        json={"content": "我要投诉，月球基地租船的问题一直没人处理"},
    )
    open_questions = client.get("/api/review-questions").json()
    question = next(item for item in open_questions if item["session_id"] == conversation["id"])
    needs_attention = client.get("/api/sessions").json()
    assert next(item for item in needs_attention if item["id"] == conversation["id"])[
        "needs_attention"
    ]
    result = client.post(
        f"/api/review-questions/{question['id']}/resolve",
        json={
            "title": "礼品卡发票办理",
            "category": "发票服务",
            "answer": "请在礼品卡订单完成后联系客服登记开票信息，由客服审核处理。",
            "keywords": ["礼品卡", "发票", "开票"],
        },
    )
    assert result.status_code == 200
    assert result.json()["status"] == "resolved"
    sessions = client.get("/api/sessions").json()
    assert not next(item for item in sessions if item["id"] == conversation["id"])[
        "needs_attention"
    ]
    knowledge = client.get("/api/knowledge").json()
    assert any(item["title"] == "礼品卡发票办理" for item in knowledge)


def test_deleting_session_removes_messages_and_review_items(client):
    conversation = client.post("/api/sessions", json={"customer_id": "demo-customer"}).json()
    client.post(
        f"/api/sessions/{conversation['id']}/messages/stream",
        json={"content": "找人工客服帮忙"},
    )
    assert client.get(f"/api/sessions/{conversation['id']}/messages").json()
    assert any(
        item["session_id"] == conversation["id"]
        for item in client.get("/api/review-questions").json()
    )
    response = client.delete(f"/api/sessions/{conversation['id']}")
    assert response.status_code == 204
    assert client.get(f"/api/sessions/{conversation['id']}/messages").status_code == 404
    assert not any(
        item["session_id"] == conversation["id"]
        for item in client.get("/api/review-questions").json()
    )


def test_unknown_low_risk_question_creates_review_ticket(client):
    conversation = client.post("/api/sessions", json={"customer_id": "demo-customer"}).json()
    client.post(
        f"/api/sessions/{conversation['id']}/messages/stream",
        json={"content": "我的宠物能登机吗？"},
    )
    messages = client.get(f"/api/sessions/{conversation['id']}/messages").json()
    assert messages[-1]["metadata_json"]["handoff"]
    assert any(
        item["session_id"] == conversation["id"]
        for item in client.get("/api/review-questions").json()
    )
    sessions = client.get("/api/sessions").json()
    assert next(item for item in sessions if item["id"] == conversation["id"])["needs_attention"]
