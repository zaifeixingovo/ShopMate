from shopmate.database import SessionLocal
from shopmate.seed import initialize_database
from shopmate.workflow import execute_support_turn


def test_policy_answer_returns_knowledge_citation(client):
    initialize_database()
    with SessionLocal() as session:
        result = execute_support_turn(session, "邮费是多少？", [])
    assert result["intent"] == "knowledge"
    assert result["sources"]
    assert "配送时效与运费" in result["answer"]
    assert not result["handoff"]


def test_express_shipping_fee_question_is_not_routed_to_order_tracking(client):
    initialize_database()
    with SessionLocal() as session:
        result = execute_support_turn(session, "普通快递运费是多少？", [])
    assert result["intent"] == "knowledge"
    assert any(source["title"] == "配送时效与运费" for source in result["sources"])
    assert "99 元" in result["answer"]


def test_unknown_low_risk_question_asks_for_clarification_without_handoff(client):
    with SessionLocal() as session:
        result = execute_support_turn(session, "我的宠物能登机吗？", [])
    assert not result["handoff"]
    assert result["sources"] == []
    assert "补充" in result["answer"]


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


def test_product_request_clarifies_instead_of_handing_off(client):
    with SessionLocal() as session:
        result = execute_support_turn(session, "我想买一个手机", [])
    assert result["intent"] == "product_inquiry"
    assert not result["handoff"]
    assert "预算" in result["answer"]
    assert "商品目录" in result["answer"]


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
    assert not result["handoff"]


def test_asking_for_customer_service_contact_is_not_itself_a_handoff(client):
    with SessionLocal() as session:
        result = execute_support_turn(session, "客服电话是多少？", [])
    assert not result["handoff"]


def test_order_flow_asks_for_id_and_resumes_after_customer_reply(client):
    initialize_database()
    with SessionLocal() as session:
        first = execute_support_turn(session, "帮我查下物流", [])
        second = execute_support_turn(
            session,
            "240802",
            [{"role": "assistant", "content": first["answer"], "metadata_json": {"awaiting_order_number": True}}],
        )
    assert first["awaiting_order_number"]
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
        result = execute_support_turn(session, "查下订单 OD-240801 的物流", [], customer_id="other-customer")
    assert not result["handoff"]
    assert "没有查到" in result["answer"]
    assert "核对订单号" in result["answer"]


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
    assert "已送达" in second["answer"]
    assert second["sources"]


def test_refund_eligibility_does_not_treat_old_delivery_as_in_window(client):
    initialize_database()
    with SessionLocal() as session:
        result = execute_support_turn(session, "订单 OD-240804 还能退吗？", [])
    assert "已超过" in result["answer"]
    assert "不会自动拒绝" in result["answer"]
    assert result["handoff"] is False


def test_customer_can_request_human_while_order_id_is_pending(client):
    with SessionLocal() as session:
        result = execute_support_turn(
            session,
            "我要找人工客服",
            [{"role": "assistant", "content": "请提供订单号", "metadata_json": {"awaiting_order_number": True, "awaiting_intent": "order_status"}}],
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
    assert len(client.get("/api/review-questions").json()) >= 1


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
    assert not next(item for item in sessions if item["id"] == conversation["id"])["needs_attention"]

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
    assert next(item for item in needs_attention if item["id"] == conversation["id"])["needs_attention"]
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
    assert not next(item for item in sessions if item["id"] == conversation["id"])["needs_attention"]
    knowledge = client.get("/api/knowledge").json()
    assert any(item["title"] == "礼品卡发票办理" for item in knowledge)


def test_deleting_session_removes_messages_and_review_items(client):
    conversation = client.post("/api/sessions", json={"customer_id": "demo-customer"}).json()
    client.post(
        f"/api/sessions/{conversation['id']}/messages/stream",
        json={"content": "找人工客服帮忙"},
    )
    assert client.get(f"/api/sessions/{conversation['id']}/messages").json()
    assert any(item["session_id"] == conversation["id"] for item in client.get("/api/review-questions").json())
    response = client.delete(f"/api/sessions/{conversation['id']}")
    assert response.status_code == 204
    assert client.get(f"/api/sessions/{conversation['id']}/messages").status_code == 404
    assert not any(item["session_id"] == conversation["id"] for item in client.get("/api/review-questions").json())


def test_unknown_low_risk_question_does_not_create_review_ticket(client):
    conversation = client.post("/api/sessions", json={"customer_id": "demo-customer"}).json()
    client.post(
        f"/api/sessions/{conversation['id']}/messages/stream",
        json={"content": "我的宠物能登机吗？"},
    )
    messages = client.get(f"/api/sessions/{conversation['id']}/messages").json()
    assert not messages[-1]["metadata_json"]["handoff"]
    assert not any(item["session_id"] == conversation["id"] for item in client.get("/api/review-questions").json())
    sessions = client.get("/api/sessions").json()
    assert not next(item for item in sessions if item["id"] == conversation["id"])["needs_attention"]
