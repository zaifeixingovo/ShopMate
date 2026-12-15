from shopmate.models import KnowledgeEntry
from shopmate.retrieval import hybrid_search, tokenize


def test_chinese_tokenizer_adds_character_bigrams():
    tokens = tokenize("退货退款")
    assert "退货" in tokens
    assert "货退" in tokens


def test_hybrid_search_ranks_relevant_policy_first():
    delivery = KnowledgeEntry(
        id=1,
        title="配送时效与运费",
        category="配送政策",
        content="订单满99元普通快递包邮，未满收取8元运费。",
        keywords=["邮费", "包邮"],
        enabled=True,
    )
    refund = KnowledgeEntry(
        id=2,
        title="退货与退款规则",
        category="售后政策",
        content="签收后7天内可以申请退货。",
        keywords=["退款", "退货"],
        enabled=True,
    )
    hits = hybrid_search("邮费多少钱，多少元包邮", [delivery, refund])
    assert hits
    assert hits[0].entry.id == 1
    assert hits[0].confidence > 0


def test_disabled_knowledge_is_not_retrieved():
    entry = KnowledgeEntry(
        id=4,
        title="内部政策",
        category="internal",
        content="不应提供给顾客的内部信息。",
        keywords=["内部"],
        enabled=False,
    )
    assert hybrid_search("内部政策", [entry]) == []


def test_no_matching_evidence_returns_no_hits():
    entry = KnowledgeEntry(
        id=5,
        title="发票申请",
        category="发票服务",
        content="订单完成后可以申请电子发票。",
        keywords=["发票", "开票"],
        enabled=True,
    )
    assert hybrid_search("火星天气怎样", [entry]) == []
