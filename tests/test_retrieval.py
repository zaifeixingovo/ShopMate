from shopmate.models import KnowledgeEntry
from shopmate.rag import split_knowledge_chunks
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




def test_knowledge_chunking_has_overlap_and_keeps_all_source_text():
    text = "第一条规则说明。" + "第二条规则内容，" * 100 + "第三条规则结尾。"
    chunks = split_knowledge_chunks(text, max_chars=120, overlap=24)
    assert len(chunks) > 1
    assert all(len(chunk) <= 145 for chunk in chunks)
    assert "第一条规则说明。" in chunks[0]
    assert "第三条规则结尾。" in chunks[-1]


def test_cross_encoder_second_stage_reranks_rrf_candidates_when_scores_exist():
    first = KnowledgeEntry(
        id=21,
        title="配送政策",
        category="物流",
        content="订单运输时效和快递费用说明。",
        keywords=["邮费", "物流"],
        enabled=True,
    )
    second = KnowledgeEntry(
        id=22,
        title="退货政策",
        category="售后",
        content="签收后7天内可申请退货，商品需保持完好。",
        keywords=["退货", "售后"],
        enabled=True,
    )
    hits = hybrid_search(
        "签收后还能寄回去吗",
        [first, second],
        semantic_ranking=[(0, 0.61), (1, 0.59)],
        rerank_scores={0: -3.1, 1: 5.4},
    )
    assert hits[0].entry.id == second.id
    assert hits[0].rerank_score == 5.4


def test_semantic_rank_is_fused_and_can_recover_a_paraphrased_policy():
    delivery = KnowledgeEntry(
        id=11,
        title="配送时效与运费",
        category="配送政策",
        content="订单满99元普通快递包邮，未满收取8元运费。",
        keywords=["邮费", "包邮"],
        enabled=True,
    )
    refund = KnowledgeEntry(
        id=12,
        title="退货与退款规则",
        category="售后政策",
        content="签收后7天内可以申请退货。",
        keywords=["退款", "退货"],
        enabled=True,
    )
    hits = hybrid_search(
        "不喜欢的话，收到了还能寄回去吗",
        [delivery, refund],
        semantic_ranking=[(1, 0.79), (0, 0.38)],
    )
    assert hits
    assert hits[0].entry.id == refund.id
    assert hits[0].confidence >= 0.79
