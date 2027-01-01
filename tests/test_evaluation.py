from __future__ import annotations

import pytest

from shopmate.evaluation import evaluate_route_predictions


def test_route_evaluation_reports_route_handoff_and_tool_metrics() -> None:
    cases = [
        {
            "case_id": "product-1",
            "expected_agent": "product_consult_agent",
            "expected_handoff": False,
            "expected_tools": ["search_products"],
        },
        {
            "case_id": "risk-1",
            "expected_agent": "complaint_human_agent",
            "expected_handoff": True,
            "high_risk": True,
        },
    ]
    predictions = {
        "product-1": {
            "agent_name": "product_consult_agent",
            "handoff": False,
            "tool_calls": ["search_products"],
        },
        "risk-1": {
            "agent_name": "complaint_human_agent",
            "handoff": True,
            "tool_calls": ["create_handoff_record"],
        },
    }
    result = evaluate_route_predictions(cases, predictions)
    assert result["route_accuracy"] == 1.0
    assert result["handoff_precision"] == 1.0
    assert result["handoff_recall"] == 1.0
    assert result["high_risk_handoff_recall"] == 1.0
    assert result["required_tool_recall"] == 1.0


def test_route_evaluation_rejects_missing_or_duplicate_cases() -> None:
    case = {"case_id": "one", "expected_agent": "store_qa_agent"}
    with pytest.raises(ValueError, match="missing"):
        evaluate_route_predictions([case], {})
    with pytest.raises(ValueError, match="unique"):
        evaluate_route_predictions([case, case], {"one": {"agent_name": "store_qa_agent"}})


def test_route_baseline_does_not_claim_tool_metrics_without_observed_tool_calls() -> None:
    case = {
        "case_id": "store-1",
        "expected_agent": "store_qa_agent",
        "expected_tools": ["knowledge_bm25"],
    }
    result = evaluate_route_predictions(
        [case], {"store-1": {"agent_name": "store_qa_agent", "handoff": False}}
    )
    assert result["required_tool_precision"] is None
    assert result["required_tool_recall"] is None
    assert result["required_tool_false_negative"] is None
