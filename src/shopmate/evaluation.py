from __future__ import annotations

from typing import Any


def evaluate_route_predictions(
    cases: list[dict[str, Any]], predictions: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Score recorded route and handoff decisions against a labeled support set."""
    if not cases:
        raise ValueError("Route evaluation needs at least one labeled case")
    case_ids = [str(case.get("case_id", "")).strip() for case in cases]
    if any(not case_id for case_id in case_ids) or len(set(case_ids)) != len(case_ids):
        raise ValueError("Every route case needs a unique non-empty case_id")
    missing = sorted(set(case_ids) - set(predictions))
    if missing:
        raise ValueError(f"Predictions are missing cases: {', '.join(missing)}")

    labels = sorted({str(case["expected_agent"]) for case in cases})
    per_agent: dict[str, dict[str, float | int]] = {}
    for label in labels:
        true_positive = sum(
            case["expected_agent"] == label
            and predictions[case["case_id"]].get("agent_name") == label
            for case in cases
        )
        false_positive = sum(
            case["expected_agent"] != label
            and predictions[case["case_id"]].get("agent_name") == label
            for case in cases
        )
        false_negative = sum(
            case["expected_agent"] == label
            and predictions[case["case_id"]].get("agent_name") != label
            for case in cases
        )
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_agent[label] = {
            "support": true_positive + false_negative,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    expected_escalations = [case for case in cases if bool(case.get("expected_handoff"))]
    predicted_escalations = [
        case for case in cases if bool(predictions[case["case_id"]].get("handoff"))
    ]
    true_escalations = sum(
        bool(case.get("expected_handoff")) and bool(predictions[case["case_id"]].get("handoff"))
        for case in cases
    )
    false_escalations = sum(
        not bool(case.get("expected_handoff")) and bool(predictions[case["case_id"]].get("handoff"))
        for case in cases
    )
    missed_escalations = len(expected_escalations) - true_escalations
    escalation_precision = (
        true_escalations / len(predicted_escalations) if predicted_escalations else 0.0
    )
    escalation_recall = (
        true_escalations / len(expected_escalations) if expected_escalations else 0.0
    )

    high_risk = [case for case in cases if bool(case.get("high_risk"))]
    high_risk_handoffs = sum(
        predictions[case["case_id"]].get("agent_name") == "complaint_human_agent"
        and bool(predictions[case["case_id"]].get("handoff"))
        for case in high_risk
    )
    correct_routes = sum(
        predictions[case["case_id"]].get("agent_name") == case["expected_agent"] for case in cases
    )
    expected_tools: set[tuple[str, str]] = set()
    actual_tools: set[tuple[str, str]] = set()
    expected_sources: set[tuple[str, str]] = set()
    actual_sources: set[tuple[str, str]] = set()
    for case in cases:
        case_id = case["case_id"]
        required = {str(tool) for tool in case.get("expected_tools", [])}
        expected_tools.update((case_id, tool) for tool in required)
        actual_tools.update(
            (case_id, str(tool)) for tool in predictions[case_id].get("tool_calls", [])
        )
        evidence_titles = {str(title) for title in case.get("expected_sources", [])}
        expected_sources.update((case_id, title) for title in evidence_titles)
        actual_sources.update(
            (case_id, str(title))
            for title in predictions[case_id].get("source_titles", [])
        )
    tool_true_positive = len(expected_tools & actual_tools)
    tool_false_positive = len(actual_tools - expected_tools)
    tool_false_negative = len(expected_tools - actual_tools)
    source_true_positive = len(expected_sources & actual_sources)
    source_false_positive = len(actual_sources - expected_sources)
    source_false_negative = len(expected_sources - actual_sources)
    tool_execution_observed = any("tool_calls" in prediction for prediction in predictions.values())
    evidence_sources_observed = any(
        "source_titles" in prediction for prediction in predictions.values()
    )
    tool_precision = (
        tool_true_positive / (tool_true_positive + tool_false_positive)
        if tool_true_positive + tool_false_positive
        else 0.0
    ) if tool_execution_observed else None
    tool_recall = (
        tool_true_positive / (tool_true_positive + tool_false_negative)
        if tool_true_positive + tool_false_negative
        else 0.0
    ) if tool_execution_observed else None
    source_precision = (
        source_true_positive / (source_true_positive + source_false_positive)
        if source_true_positive + source_false_positive
        else 0.0
    ) if evidence_sources_observed else None
    source_recall = (
        source_true_positive / (source_true_positive + source_false_negative)
        if source_true_positive + source_false_negative
        else 0.0
    ) if evidence_sources_observed else None
    return {
        "case_count": len(cases),
        "route_accuracy": correct_routes / len(cases),
        "macro_f1": sum(float(item["f1"]) for item in per_agent.values()) / len(per_agent),
        "per_agent": per_agent,
        "handoff_precision": escalation_precision,
        "handoff_recall": escalation_recall,
        "false_handoffs": false_escalations,
        "missed_handoffs": missed_escalations,
        "high_risk_cases": len(high_risk),
        "high_risk_handoff_recall": high_risk_handoffs / len(high_risk) if high_risk else 0.0,
        "tool_evaluation_case_count": sum(bool(case.get("expected_tools")) for case in cases),
        "required_tool_precision": tool_precision,
        "required_tool_recall": tool_recall,
        "required_tool_true_positive": tool_true_positive if tool_execution_observed else None,
        "required_tool_false_positive": tool_false_positive if tool_execution_observed else None,
        "required_tool_false_negative": tool_false_negative if tool_execution_observed else None,
        "evidence_source_case_count": sum(bool(case.get("expected_sources")) for case in cases),
        "evidence_source_precision": source_precision,
        "evidence_source_recall": source_recall,
        "unmatched_prediction_count": len(set(predictions) - set(case_ids)),
        "scope_note": "Authored support scenarios are a routing regression set, not measured live-customer performance.",
    }
