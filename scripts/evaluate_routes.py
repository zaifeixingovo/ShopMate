from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from shopmate.evaluation import evaluate_route_predictions


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate ShopMate route, escalation, and required-tool decisions."
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path("evaluation/route_cases.json"),
        help="Labeled routing cases",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        help="Recorded results: {predictions:[{case_id,agent_name,handoff,tool_calls}]} ",
    )
    parser.add_argument(
        "--rules-baseline",
        action="store_true",
        help="Score the deterministic router on the labeled cases without calling an LLM",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON metrics destination")
    args = parser.parse_args()
    if bool(args.predictions) == bool(args.rules_baseline):
        parser.error("provide exactly one of --predictions or --rules-baseline")

    case_payload = _read_json(args.cases)
    cases = case_payload.get("cases")
    if not isinstance(cases, list):
        raise ValueError("The case file must contain a top-level 'cases' array")

    if args.rules_baseline:
        from shopmate.workflow import INTENT_TO_AGENT, _rule_intent

        predictions = {}
        for case in cases:
            intent = _rule_intent(str(case["question"]), []) or "knowledge"
            route = INTENT_TO_AGENT[intent]
            predictions[str(case["case_id"])] = {
                "agent_name": route,
                "handoff": route == "complaint_human_agent",
            }
        baseline_name = "deterministic rule baseline"
    else:
        prediction_payload = _read_json(args.predictions)
        rows = prediction_payload.get("predictions")
        if not isinstance(rows, list):
            raise ValueError("The predictions file must contain a top-level 'predictions' array")
        predictions = {}
        for row in rows:
            case_id = str(row.get("case_id", "")).strip()
            if not case_id or case_id in predictions:
                raise ValueError("Predictions must have unique non-empty case_id values")
            predictions[case_id] = row
        baseline_name = prediction_payload.get("run_name", str(args.predictions))

    metrics = evaluate_route_predictions(cases, predictions)
    report = {"run_name": baseline_name, **metrics}
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
