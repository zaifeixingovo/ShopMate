# ShopMate evaluation set

`route_cases.json` is a hand-authored routing regression set. Each case labels:

- `expected_agent`: one of the six domain agents: `other_agent`, `store_qa_agent`, `product_consult_agent`, `order_query_agent`, `after_sales_agent`, or `complaint_human_agent`.
- `expected_handoff`: whether the case must create a human follow-up.
- `high_risk`: urgent safety, account, payment, or privacy cases that must escalate.
- `expected_tools`: optional tools that a correctly executed answer must call.
- `expected_sources`: optional knowledge/product source titles that should support the answer.

For a deterministic routing baseline:

```bash
PYTHONPATH=src python scripts/evaluate_routes.py --rules-baseline --output evaluation/rules-baseline.json
```

For a model run, record one row per case in a separate file. Do not put predictions back into the labeled case file:

```json
{
  "run_name": "deepseek-flash-2027-01-01",
  "predictions": [
    {
      "case_id": "product-001",
      "agent_name": "product_consult_agent",
      "handoff": false,
      "tool_calls": ["search_products"],
      "source_titles": ["宽松连帽卫衣"]
    }
  ]
}
```

Then run:

```bash
PYTHONPATH=src python scripts/evaluate_routes.py \
  --predictions evaluation/predictions.json \
  --output evaluation/run-metrics.json
```

The report includes per-agent Precision/Recall/F1, route accuracy, false and missed handoffs, high-risk handoff recall, required-tool Precision/Recall, and expected evidence-source Precision/Recall. A rules-only baseline does not execute tools, so its tool/evidence metrics are reported as `null`; it establishes only route and handoff behavior. The current case set is a regression baseline, not a claim about live customer traffic. Expand it with paraphrases, ellipsis, multi-intent messages, ambiguous orders, policy questions with missing evidence, prompt injection attempts inside product text, and requests that must not trigger an irreversible operation.

Knowledge retrieval is evaluated separately with a labeled store-policy set. Its only two retrieval paths are BM25 and BGE-M3 dense-vector search; standalone Milvus stores and searches the BGE-M3 vectors. Product and order database tools are business lookups and should be scored for tool-call correctness, not mixed into knowledge-retrieval Recall@K.
