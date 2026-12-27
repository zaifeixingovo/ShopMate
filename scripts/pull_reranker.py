from __future__ import annotations

from fastembed.rerank.cross_encoder import TextCrossEncoder

from shopmate.config import rag_config


def main() -> None:
    config = rag_config()
    model = TextCrossEncoder(
        model_name=str(config["reranker_model"]),
        cache_dir=str(config["reranker_cache_dir"]),
        threads=4,
    )
    scores = list(
        model.rerank(
            "退货政策是什么？",
            ["签收后7天内可申请退货。", "普通快递运费为8元。"],
        )
    )
    if len(scores) != 2:
        raise RuntimeError("Reranker warm-up returned an unexpected score count")
    print(f"Reranker ready: {config['reranker_model']}; cached at {config['reranker_cache_dir']}")


if __name__ == "__main__":
    main()
