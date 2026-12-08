import argparse
import json
from pathlib import Path

from retrieval.hybrid import retrieve_documents


def evaluate_retrieval(dataset: list[dict], k: int = 5, mode: str = "hybrid") -> dict[str, float]:
    if not dataset:
        return {"recall@k": 0.0, "precision@k": 0.0, "mrr": 0.0}

    recalls, precisions, mrrs = [], [], []
    for item in dataset:
        query = item["question"]
        expected_source = item["expected_source"]
        expected_page = str(item["expected_page"])

        docs = retrieve_documents(query=query, k=k, mode=mode)
        hits = [
            idx
            for idx, d in enumerate(docs, start=1)
            if d.metadata.get("source") == expected_source
            and str(d.metadata.get("page_label")) == expected_page
        ]
        recalls.append(1.0 if hits else 0.0)
        precisions.append(len(hits) / max(len(docs), 1))
        mrrs.append((1.0 / hits[0]) if hits else 0.0)

    n = len(dataset)
    return {
        f"recall@{k}": round(sum(recalls) / n, 4),
        f"precision@{k}": round(sum(precisions) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark Dense vs Sparse vs Hybrid retrieval.")
    parser.add_argument("--dataset", required=True, help="Path to JSON list of {question, expected_source, expected_page}")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    data = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    for mode in ("dense", "sparse", "hybrid"):
        metrics = evaluate_retrieval(data, k=args.k, mode=mode)
        print(f"{mode.upper():<7}: {metrics}")


if __name__ == "__main__":
    main()
