import argparse
import json
from pathlib import Path

from retrieval.hybrid import retrieve_documents


def evaluate_retrieval(dataset, k=5, mode="hybrid"):
    if not dataset:
        return {f"recall@{k}": 0.0, f"precision@{k}": 0.0, "mrr": 0.0}

    recalls, precisions, mrrs = [], [], []
    for item in dataset:
        docs = retrieve_documents(item["question"], k=k, mode=mode)
        hits = [
            idx
            for idx, d in enumerate(docs, start=1)
            if d.metadata.get("source") == item["expected_source"]
            and str(d.metadata.get("page_label")) == str(item["expected_page"])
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
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    data = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    for mode in ("dense", "sparse", "hybrid"):
        print(f"{mode.upper():<7}: {evaluate_retrieval(data, k=args.k, mode=mode)}")


if __name__ == "__main__":
    main()
