import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ai-engine"))

import config

from vector_store import VectorStore
from rag_pipeline import RAGPipeline


# Each expected result is identified by (source, chunk_index).
EVALUATION_CASES = [
    {"query": "How does Kubernetes RBAC control access?",
     "expected": {("application-security.md", 2)}},

    {"query": "What is authentication?",
     "expected": {("application-security.md", 0)}},

    {"query": "What is authorization and least privilege?",
     "expected": {("application-security.md", 1)}},

    {"query": "Explain DevSecOps security checks in CI/CD.",
     "expected": {("application-security.md", 3)}},

    {"query": "What is Project Sentinel?",
     "expected": {("sentinel-profile.md", 0)}},

    {"query": "Which technologies does Project Sentinel use?",
     "expected": {("sentinel-profile.md", 2)}},

    {"query": "Explain database sharding and replication.",
     "expected": set()},

    {"query": "How does a neural network perform image recognition?",
     "expected": set()},

    {"query": "What permissions do Kubernetes Roles define?",
     "expected": {("application-security.md", 2)}},

    {"query": "How are Kubernetes API permissions assigned?",
     "expected": {("application-security.md", 2)}},

    {"query": "What is Kubernetes NetworkPolicy?",
     "expected": set()},

    {"query": "Explain Docker image layers.",
     "expected": set()},

    {"query": "What is transformer attention?",
     "expected": set()},

    {"query": "Explain database indexing.",
     "expected": set()},
]


def evaluate_case(pipeline, case, top_k=3):
    query = case["query"]
    expected = case["expected"]

    results = pipeline.retrieve(query, top_k=top_k)

    # Preserve ranking order for Precision@1 and Precision@3.
    retrieved = [
        (chunk.source, chunk.chunk_index)
        for chunk in results
    ]

    relevant_found = set(retrieved).intersection(expected)

    # Precision@1: Is the first retrieved chunk relevant?
    precision_at_1 = (
        1.0 if results and retrieved[0] in expected else 0.0
    )

    # Precision@3: Relevant chunks among the top 3 results.
    precision_at_3 = (
        len(set(retrieved[:3]).intersection(expected)) / 3
    )

    # Recall@3 is undefined for queries with no expected relevant chunks.
    recall_at_3 = (
        len(relevant_found) / len(expected)
        if expected
        else None
    )

    print("\n" + "=" * 70)
    print(f"Query: {query}")
    print(f"Expected relevant chunks: {len(expected)}")
    print(f"Retrieved chunks: {len(results)}")

    for rank, chunk in enumerate(results, start=1):
        key = (chunk.source, chunk.chunk_index)

        relevance = (
            "RELEVANT"
            if key in expected
            else "NOT LABELLED RELEVANT"
        )

        print(
            f"\nRank: {rank}"
            f"\nSource: {chunk.source}"
            f"\nChunk: {chunk.chunk_index}"
            f"\nSimilarity: {chunk.score:.4f}"
            f"\nEvaluation: {relevance}"
            f"\nPreview: {chunk.text[:150]}"
        )

    print(f"\nPrecision@1: {precision_at_1:.2f}")
    print(f"Precision@3: {precision_at_3:.2f}")

    if recall_at_3 is not None:
        print(f"Recall@3: {recall_at_3:.2f}")
        print(
            f"Relevant chunks found: "
            f"{len(relevant_found)}/{len(expected)}"
        )
    else:
        print("Recall@3: N/A (no expected relevant chunks)")
        print("Expected result: No relevant chunks")

    return {
        "precision_at_1": precision_at_1,
        "precision_at_3": precision_at_3,
        "recall_at_3": recall_at_3,
    }


def print_summary(metrics):
    print("\n" + "=" * 70)
    print("OVERALL RETRIEVAL EVALUATION")
    print("=" * 70)

    total_cases = len(metrics)

    average_precision_at_1 = (
        sum(item["precision_at_1"] for item in metrics)
        / total_cases
    )

    average_precision_at_3 = (
        sum(item["precision_at_3"] for item in metrics)
        / total_cases
    )

    # Recall is averaged only across queries with relevant chunks.
    recall_values = [
        item["recall_at_3"]
        for item in metrics
        if item["recall_at_3"] is not None
    ]

    average_recall_at_3 = (
        sum(recall_values) / len(recall_values)
        if recall_values
        else 0.0
    )

    print(f"Evaluation queries: {total_cases}")
    print(
        f"Queries with expected relevant chunks: "
        f"{len(recall_values)}"
    )

    print(f"\nAverage Precision@1: {average_precision_at_1:.2f}")
    print(f"Average Precision@3: {average_precision_at_3:.2f}")
    print(f"Average Recall@3:    {average_recall_at_3:.2f}")


def main():
    knowledge_dir = ROOT / "knowledge"

    if not knowledge_dir.is_dir():
        raise FileNotFoundError("Knowledge directory not found.")

    print("Project Sentinel - Retrieval Evaluation")
    print(f"Embedding model: {config.EMBEDDING_MODEL}")
    print(f"Evaluation cases: {len(EVALUATION_CASES)}")

    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = Path(temp_dir) / "retrieval_evaluation.db"

        store = VectorStore(
            db_path,
            embedding_model=config.EMBEDDING_MODEL,
        )

        try:
            pipeline = RAGPipeline(vector_store=store)

            count = pipeline.ingest_directory(knowledge_dir)
            print(f"Knowledge chunks indexed: {count}")

            if count == 0:
                raise RuntimeError(
                    "No knowledge chunks were indexed."
                )

            all_metrics = []

            for case in EVALUATION_CASES:
                result = evaluate_case(
                    pipeline,
                    case,
                    top_k=3,
                )

                all_metrics.append(result)

            print_summary(all_metrics)

        finally:
            store.close()

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
