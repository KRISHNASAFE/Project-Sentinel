
import sys
import tempfile
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ai-engine"))

import config

from vector_store import VectorStore
from rag_pipeline import RAGPipeline


# Each expected chunk is identified by (source, chunk_index).
# Labels are manually curated against the current knowledge base.
EVALUATION_CASES = [
    # ---------------------------------------------------------
    # 1. Direct questions (10)
    # ---------------------------------------------------------
    {
        "query": "What is authentication?",
        "category": "direct",
        "answerable": True,
        "expected": {("application-security.md", 0)},
    },
    {
        "query": "What is authorization?",
        "category": "direct",
        "answerable": True,
        "expected": {("application-security.md", 1)},
    },
    {
        "query": "What is Kubernetes RBAC?",
        "category": "direct",
        "answerable": True,
        "expected": {("application-security.md", 2)},
    },
    {
        "query": "What is DevSecOps?",
        "category": "direct",
        "answerable": True,
        "expected": {("application-security.md", 3)},
    },
    {
        "query": "What is Project Sentinel?",
        "category": "direct",
        "answerable": True,
        "expected": {("sentinel-profile.md", 0)},
    },
    {
        "query": "What are the goals of Project Sentinel?",
        "category": "direct",
        "answerable": True,
        "expected": {("sentinel-profile.md", 1)},
    },
    {
        "query": "Which technologies does Project Sentinel use?",
        "category": "direct",
        "answerable": True,
        "expected": {("sentinel-profile.md", 2)},
    },
    {
        "query": "What do Kubernetes Roles define?",
        "category": "direct",
        "answerable": True,
        "expected": {("application-security.md", 2)},
    },
    {
        "query": "What do RoleBindings do in Kubernetes?",
        "category": "direct",
        "answerable": True,
        "expected": {("application-security.md", 2)},
    },
    {
        "query": "Which local language model runtime does Sentinel use?",
        "category": "direct",
        "answerable": True,
        "expected": {("sentinel-profile.md", 2)},
    },

    # ---------------------------------------------------------
    # 2. Paraphrased questions (10)
    # ---------------------------------------------------------
    {
        "query": "How can I verify who a user or service is?",
        "category": "paraphrase",
        "answerable": True,
        "expected": {("application-security.md", 0)},
    },
    {
        "query": "After a user signs in, how is access to resources decided?",
        "category": "paraphrase",
        "answerable": True,
        "expected": {("application-security.md", 1)},
    },
    {
        "query": "How does Kubernetes control which identities can call its API?",
        "category": "paraphrase",
        "answerable": True,
        "expected": {("application-security.md", 2)},
    },
    {
        "query": "How are namespace-level permissions granted to users?",
        "category": "paraphrase",
        "answerable": True,
        "expected": {("application-security.md", 2)},
    },
    {
        "query": "What security practices should be part of a software delivery pipeline?",
        "category": "paraphrase",
        "answerable": True,
        "expected": {("application-security.md", 3)},
    },
    {
        "query": "Describe Sentinel's purpose as a project.",
        "category": "paraphrase",
        "answerable": True,
        "expected": {("sentinel-profile.md", 0)},
    },
    {
        "query": "What is this assistant project intended to help me learn?",
        "category": "paraphrase",
        "answerable": True,
        "expected": {("sentinel-profile.md", 1)},
    },
    {
        "query": "Which programming language and AI tools are in Sentinel's stack?",
        "category": "paraphrase",
        "answerable": True,
        "expected": {("sentinel-profile.md", 2)},
    },
    {
        "query": "What is the difference between a Role and a ClusterRole in Kubernetes?",
        "category": "paraphrase",
        "answerable": True,
        "expected": {("application-security.md", 2)},
    },
    {
        "query": "How does Sentinel run language models without relying on a hosted inference service?",
        "category": "paraphrase",
        "answerable": True,
        "expected": {
            ("sentinel-profile.md", 0),
            ("sentinel-profile.md", 2),
        },
    },

    # ---------------------------------------------------------
    # 3. Multi-concept questions (5)
    # ---------------------------------------------------------
    {
        "query": "Explain authentication, authorization, and how they work together.",
        "category": "multi_concept",
        "answerable": True,
        "expected": {
            ("application-security.md", 0),
            ("application-security.md", 1),
        },
    },
    {
        "query": "How do Kubernetes Roles and RoleBindings work together to grant access?",
        "category": "multi_concept",
        "answerable": True,
        "expected": {("application-security.md", 2)},
    },
    {
        "query": "Which security checks should a DevSecOps pipeline include, and what is the goal of integrating them?",
        "category": "multi_concept",
        "answerable": True,
        "expected": {("application-security.md", 3)},
    },
    {
        "query": "Summarize Sentinel's learning goals and the technologies it uses.",
        "category": "multi_concept",
        "answerable": True,
        "expected": {
            ("sentinel-profile.md", 1),
            ("sentinel-profile.md", 2),
        },
    },
    {
        "query": "Describe Project Sentinel, its RAG approach, and its local model technology.",
        "category": "multi_concept",
        "answerable": True,
        "expected": {
            ("sentinel-profile.md", 0),
            ("sentinel-profile.md", 1),
            ("sentinel-profile.md", 2),
        },
    },

    # ---------------------------------------------------------
    # 4. Ambiguous questions (5)
    # ---------------------------------------------------------
    {
        "query": "Who gets to do what?",
        "category": "ambiguous",
        "answerable": True,
        "expected": {
            ("application-security.md", 1),
            ("application-security.md", 2),
        },
    },
    {
        "query": "How is identity checked before access is allowed?",
        "category": "ambiguous",
        "answerable": True,
        "expected": {
            ("application-security.md", 0),
            ("application-security.md", 1),
        },
    },
    {
        "query": "How are permissions connected to an account in a cluster?",
        "category": "ambiguous",
        "answerable": True,
        "expected": {("application-security.md", 2)},
    },
    {
        "query": "What does this project use to answer questions from its own information?",
        "category": "ambiguous",
        "answerable": True,
        "expected": {
            ("sentinel-profile.md", 0),
            ("sentinel-profile.md", 2),
        },
    },
    {
        "query": "Where should security checks happen during delivery?",
        "category": "ambiguous",
        "answerable": True,
        "expected": {("application-security.md", 3)},
    },

    # ---------------------------------------------------------
    # 5. Out-of-scope questions (10)
    # ---------------------------------------------------------
    {
        "query": "Explain database sharding and replication.",
        "category": "out_of_scope",
        "answerable": False,
        "expected": set(),
    },
    {
        "query": "How does a neural network perform image recognition?",
        "category": "out_of_scope",
        "answerable": False,
        "expected": set(),
    },
    {
        "query": "What is Kubernetes NetworkPolicy and how does it filter traffic?",
        "category": "out_of_scope",
        "answerable": False,
        "expected": set(),
    },
    {
        "query": "Explain Docker image layers and union filesystems.",
        "category": "out_of_scope",
        "answerable": False,
        "expected": set(),
    },
    {
        "query": "What is transformer self-attention?",
        "category": "out_of_scope",
        "answerable": False,
        "expected": set(),
    },
    {
        "query": "How do database indexes improve query performance?",
        "category": "out_of_scope",
        "answerable": False,
        "expected": set(),
    },
    {
        "query": "How does OAuth 2.0 authorization code flow work?",
        "category": "out_of_scope",
        "answerable": False,
        "expected": set(),
    },
    {
        "query": "What is a Kubernetes admission controller?",
        "category": "out_of_scope",
        "answerable": False,
        "expected": set(),
    },
    {
        "query": "Explain Terraform state locking and remote backends.",
        "category": "out_of_scope",
        "answerable": False,
        "expected": set(),
    },
    {
        "query": "How do I fine-tune a large language model with LoRA?",
        "category": "out_of_scope",
        "answerable": False,
        "expected": set(),
    },
]


def validate_evaluation_cases(cases):
    """Fail early if evaluation labels are inconsistent."""
    required_categories = {
        "direct",
        "paraphrase",
        "multi_concept",
        "ambiguous",
        "out_of_scope",
    }

    seen_queries = set()
    observed_categories = set()

    for case in cases:
        query = case.get("query")
        category = case.get("category")
        answerable = case.get("answerable")
        expected = case.get("expected")

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Every evaluation case needs a non-empty query."
            )

        if query in seen_queries:
            raise ValueError(
                f"Duplicate evaluation query: {query}"
            )

        if category not in required_categories:
            raise ValueError(
                f"Unsupported evaluation category: {category}"
            )

        if not isinstance(answerable, bool) or not isinstance(expected, set):
            raise ValueError(
                f"Invalid labels for evaluation query: {query}"
            )

        if answerable != bool(expected):
            raise ValueError(
                f"Answerability and expected chunks disagree: {query}"
            )

        seen_queries.add(query)
        observed_categories.add(category)

    missing = required_categories - observed_categories

    if missing:
        raise ValueError(
            f"Evaluation dataset is missing categories: {sorted(missing)}"
        )


def evaluate_case(pipeline, case, top_k=3):
    query = case["query"]
    expected = case["expected"]

    results = pipeline.retrieve(query, top_k=top_k)

    retrieved = [
        (chunk.source, chunk.chunk_index)
        for chunk in results
    ]

    relevant_found = set(retrieved).intersection(expected)

    # Ranking metrics apply only to answerable questions.
    if case["answerable"]:
        precision_at_1 = (
            1.0 if results and retrieved[0] in expected else 0.0
        )

        precision_at_k = (
            len(set(retrieved[:top_k]).intersection(expected))
            / min(top_k, len(results))
            if results
            else 0.0
        )

        recall_at_k = (
            len(relevant_found) / len(expected)
        )
    else:
        precision_at_1 = None
        precision_at_k = None
        recall_at_k = None

    top1_similarity = results[0].score if results else None

    print("\n" + "=" * 72)
    print(f"Query: {query}")
    print(f"Category: {case['category']}")
    print(f"Expected answerable: {case['answerable']}")
    print(f"Expected relevant chunks: {len(expected)}")
    print(f"Retrieved chunks: {len(results)}")

    for rank, chunk in enumerate(results, start=1):
        key = (chunk.source, chunk.chunk_index)

        relevance = (
            "RELEVANT"
            if key in expected
            else "NOT IN EXPECTED LABELS"
        )

        print(
            f"\nRank: {rank}"
            f"\nSource: {chunk.source}"
            f"\nChunk: {chunk.chunk_index}"
            f"\nSimilarity: {chunk.score:.4f}"
            f"\nEvaluation: {relevance}"
            f"\nPreview: {chunk.text[:150]}"
        )

    if case["answerable"]:
        print(f"\nPrecision@1: {precision_at_1:.2f}")
        print(f"Precision@{top_k}: {precision_at_k:.2f}")
        print(f"Recall@{top_k}: {recall_at_k:.2f}")
        print(
            f"Relevant chunks found: "
            f"{len(relevant_found)}/{len(expected)}"
        )
    else:
        print("\nPrecision/recall: N/A (out-of-scope query)")
        print(
            "Retrieved candidates: "
            f"{len(results)} (no abstention gate is being tested)"
        )

    if top1_similarity is not None:
        print(f"Top-1 similarity: {top1_similarity:.4f}")
    else:
        print("Top-1 similarity: N/A (no results)")

    return {
        "category": case["category"],
        "answerable": case["answerable"],
        "precision_at_1": precision_at_1,
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
        "top1_similarity": top1_similarity,
        "retrieved_count": len(results),
    }


def average(values):
    return mean(values) if values else None


def print_summary(metrics, top_k=3):
    print("\n" + "=" * 72)
    print("OVERALL RETRIEVAL EVALUATION")
    print("=" * 72)

    answerable_metrics = [
        item for item in metrics if item["answerable"]
    ]

    out_of_scope_metrics = [
        item for item in metrics if not item["answerable"]
    ]

    for category in (
        "direct",
        "paraphrase",
        "multi_concept",
        "ambiguous",
        "out_of_scope",
    ):
        category_metrics = [
            item for item in metrics
            if item["category"] == category
        ]

        print(
            f"{category.replace('_', ' ').title():<18}: "
            f"{len(category_metrics)}"
        )

    p1 = average([
        item["precision_at_1"]
        for item in answerable_metrics
    ])

    pk = average([
        item["precision_at_k"]
        for item in answerable_metrics
    ])

    recall = average([
        item["recall_at_k"]
        for item in answerable_metrics
    ])

    print("\nAnswerable-query metrics")
    print(f"Queries evaluated: {len(answerable_metrics)}")

    if p1 is not None:
        print(f"Average Precision@1: {p1:.3f}")

    if pk is not None:
        print(f"Average Precision@{top_k}: {pk:.3f}")

    if recall is not None:
        print(f"Average Recall@{top_k}: {recall:.3f}")

    print(
        "\nOut-of-scope behavior "
        "(retrieval candidates, not answer abstention)"
    )

    print(f"Queries evaluated: {len(out_of_scope_metrics)}")

    candidate_rate = average([
        1.0 if item["retrieved_count"] > 0 else 0.0
        for item in out_of_scope_metrics
    ])

    out_scope_scores = [
        item["top1_similarity"]
        for item in out_of_scope_metrics
        if item["top1_similarity"] is not None
    ]

    answerable_scores = [
        item["top1_similarity"]
        for item in answerable_metrics
        if item["top1_similarity"] is not None
    ]

    if candidate_rate is not None:
        print(
            "Queries returning at least one candidate: "
            f"{candidate_rate:.1%}"
        )

    if out_scope_scores:
        print(
            "Mean out-of-scope top-1 similarity: "
            f"{mean(out_scope_scores):.4f}"
        )
        print(
            "Out-of-scope top-1 similarity range: "
            f"{min(out_scope_scores):.4f} - "
            f"{max(out_scope_scores):.4f}"
        )

    if answerable_scores:
        print(
            "Mean answerable top-1 similarity: "
            f"{mean(answerable_scores):.4f}"
        )

    print(
        "\nNote: this script evaluates retrieval ranking only. "
        "It does not measure whether the RAG pipeline abstains "
        "from answering."
    )


def main():
    knowledge_dir = ROOT / "knowledge"

    if not knowledge_dir.is_dir():
        raise FileNotFoundError(
            "Knowledge directory not found."
        )

    validate_evaluation_cases(EVALUATION_CASES)

    print("Project Sentinel - Retrieval Evaluation")
    print(f"Embedding model: {config.EMBEDDING_MODEL}")
    print(f"Evaluation cases: {len(EVALUATION_CASES)}")
    print(
        "Evaluation database: temporary "
        "(production database untouched)"
    )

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

            print_summary(all_metrics, top_k=3)

        finally:
            store.close()

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()

