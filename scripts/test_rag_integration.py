
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ai-engine"))

from vector_store import VectorStore
from rag_pipeline import RAGPipeline

import config


def main():
    knowledge_dir = ROOT / "knowledge"

    if not knowledge_dir.is_dir():
        raise FileNotFoundError("Knowledge directory not found.")

    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = Path(temp_dir) / "sentinel_test.db"

        store = VectorStore(db_path,
                            embedding_model=config.EMBEDDING_MODEL,
                            )

        try:
            pipeline = RAGPipeline(vector_store=store)

            # Step 1: Ingest documents
            count = pipeline.ingest_directory(knowledge_dir)
            print(f"\nIngested chunks: {count}")

            if count == 0:
                raise RuntimeError("No documents were ingested.")

            # Step 2: Retrieve relevant context
            query = "How does Kubernetes RBAC control access?"

            results = pipeline.retrieve(query, top_k=3)

            print(f"\nQuestion: {query}")
            print("\nRetrieved context:")

            for result in results:
                print(
                    f"\nSource: {result.source}"
                    f"\nChunk: {result.chunk_index}"
                    f"\nSimilarity: {result.score:.4f}"
                    f"\nText: {result.text}"
                )

            if not results:
                raise RuntimeError("No relevant chunks retrieved.")

            # Step 3: Generate answer using Qwen
            print("\nGenerating answer with Qwen...")

            response = pipeline.generate_answer(query, top_k=3)

            print("\n--- Sentinel Answer ---")
            print(response["answer"])

            print("\n--- Sources ---")
            for source in response["sources"]:
                print(source)

            print(
                f"\nRetrieved chunks: "
                f"{response['retrieved_chunks']}"
            )

            print("\n--- Inference Metrics ---")
            metrics = response["metrics"]

            for key in (
                "total_duration",
                "load_duration",
                "prompt_eval_count",
                "eval_count",
                "eval_duration",
            ):
                if key in metrics:
                    print(f"{key}: {metrics[key]}")

        finally:
            store.close()


if __name__ == "__main__":
    main()
