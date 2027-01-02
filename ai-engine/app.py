import time

import config

from metrics import calculate_metrics, display_metrics
from embedding_client import EmbeddingClient
from ollama_client import OllamaClient, OllamaClientError
from rag_pipeline import RAGPipeline
from vector_store import VectorStore


def main():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    store = VectorStore(config.VECTOR_DB_PATH,
                        embedding_model=config.EMBEDDING_MODEL,
                        )


    pipeline = RAGPipeline(
        vector_store=store,
        embedding_client=EmbeddingClient(),
        ollama_client=OllamaClient(),
    )

    print("================================")
    print("       PROJECT SENTINEL")
    print("       Local AI Assistant")
    print("================================")

    try:
        print("\nLoading knowledge base...")

        count = pipeline.ingest_directory(config.KNOWLEDGE_DIR)

        print(f"Knowledge chunks indexed: {count}")
        print("Sentinel is ready.")

        while True:
            try:
                user_prompt = input("\nYou: ").strip()

            except (KeyboardInterrupt, EOFError):
                print("\nSentinel shutting down.")
                break

            if user_prompt.lower() in ("exit", "quit"):
                print("Sentinel shutting down.")
                break

            if not user_prompt:
                continue

            start_time = time.perf_counter()

            try:
                result = pipeline.generate_answer(
                    user_prompt,
                    top_k=config.RAG_TOP_K,
                )

                elapsed = time.perf_counter() - start_time

                print("\n--- Sentinel Response ---")
                print(result["answer"])

                if result["sources"]:
                    print("\n--- Sources ---")
                    for source in result["sources"]:
                        print(f"- {source}")

                if result["metrics"]:
                    metrics = calculate_metrics(
                        result["metrics"],
                        elapsed,
                    )
                    display_metrics(metrics)

            except ValueError as error:
                print(f"Input error: {error}")

            except OllamaClientError as error:
                print(f"Sentinel error: {error}")

    finally:
        store.close()


if __name__ == "__main__":
    main()
