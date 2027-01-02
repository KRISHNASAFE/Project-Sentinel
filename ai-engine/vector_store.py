import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from document_loader import DocumentChunk

MAX_VECTOR_DIMENSIONS = 4096
MAX_TOP_K = 20


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source: str
    chunk_index: int
    score: float


def validate_vector(vector: list[float]) -> list[float]:
    """Validate and normalize an embedding vector."""

    if not isinstance(vector, list) or not vector:
        raise ValueError("Embedding must be a non-empty list.")

    if len(vector) > MAX_VECTOR_DIMENSIONS:
        raise ValueError("Embedding dimensions exceed the limit.")

    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in vector
    ):
        raise ValueError("Embedding contains invalid values.")

    return [float(value) for value in vector]


def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float],
) -> float:
    """Calculate cosine similarity between two vectors."""

    if len(vector_a) != len(vector_b):
        raise ValueError("Embedding dimensions do not match.")

    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


class VectorStore:
    def __init__(
        self,
        db_path: str | Path,
        embedding_model: str,
    ):
        if (
            not isinstance(embedding_model, str)
            or not embedding_model.strip()
            or len(embedding_model) > 128
        ):
            raise ValueError("Invalid embedding model name.")

        self.embedding_model = embedding_model.strip()
        self.connection = sqlite3.connect(str(db_path))

        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY,
                source TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding TEXT NOT NULL,
                UNIQUE(source, chunk_index)
            )
        """)

        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)

        self.connection.commit()

        try:
            self._validate_model_metadata()
        except Exception:
            self.connection.close()
            raise


    def _validate_model_metadata(self) -> None:
        """Ensure stored embeddings belong to the configured model."""

        metadata = dict(
            self.connection.execute(
                "SELECT key, value FROM metadata"
            ).fetchall()
        )

        chunk_count = self.connection.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]

        stored_model = metadata.get("embedding_model")

        if chunk_count and not stored_model:
            raise ValueError(
                "Existing embeddings have no model metadata. "
                "Verify the model and migrate the database."
            )

        if stored_model and stored_model != self.embedding_model:
            raise ValueError(
                f"Embedding model mismatch: database uses "
                f"'{stored_model}', configured model is "
                f"'{self.embedding_model}'."
            )

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Store document chunks and their corresponding embeddings."""

        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count must match.")

        if not chunks:
            return

        vectors = [validate_vector(vector) for vector in embeddings]

        dimensions = {len(vector) for vector in vectors}

        if len(dimensions) != 1:
            raise ValueError("All embeddings must have matching dimensions.")

        dimension = dimensions.pop()

        existing = self.connection.execute(
            "SELECT value FROM metadata WHERE key = ?",
            ("embedding_dimensions",),
        ).fetchone()

        if existing and int(existing[0]) != dimension:
            raise ValueError("Embedding dimensions do not match stored data.")

        records = [
            (
                chunk.source,
                chunk.chunk_index,
                chunk.text,
                json.dumps(vector, allow_nan=False),
            )
            for chunk, vector in zip(chunks, vectors)
        ]

        with self.connection:
            self.connection.execute(
                """
                INSERT OR REPLACE INTO metadata (key, value)
                VALUES (?, ?)
                """,
                ("embedding_model", self.embedding_model),
                # ("embedding_dimensions", str(dimension)),
            )

            self.connection.execute(
                    """
                    INSERT OR REPLACE INTO metadata (key, value)
                    VALUES (?, ?)
                    """,
                    ("embedding_dimensions", str(dimension)),
                    )



            self.connection.executemany(
                """
                INSERT OR REPLACE INTO chunks
                (source, chunk_index, text, embedding)
                VALUES (?, ?, ?, ?)
                """,
                records,
            )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Return the most similar stored chunks."""

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= MAX_TOP_K
        ):
            raise ValueError("top_k must be between 1 and 20.")

        query = validate_vector(query_embedding)

        stored_dimension = self.connection.execute(
            "SELECT value FROM metadata WHERE key = ?",
            ("embedding_dimensions",),
        ).fetchone()

        if not stored_dimension:
            return []

        if len(query) != int(stored_dimension[0]):
            raise ValueError("Query embedding dimensions do not match.")

        rows = self.connection.execute(
            "SELECT source, chunk_index, text, embedding FROM chunks"
        ).fetchall()

        results = []

        for source, chunk_index, text, embedding_json in rows:
            embedding = json.loads(embedding_json)

            score = cosine_similarity(query, embedding)

            results.append(
                RetrievedChunk(
                    text=text,
                    source=source,
                    chunk_index=chunk_index,
                    score=score,
                )
            )

        return sorted(
            results,
            key=lambda item: item.score,
            reverse=True,
        )[:top_k]

    def close(self) -> None:
        self.connection.close()
