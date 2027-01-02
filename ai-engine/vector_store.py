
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
    """Validate an embedding vector and return float values."""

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

        try:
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
            self._validate_model_metadata()

        except Exception:
            self.connection.close()
            raise

    def _validate_model_metadata(self) -> None:
        """Validate stored embedding model and dimension metadata."""

        metadata = dict(
            self.connection.execute(
                "SELECT key, value FROM metadata"
            ).fetchall()
        )

        chunk_count = self.connection.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]

        stored_model = metadata.get("embedding_model")
        stored_dimension = metadata.get("embedding_dimensions")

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

        if chunk_count and not stored_dimension:
            raise ValueError(
                "Existing embeddings have no dimension metadata."
            )

        if stored_dimension is not None:
            try:
                dimension = int(stored_dimension)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "Invalid embedding dimension metadata."
                ) from error

            if not 1 <= dimension <= MAX_VECTOR_DIMENSIONS:
                raise ValueError(
                    "Stored embedding dimensions are outside "
                    "the supported range."
                )

    def _prepare_records(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> tuple[list[tuple], int | None]:
        """Validate chunks and prepare database records."""

        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count must match.")

        if not chunks:
            return [], None

        vectors = [
            validate_vector(vector)
            for vector in embeddings
        ]

        dimensions = {len(vector) for vector in vectors}

        if len(dimensions) != 1:
            raise ValueError(
                "All embeddings must have matching dimensions."
            )

        dimension = dimensions.pop()

        existing = self.connection.execute(
            "SELECT value FROM metadata WHERE key = ?",
            ("embedding_dimensions",),
        ).fetchone()

        if existing and int(existing[0]) != dimension:
            raise ValueError(
                "Embedding dimensions do not match stored data."
            )

        records = []

        for chunk, vector in zip(chunks, vectors):
            if (
                not isinstance(chunk.source, str)
                or not chunk.source.strip()
            ):
                raise ValueError("Document source must not be empty.")

            if (
                isinstance(chunk.chunk_index, bool)
                or not isinstance(chunk.chunk_index, int)
                or chunk.chunk_index < 0
            ):
                raise ValueError("Chunk index must be a non-negative integer.")

            if not isinstance(chunk.text, str):
                raise ValueError("Chunk text must be a string.")

            records.append(
                (
                    chunk.source,
                    chunk.chunk_index,
                    chunk.text,
                    json.dumps(vector, allow_nan=False),
                )
            )

        return records, dimension

    def _store_metadata(self, dimension: int) -> None:
        """Store embedding model and dimension metadata."""

        self.connection.executemany(
            """
            INSERT OR REPLACE INTO metadata (key, value)
            VALUES (?, ?)
            """,
            [
                ("embedding_model", self.embedding_model),
                ("embedding_dimensions", str(dimension)),
            ],
        )

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Store document chunks without removing existing documents."""

        records, dimension = self._prepare_records(
            chunks,
            embeddings,
        )

        if not records:
            return

        with self.connection:
            self._store_metadata(dimension)

            self.connection.executemany(
                """
                INSERT OR REPLACE INTO chunks
                (source, chunk_index, text, embedding)
                VALUES (?, ?, ?, ?)
                """,
                records,
            )

    def sync_document(
        self,
        source: str,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """
        Replace the complete stored chunk set for one document.

        Other document sources remain unchanged.
        Passing empty chunks and embeddings removes the document.
        """

        if (
            not isinstance(source, str)
            or not source.strip()
        ):
            raise ValueError("Document source must not be empty.")

        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count must match.")

        if any(chunk.source != source for chunk in chunks):
            raise ValueError(
                "All chunks must belong to the synchronized source."
            )

        indices = [chunk.chunk_index for chunk in chunks]

        if len(indices) != len(set(indices)):
            raise ValueError("Chunk indices must be unique per document.")

        records, dimension = self._prepare_records(
            chunks,
            embeddings,
        )

        with self.connection:
            self.connection.execute(
                "DELETE FROM chunks WHERE source = ?",
                (source,),
            )

            if records:
                self._store_metadata(dimension)

                self.connection.executemany(
                    """
                    INSERT INTO chunks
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
            raise ValueError(
                "Query embedding dimensions do not match."
            )

        rows = self.connection.execute(
            """
            SELECT source, chunk_index, text, embedding
            FROM chunks
            """
        ).fetchall()

        results = []

        for source, chunk_index, text, embedding_json in rows:
            embedding = validate_vector(
                json.loads(embedding_json)
            )

            if len(embedding) != len(query):
                raise ValueError(
                    "Stored embedding dimensions do not match metadata."
                )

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
            key=lambda item: (
                -item.score,
                item.source,
                item.chunk_index,
            ),
        )[:top_k]

    def list_sources(self) -> list[str]:
        """Return all distinct document sources in the vector store."""

        rows = self.connection.execute(
                "SELECT DISTINCT source FROM chunks ORDER BY source"
            ).fetchall()

        return [row[0] for row in rows]


    def close(self) -> None:
        """Close the database connection."""

        self.connection.close()

