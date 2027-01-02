

import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "ai-engine")
)

import pytest

from document_loader import DocumentChunk
from vector_store import (
    VectorStore,
    cosine_similarity,
    validate_vector,
)

import sqlite3


@pytest.fixture
def store(tmp_path):
    vector_store = VectorStore(tmp_path / "sentinel.db",
                               embedding_model="test-embedding-model",
                               )
    yield vector_store
    vector_store.close()


def test_cosine_similarity():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)


def test_cosine_similarity_rejects_dimension_mismatch():
    with pytest.raises(ValueError, match="dimensions"):
        cosine_similarity([1, 0], [1, 0, 1])


def test_cosine_similarity_handles_zero_vector():
    assert cosine_similarity([0, 0], [1, 0]) == 0.0


@pytest.mark.parametrize(
    "vector",
    [
        [],
        [True, 0.1],
        ["invalid"],
        [float("nan")],
        [float("inf")],
        [float("-inf")],
    ],
)
def test_validate_vector_rejects_invalid_vectors(vector):
    with pytest.raises(ValueError):
        validate_vector(vector)


def test_add_and_search_chunks(store):
    chunks = [
        DocumentChunk("Python security", "security.md", 0),
        DocumentChunk("Kubernetes networking", "kubernetes.md", 0),
        ]

    embeddings = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    store.add_chunks(chunks, embeddings)

    results = store.search([0.9, 0.1], top_k=2)

    assert len(results) == 2
    assert results[0].text == "Python security"
    assert results[0].source == "security.md"
    assert results[0].score > results[1].score


def test_search_returns_empty_for_empty_store(store):
    assert store.search([1.0, 0.0]) == []


def test_add_chunks_rejects_count_mismatch(store):
    chunks = [DocumentChunk("Text", "test.md", 0)]

    with pytest.raises(ValueError, match="count"):
        store.add_chunks(chunks, [])


def test_add_chunks_rejects_dimension_mismatch(store):
    chunks = [
        DocumentChunk("First", "test.md", 0),
        DocumentChunk("Second", "test.md", 1),
    ]

    with pytest.raises(ValueError, match="matching dimensions"):
        store.add_chunks(chunks, [[1.0, 0.0], [1.0, 0.0, 0.0]])


def test_search_rejects_query_dimension_mismatch(store):
    store.add_chunks(
        [DocumentChunk("Text", "test.md", 0)],
        [[1.0, 0.0]],
    )

    with pytest.raises(ValueError, match="dimensions"):
        store.search([1.0, 0.0, 0.0])

def test_rejects_different_embedding_model(tmp_path):
    db_path = tmp_path / "sentinel.db"

    store = VectorStore(
        db_path,
        embedding_model="model-a",
    )

    store.add_chunks(
        [DocumentChunk("Test content", "test.md", 0)],
        [[1.0, 0.0]],
    )
    store.close()

    with pytest.raises(ValueError, match="Embedding model mismatch"):
        VectorStore(
            db_path,
            embedding_model="model-b",
        )

def test_rejects_legacy_database_without_model_metadata(tmp_path):
    db_path = tmp_path / "legacy.db"

    connection = sqlite3.connect(db_path)

    connection.execute("""
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY,
            source TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL,
            embedding TEXT NOT NULL,
            UNIQUE(source, chunk_index)
        )
    """)

    connection.execute("""
        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    """)

    connection.execute(
        "INSERT INTO metadata (key, value) VALUES (?, ?)",
        ("embedding_dimensions", "2"),
    )

    connection.execute(
        """
        INSERT INTO chunks (source, chunk_index, text, embedding)
        VALUES (?, ?, ?, ?)
        """,
        ("test.md", 0, "Legacy content", "[1.0, 0.0]"),
    )

    connection.commit()
    connection.close()

    with pytest.raises(ValueError, match="no model metadata"):
        VectorStore(
            db_path,
            embedding_model="test-embedding-model",
        )


@pytest.mark.parametrize("top_k", [0, -1, 21, True, 1.5])
def test_search_rejects_invalid_top_k(store, top_k):
    with pytest.raises(ValueError, match="top_k"):
        store.search([1.0, 0.0], top_k=top_k)


def test_add_chunks_rejects_incompatible_existing_dimensions(store):
    store.add_chunks(
        [DocumentChunk("First", "test.md", 0)],
        [[1.0, 0.0]],
    )

    with pytest.raises(ValueError, match="stored data"):
        store.add_chunks(
            [DocumentChunk("Second", "test.md", 1)],
            [[1.0, 0.0, 0.0]],
        )





def test_sync_document_removes_stale_chunks(store):
    store.add_chunks(
        [
            DocumentChunk("Old chunk 0", "project.md", 0),
            DocumentChunk("Old chunk 1", "project.md", 1),
            DocumentChunk("Other document", "other.md", 0),
        ],
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
        ],
    )

    store.sync_document(
        "project.md",
        [
            DocumentChunk("Updated chunk", "project.md", 0),
        ],
        [[1.0, 0.0]],
    )

    results = store.search([1.0, 0.0], top_k=5)

    project_results = [
        item for item in results
        if item.source == "project.md"
    ]

    assert len(project_results) == 1
    assert project_results[0].text == "Updated chunk"


def test_sync_document_preserves_other_documents(store):
    store.add_chunks(
        [
            DocumentChunk("Project content", "project.md", 0),
            DocumentChunk("Other content", "other.md", 0),
        ],
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
    )

    store.sync_document(
        "project.md",
        [DocumentChunk("New project content", "project.md", 0)],
        [[1.0, 0.0]],
    )

    results = store.search([0.0, 1.0], top_k=5)

    assert any(
        item.source == "other.md"
        for item in results
    )


def test_sync_document_can_remove_document(store):
    store.add_chunks(
        [DocumentChunk("Content", "project.md", 0)],
        [[1.0, 0.0]],
    )

    store.sync_document("project.md", [], [])

    results = store.search([1.0, 0.0], top_k=5)

    assert not any(
        item.source == "project.md"
        for item in results
    )


def test_sync_document_rejects_wrong_source(store):
    chunks = [
        DocumentChunk("Content", "other.md", 0)
    ]

    with pytest.raises(ValueError, match="synchronized source"):
        store.sync_document(
            "project.md",
            chunks,
            [[1.0, 0.0]],
        )


def test_sync_document_rejects_duplicate_indices(store):
    chunks = [
        DocumentChunk("First", "project.md", 0),
        DocumentChunk("Second", "project.md", 0),
    ]

    with pytest.raises(ValueError, match="unique"):
        store.sync_document(
            "project.md",
            chunks,
            [[1.0, 0.0], [0.0, 1.0]],
        )


def test_sync_document_rejects_embedding_dimension_mismatch(store):
    store.add_chunks(
        [DocumentChunk("Original", "project.md", 0)],
        [[1.0, 0.0]],
    )

    with pytest.raises(ValueError, match="stored data"):
        store.sync_document(
            "project.md",
            [DocumentChunk("Updated", "project.md", 0)],
            [[1.0, 0.0, 0.0]],
        )

    results = store.search([1.0, 0.0], top_k=5)

    assert results[0].text == "Original"


def test_search_uses_deterministic_tie_breaking(store):
    store.add_chunks(
        [
            DocumentChunk("Z content", "z.md", 0),
            DocumentChunk("B content", "b.md", 1),
            DocumentChunk("A content", "a.md", 0),
        ],
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
        ],
    )

    results = store.search([1.0, 0.0], top_k=3)

    assert [
        (item.source, item.chunk_index)
        for item in results
    ] == [
        ("a.md", 0),
        ("b.md", 1),
        ("z.md", 0),
    ]


def test_rejects_invalid_dimension_metadata(tmp_path):
    db_path = tmp_path / "invalid_metadata.db"

    connection = sqlite3.connect(db_path)

    connection.execute("""
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY,
            source TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL,
            embedding TEXT NOT NULL,
            UNIQUE(source, chunk_index)
        )
    """)

    connection.execute("""
        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    """)

    connection.execute(
        "INSERT INTO metadata (key, value) VALUES (?, ?)",
        ("embedding_dimensions", "invalid"),
    )

    connection.commit()
    connection.close()

    with pytest.raises(ValueError, match="dimension metadata"):
        VectorStore(
            db_path,
            embedding_model="test-embedding-model",
        )


def test_rejects_missing_dimension_metadata(tmp_path):
    db_path = tmp_path / "missing_dimension.db"

    connection = sqlite3.connect(db_path)

    connection.execute("""
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY,
            source TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL,
            embedding TEXT NOT NULL,
            UNIQUE(source, chunk_index)
        )
    """)

    connection.execute("""
        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    """)

    connection.execute(
        "INSERT INTO metadata (key, value) VALUES (?, ?)",
        ("embedding_model", "test-embedding-model"),
    )

    connection.execute(
        """
        INSERT INTO chunks
        (source, chunk_index, text, embedding)
        VALUES (?, ?, ?, ?)
        """,
        ("test.md", 0, "Content", "[1.0, 0.0]"),
    )

    connection.commit()
    connection.close()

    with pytest.raises(ValueError, match="no dimension metadata"):
        VectorStore(
            db_path,
            embedding_model="test-embedding-model",
        )

