
import re
from dataclasses import dataclass
from pathlib import Path

MAX_FILE_BYTES = 1_000_000
SUPPORTED_EXTENSIONS = {".md", ".txt"}


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    source: str
    chunk_index: int


def _split_long_section(
    text: str,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """Split a long section while preferring paragraph and word boundaries."""

    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            # Prefer a paragraph boundary.
            boundary = text.rfind("\n\n", start + chunk_size // 2, end)

            # Fall back to a word boundary.
            if boundary == -1:
                boundary = text.rfind(
                    " ",
                    start + chunk_size // 2,
                    end,
                )

            if boundary > start:
                end = boundary

        content = text[start:end].strip()

        if content:
            chunks.append(content)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    return chunks


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[DocumentChunk]:
    """Split text into chunks while preserving Markdown heading hierarchy."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size.")

    text = text.strip()

    if not text:
        return []

    # Split Markdown at headings while retaining each heading.
    sections = re.split(
        r"(?m)(?=^#{1,6}\s+)",
        text,
    )

    chunks = []

    # Each entry contains (heading level, heading text).
    heading_stack = []

    for section in sections:
        section = section.strip()

        if not section:
            continue

        lines = section.splitlines()

        heading_match = (
            re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", lines[0])
            if lines
            else None
        )

        body = section

        if heading_match:
            heading_level = len(heading_match.group(1))
            heading_text = lines[0].strip()

            # Remove headings at the same level or below.
            while (
                heading_stack
                and heading_stack[-1][0] >= heading_level
            ):
                heading_stack.pop()

            heading_stack.append(
                (heading_level, heading_text)
            )

            body = "\n".join(lines[1:]).strip()

        # Include all parent headings in the chunk.
        heading_prefix = "\n".join(
            heading for _, heading in heading_stack
        )

        if heading_prefix:
            heading_prefix += "\n"

        # Do not create a chunk for a heading with no body.
        # Its context will be included in the next subsection.
        if not body:
            continue

        available_size = chunk_size - len(heading_prefix)

        if available_size <= 0:
            raise ValueError(
                f"Heading hierarchy is too long for chunk size in {source}."
            )

        # Keep overlap smaller than the remaining body capacity.
        effective_overlap = min(
            overlap,
            max(0, available_size - 1),
        )

        body_chunks = _split_long_section(
            body,
            chunk_size=available_size,
            overlap=effective_overlap,
        )

        for body_chunk in body_chunks:
            content = f"{heading_prefix}{body_chunk}".strip()

            if content:
                chunks.append(
                    DocumentChunk(
                        text=content,
                        source=source,
                        chunk_index=len(chunks),
                    )
                )

    return chunks


def load_documents(
    directory: str | Path,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[DocumentChunk]:
    """Load supported text files and return their chunks."""

    root = Path(directory).resolve()

    if not root.is_dir():
        raise FileNotFoundError("Knowledge directory does not exist.")

    documents = []

    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        if not path.is_file():
            continue

        resolved_path = path.resolve()

        # Prevent symlinks from escaping the knowledge directory.
        if not resolved_path.is_relative_to(root):
            raise ValueError(
                "Document path escapes knowledge directory."
            )

        if resolved_path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(
                f"Document exceeds 1 MB: {path.name}"
            )

        try:
            text = resolved_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(
                f"Document must use UTF-8 encoding: {path.name}"
            ) from error

        source = resolved_path.relative_to(root).as_posix()

        documents.extend(
            chunk_text(
                text,
                source,
                chunk_size,
                overlap,
            )
        )

    return documents
