import re
from dataclasses import dataclass
from typing import Any


@dataclass
class TextChunk:
    text: str
    metadata: dict[str, Any]


class RecursiveTextSplitter:
    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        separators: list[str] | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size phải lớn hơn 0")

        if chunk_overlap < 0:
            raise ValueError("chunk_overlap không được âm")

        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap phải nhỏ hơn chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or [
            "\n# ",
            "\n## ",
            "\n\n",
            "\n",
            ". ",
            "! ",
            "? ",
            "; ",
            ", ",
            " ",
            "",
        ]

    def split_text(self, text: str) -> list[str]:
        if not text:
            return []

        text = self._normalize_text(text)

        if len(text) <= self.chunk_size:
            return [text]

        splits = self._recursive_split(text, self.separators)
        chunks = self._merge_splits(splits)

        return [chunk.strip() for chunk in chunks if chunk.strip()]

    def _normalize_text(self, text: str) -> str:
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text.strip()]

        if not separators:
            return self._hard_split(text)

        separator = separators[0]
        remaining_separators = separators[1:]

        if separator == "":
            return self._hard_split(text)

        parts = self._split_with_separator(text, separator)

        if len(parts) == 1:
            return self._recursive_split(text, remaining_separators)

        final_splits: list[str] = []

        for part in parts:
            part = part.strip()

            if not part:
                continue

            if len(part) <= self.chunk_size:
                final_splits.append(part)
            else:
                final_splits.extend(
                    self._recursive_split(part, remaining_separators)
                )

        return final_splits

    def _split_with_separator(self, text: str, separator: str) -> list[str]:
        if separator in [". ", "! ", "? ", "; ", ", "]:
            raw_parts = text.split(separator)
            return [
                raw_part.strip() + separator.strip()
                for raw_part in raw_parts
                if raw_part.strip()
            ]

        if separator.startswith("\n#"):
            pattern = re.escape(separator)
            parts = re.split(f"(?={pattern})", text)
            return [part.strip() for part in parts if part.strip()]

        parts = text.split(separator)

        if separator in ["\n\n", "\n"]:
            return [part.strip() for part in parts if part.strip()]

        return [part.strip() for part in parts if part.strip()]

    def _merge_splits(self, splits: list[str]) -> list[str]:
        chunks: list[str] = []
        current_parts: list[str] = []
        current_length = 0

        for split in splits:
            split_length = len(split)

            if current_length + split_length + 1 <= self.chunk_size:
                current_parts.append(split)
                current_length += split_length + 1
                continue

            if current_parts:
                chunk = " ".join(current_parts).strip()
                chunks.append(chunk)

                overlap_text = self._get_overlap_text(chunk)
                current_parts = [overlap_text, split] if overlap_text else [split]
                current_length = sum(len(part) for part in current_parts) + len(current_parts)
            else:
                chunks.append(split)
                current_parts = []
                current_length = 0

        if current_parts:
            chunks.append(" ".join(current_parts).strip())

        return chunks

    def _get_overlap_text(self, text: str) -> str:
        if self.chunk_overlap <= 0:
            return ""

        if len(text) <= self.chunk_overlap:
            return text

        overlap = text[-self.chunk_overlap:]

        sentence_boundary = max(
            overlap.rfind(". "),
            overlap.rfind("! "),
            overlap.rfind("? "),
            overlap.rfind("\n"),
        )

        if sentence_boundary != -1:
            return overlap[sentence_boundary + 1 :].strip()

        return overlap.strip()

    def _hard_split(self, text: str) -> list[str]:
        chunks: list[str] = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end].strip()

            if chunk:
                chunks.append(chunk)

            start = end - self.chunk_overlap

            if start < 0:
                start = end

        return chunks


def chunk_document(
    document: dict[str, Any],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[TextChunk]:
    splitter = RecursiveTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    text = document.get("text", "")
    metadata = document.get("metadata", {})

    raw_chunks = splitter.split_text(text)

    chunks: list[TextChunk] = []

    for index, chunk_text in enumerate(raw_chunks):
        chunks.append(
            TextChunk(
                text=chunk_text,
                metadata={
                    **metadata,
                    "chunk_index": index,
                    "chunk_size": len(chunk_text),
                },
            )
        )

    return chunks


def chunk_documents(
    documents: list[dict[str, Any]],
    min_chunk_size: int = 200,
    max_chunk_size: int = 800,
    overlap_size: int = 120,
) -> list[TextChunk]:
    all_chunks: list[TextChunk] = []

    for document in documents:
        try:
            chunks = chunk_document(
                document=document,
                chunk_size=max_chunk_size,
                chunk_overlap=overlap_size,
            )
            all_chunks.extend(chunks)
        except Exception as exc:
            metadata = document.get("metadata", {})
            print(f"[WARN] Không chunk được document {metadata.get('id')}: {exc}")

    return all_chunks