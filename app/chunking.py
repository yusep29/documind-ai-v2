from typing import Any


def fixed_size_chunks(pages: list[dict], chunk_size: int, overlap: int) -> list[dict]:
    chunks = []
    for item in pages:
        text = item["text"]
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                boundary = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
                if boundary > start + int(chunk_size * 0.65):
                    end = boundary + 1
            piece = text[start:end].strip()
            if piece:
                chunks.append({"text": piece, "page": item.get("page")})
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks


def recursive_chunks(pages: list[dict], chunk_size: int, overlap: int) -> list[dict]:
    """Recursive character splitting using paragraph, newline, sentence, then space boundaries."""
    separators = ["\n\n", "\n", ". ", "; ", " "]
    output: list[dict[str, Any]] = []

    def split(text: str, sep_index: int = 0) -> list[str]:
        if len(text) <= chunk_size:
            return [text] if text.strip() else []
        if sep_index >= len(separators):
            return [text[i:i + chunk_size] for i in range(0, len(text), max(1, chunk_size - overlap))]
        sep = separators[sep_index]
        parts = text.split(sep)
        if len(parts) == 1:
            return split(text, sep_index + 1)
        result, current = [], ""
        for part in parts:
            candidate = (current + sep + part) if current else part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current.strip():
                    result.extend(split(current, sep_index + 1) if len(current) > chunk_size else [current])
                current = part
        if current.strip():
            result.extend(split(current, sep_index + 1) if len(current) > chunk_size else [current])
        return result

    for item in pages:
        pieces = split(item["text"])
        previous = ""
        for piece in pieces:
            text = (previous[-overlap:] + piece) if previous and overlap else piece
            if text.strip():
                output.append({"text": text.strip(), "page": item.get("page")})
            previous = piece
    return output


def make_chunks(pages: list[dict], chunk_size: int, overlap: int, strategy: str = "fixed") -> list[dict]:
    if strategy == "fixed":
        return fixed_size_chunks(pages, chunk_size, overlap)
    if strategy == "recursive":
        return recursive_chunks(pages, chunk_size, overlap)
    raise ValueError("Strategi chunking harus 'fixed' atau 'recursive'.")
