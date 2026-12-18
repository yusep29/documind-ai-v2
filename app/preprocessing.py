import re


def clean_text(text: str) -> str:
    """Normalize extracted text while preserving sentence meaning and case."""
    text = text.replace("\x00", " ").replace("\ufeff", " ")
    text = re.sub(r"[ \t\r]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize_for_search(text: str) -> list[str]:
    """Simple lowercase tokenizer for lexical/BM25 retrieval."""
    return re.findall(r"[a-z0-9][a-z0-9_.+-]*", text.lower())
