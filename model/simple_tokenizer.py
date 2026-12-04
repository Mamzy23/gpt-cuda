import re


def split_text(text: str) -> list[str]:
    """Split text into word and punctuation tokens (whitespace is dropped)."""
    pieces = re.split(r'([,.:;?_!"()\']|--|\s)', text)
    return [p.strip() for p in pieces if p.strip()]
