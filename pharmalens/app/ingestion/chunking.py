"""Chunking strategies. Compare them in eval/ to pick the best one."""

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    section: str
    index: int
    strategy: str


def _tokens(text: str) -> list[str]:
    # Whitespace tokens keep tests dependency-free. Swap for tiktoken for exact counts.
    return text.split()


def fixed_size_chunks(text: str, section: str, size: int = 512, overlap: int = 64) -> list[Chunk]:
    """Sliding window over tokens with overlap."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = _tokens(text)
    chunks, start, i = [], 0, 0
    while start < len(words):
        piece = " ".join(words[start : start + size])
        chunks.append(Chunk(piece, section, i, "fixed"))
        i += 1
        start += size - overlap
    return chunks


def section_recursive_chunks(text: str, section: str, size: int = 512) -> list[Chunk]:
    """Split on paragraphs, then sentences, packing pieces up to `size` tokens.

    Keeps clinical statements whole, which tends to improve faithfulness.
    """
    pieces: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(_tokens(para)) <= size:
            pieces.append(para)
        else:
            pieces.extend(s.strip() for s in re.split(r"(?<=[.;])\s+", para) if s.strip())

    chunks, buf, i = [], [], 0
    for piece in pieces:
        if buf and len(_tokens(" ".join(buf + [piece]))) > size:
            chunks.append(Chunk(" ".join(buf), section, i, "section_recursive"))
            i += 1
            buf = []
        buf.append(piece)
    if buf:
        chunks.append(Chunk(" ".join(buf), section, i, "section_recursive"))
    return chunks
