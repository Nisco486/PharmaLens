from dataclasses import dataclass


@dataclass
class StoredChunk:
    """One chunk plus the information needed to search it and cite it."""

    id: str
    text: str
    drug: str
    section: str
    set_id: str

    def search_text(self) -> str:
        """Text used for searching. The drug and section are added because
        the chunk itself often doesn't mention them."""
        return f"{self.drug} {self.section.replace('_', ' ')}: {self.text}"


@dataclass
class RetrievedChunk(StoredChunk):
    score: float
