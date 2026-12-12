from __future__ import annotations

from typing import Iterable


class CharTokenizer:
    """Simple character-level tokenizer."""

    def __init__(self, chars: Iterable[str]) -> None:
        unique_chars = sorted(set(chars))
        if not unique_chars:
            raise ValueError("Vocabulary must contain at least one character.")
        self.chars: list[str] = unique_chars
        self.stoi: dict[str, int] = {ch: i for i, ch in enumerate(self.chars)}
        self.itos: dict[int, str] = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        """Build a character vocabulary from a corpus string."""
        return cls(text)

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        """Convert a string into a list of integer token IDs."""
        unknown = {ch for ch in text if ch not in self.stoi}
        if unknown:
            raise ValueError(
                f"Prompt contains characters not in vocabulary: {sorted(unknown)!r}"
            )
        return [self.stoi[ch] for ch in text]

    def decode(self, token_ids: Iterable[int]) -> str:
        """Convert a sequence of integer token IDs back into a string."""
        return "".join(self.itos[int(idx)] for idx in token_ids)

    def to_dict(self) -> dict[str, list[str]]:
        """Serialize vocabulary state for checkpointing."""
        return {"chars": self.chars}

    @classmethod
    def from_dict(cls, data: dict[str, list[str]]) -> CharTokenizer:
        """Restore a CharTokenizer from a checkpoint dictionary."""
        return cls(data["chars"])
