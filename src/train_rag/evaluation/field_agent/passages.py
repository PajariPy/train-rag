"""The passage of each result that best matches the agent's query, for its result cards.

A card used to show the first `SNIPPET_CHARS` characters of a document. The details that
tell look-alike documents apart (which customer, which date, which cause) are usually
further down, so the agent picked among near-identical openings. Here every shown document
is cut into passages of the same size at natural breaks, and the passage closest to the
agent's query (fine-tuned gte, cosine) goes on the card instead.
"""

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from train_rag.evaluation.field_agent.tools import SNIPPET_CHARS
from train_rag.processing.chunking import RecursiveChunker

# Marks a passage that doesn't start the document.
CUT = "…"


class TextEmbedder(Protocol):
    """Embeds texts as unit vectors (`Embedder`)."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts.

        Args:
            texts: Texts to embed.

        Returns:
            One normalized vector per text, in order.
        """
        ...


class BestPassages:
    """Picks, for each document, the passage closest to a query."""

    def __init__(self, embedder: TextEmbedder, size: int = SNIPPET_CHARS - len(CUT)) -> None:
        """Keep the embedder and the passage size.

        Args:
            embedder: Embeds the query and the passages (the search's own gte).
            size: Maximum characters of a passage: the card's snippet, with room for `CUT`.
        """
        self.embedder = embedder
        self.chunker = RecursiveChunker(size=size, context=0)

    def passages(self, text: str) -> list[str]:
        """Cut a text into passages at natural breaks, whitespace collapsed.

        Args:
            text: A document's text.

        Returns:
            The passages in order; one empty passage for an empty text.
        """
        return [" ".join(piece.split()) for piece in self.chunker.split(text)] or [""]

    def pick(self, query: str, texts: Sequence[str]) -> list[str]:
        """Choose the passage of each text closest to the query.

        All passages are embedded in one call with the query. A passage other than the
        first starts with `CUT`.

        Args:
            query: The agent's search query.
            texts: The shown documents' texts.

        Returns:
            One passage per text, in order.
        """
        split = [self.passages(text) for text in texts]
        flat = [passage for passages in split for passage in passages]
        vectors = np.asarray(self.embedder.embed([query, *flat]), dtype=np.float32)
        similarity = vectors[1:] @ vectors[0]

        chosen, start = [], 0
        for passages in split:
            best = int(np.argmax(similarity[start : start + len(passages)]))
            chosen.append(passages[best] if best == 0 else CUT + passages[best])
            start += len(passages)

        return chosen
