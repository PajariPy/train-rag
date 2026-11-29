"""Tests for the result cards' best passage: which passage is chosen and how it is marked."""

from collections.abc import Sequence

import numpy as np
from field_agent_fakes import FakeRetriever, FakeRewriter, field_index

from train_rag.evaluation.field_agent.passages import CUT, BestPassages
from train_rag.evaluation.field_agent.searches import AgentSearches
from train_rag.evaluation.field_agent.tools import SNIPPET_CHARS
from train_rag.models.field_agent import ToolCall
from train_rag.models.retrieval import SearchHit

WORDS = ("denver", "refund", "latency", "invoice", "canary")


class WordEmbedder:
    """Embeds a text as the unit vector of the known words it contains."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts by the known words they contain.

        Args:
            texts: Texts to embed.

        Returns:
            One normalized vector per text (a small constant for a text with none).
        """
        vectors = []
        for text in texts:
            vector = np.array([text.lower().count(word) for word in WORDS], dtype=float) + 1e-3
            vectors.append((vector / np.linalg.norm(vector)).tolist())

        return vectors


def paragraph(word: str) -> str:
    """Write a paragraph of about 250 characters about one word."""
    return f"This paragraph talks about {word}. " + "filler words here. " * 12


def test_the_passage_closest_to_the_query_is_chosen_and_marked() -> None:
    """A later passage that matches wins and starts with the cut mark; the start doesn't."""
    picker = BestPassages(WordEmbedder())
    document = "\n\n".join(paragraph(word) for word in ("refund", "invoice", "denver"))

    later, start = picker.pick("call moved for the Denver conference", [document, document[:200]])

    assert later.startswith(CUT)
    assert "denver" in later
    assert len(later) <= SNIPPET_CHARS
    assert not start.startswith(CUT)


def test_an_empty_text_gives_an_empty_passage() -> None:
    """A document without text still gets a (blank) card text."""
    assert BestPassages(WordEmbedder()).pick("refund", [""]) == [""]


class TwoParagraphRetriever(FakeRetriever):
    """Reads every document as a refund paragraph, then a canary paragraph."""

    def read_documents(self, doc_ids: list[str]) -> list[SearchHit]:
        """Return each document with two paragraphs of text.

        Args:
            doc_ids: Dataset ids.

        Returns:
            One hit per id, in order.
        """
        text = "\n\n".join(paragraph(word) for word in ("refund", "canary"))

        return [hit.model_copy(update={"text": text}) for hit in super().read_documents(doc_ids)]


def test_field_search_cards_show_the_best_passage() -> None:
    """With a picker, a field search's card shows the passage instead of the text's start."""
    searches = AgentSearches(
        TwoParagraphRetriever({}, preferred=[]),
        field_index(["m1"]),
        FakeRewriter(),
        BestPassages(WordEmbedder()),
    )

    output, shown = searches.run(
        ToolCall(name="search_fields", args={"query": "canary", "profile": "all"})
    )

    assert shown == ["m1"]
    assert f"text: {CUT}This paragraph talks about canary" in output
