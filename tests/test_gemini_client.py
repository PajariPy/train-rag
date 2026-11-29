"""Tests for the shared Gemini client: it must time out and retry, never hang."""

import pytest

from train_rag.gemini_client import ATTEMPTS, TIMEOUT_SECONDS, gemini_client


def test_client_times_out_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """The client's requests carry a timeout in milliseconds and a retry budget."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    options = gemini_client()._api_client._http_options

    assert options.timeout == TIMEOUT_SECONDS * 1000
    assert options.retry_options is not None
    assert options.retry_options.attempts == ATTEMPTS
