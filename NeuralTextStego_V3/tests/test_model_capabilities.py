import asyncio
from unittest.mock import Mock, AsyncMock

import pytest

from providers.base import TokenCandidate, LogprobsUnsupportedError
from providers.capabilities import probe_model, probe_catalog


def candidates(score=-1):
    return [TokenCandidate(" a", score, 0), TokenCandidate(" b", -2, 1)]


def client(monkeypatch, response=None, error=None):
    provider = Mock(next_token_distribution=AsyncMock(), close=AsyncMock())
    if error:
        provider.next_token_distribution.side_effect = error
    else:
        provider.next_token_distribution.return_value = response or candidates()
    monkeypatch.setattr("providers.capabilities.create_logits_provider", lambda *a, **k: provider)
    return provider


def test_real_scores_confirm_support_and_repeated_answer(monkeypatch):
    provider = client(monkeypatch)
    result = asyncio.run(probe_model("ollama", "example", repeat=True))
    assert result.status == "yes" and result.repeatable is True
    assert provider.next_token_distribution.await_count == 2
    provider.close.assert_awaited_once()


@pytest.mark.parametrize("error,status", [
    (LogprobsUnsupportedError("unsupported"), "no"),
    (RuntimeError("HTTP 401"), "unknown"),
    (RuntimeError("HTTP 429"), "unknown"),
    (RuntimeError("Connection failed"), "unknown"),
])
def test_only_explicit_capability_rejection_is_negative(monkeypatch, error, status):
    provider = client(monkeypatch, error=error)
    assert asyncio.run(probe_model("tooken_club", "example")).status == status
    provider.close.assert_awaited_once()


def test_timeout_is_unknown_and_client_is_closed(monkeypatch):
    provider = client(monkeypatch)

    async def slow(*args, **kwargs):
        await asyncio.sleep(10)

    provider.next_token_distribution.side_effect = slow
    result = asyncio.run(probe_model("ollama", "example", timeout=.01))
    assert result.status == "unknown" and "Тайм-аут" in result.reason
    provider.close.assert_awaited_once()


def test_float_drift_does_not_claim_missing_logprobs(monkeypatch):
    provider = client(monkeypatch)
    provider.next_token_distribution.side_effect = [candidates(), candidates(-1.00001)]
    result = asyncio.run(probe_model("ollama", "example", repeat=True))
    assert result.status == "yes" and result.repeatable is False
    assert "численные" in result.reason


def test_second_probe_failure_preserves_evidence_of_support(monkeypatch):
    provider = client(monkeypatch)
    provider.next_token_distribution.side_effect = [candidates(), RuntimeError("network")]
    result = asyncio.run(probe_model("ollama", "example", repeat=True))
    assert result.status == "yes" and result.repeatable is None


def test_groq_catalog_requires_no_paid_probes(monkeypatch):
    factory = Mock()
    monkeypatch.setattr("providers.capabilities.create_logits_provider", factory)
    progress = []
    results = asyncio.run(probe_catalog("groq", ["a", "b"], progress=lambda done, total: progress.append((done, total))))
    assert set(results) == {"a", "b"} and all(r.status == "no" for r in results.values())
    assert progress[-1] == (2, 2)
    factory.assert_not_called()


def test_catalog_cancellation_propagates_and_closes_clients(monkeypatch):
    provider = client(monkeypatch, error=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(probe_catalog("ollama", ["a"]))
    provider.close.assert_awaited_once()
