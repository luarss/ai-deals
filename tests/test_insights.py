from __future__ import annotations

from types import SimpleNamespace

import openai
import pytest
from openai.types.chat import ChatCompletion

try:
    import httpx2 as httpx
except ImportError:
    import httpx
from tollfree import resolve_provider

from src import insights
from src.insights import FALLBACK, extract_brief, generate_insights
from src.models import Changelog


def make_response(content, finish_reason="stop", reasoning_content=None):
    message = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    return ChatCompletion.model_validate(
        {
            "id": "cmpl",
            "object": "chat.completion",
            "created": 0,
            "model": "deepseek-v4-flash",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 500, "total_tokens": 1400},
        }
    )


class FakeCompletions:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def connection_error():
    request = httpx.Request("POST", "https://api.deepseek.com/v1/chat/completions")
    return openai.APIConnectionError(message="boom", request=request)


def fake_provider(name, outcome):
    completions = FakeCompletions(outcome)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    spec = {"name": name, "model": f"{name}-model", "api_key": "k", "client": client}
    return resolve_provider(spec, env={}), completions


@pytest.fixture
def fake_chain(monkeypatch):
    def install(*outcomes_by_name):
        providers, completions = zip(*(fake_provider(name, outcome) for name, outcome in outcomes_by_name))
        monkeypatch.setattr(insights, "insight_chain", lambda api_key: list(providers))
        return completions

    return install


@pytest.fixture
def fake_openai(fake_chain):
    def install(outcome):
        return fake_chain(("deepseek", outcome))[0]

    return install


def run(changelog=None):
    return generate_insights([], changelog or Changelog(first_run=True), "test-key")


def test_returns_stripped_content_on_normal_reply(fake_openai):
    completions = fake_openai(make_response("  Prices fell today. Quiet otherwise.\n"))
    assert run() == "Prices fell today. Quiet otherwise."
    assert completions.calls[0]["max_tokens"] == insights.MAX_TOKENS
    assert completions.calls[0]["model"] == "deepseek-model"
    assert completions.calls[0]["temperature"] == insights.TEMPERATURE


def test_empty_content_with_length_finish_returns_fallback(fake_openai):
    fake_openai(
        make_response("", finish_reason="length", reasoning_content="Let me think " * 200)
    )
    assert run() == FALLBACK


def test_none_content_returns_fallback(fake_openai):
    fake_openai(make_response(None, finish_reason="length"))
    assert run() == FALLBACK


def test_whitespace_content_returns_fallback(fake_openai):
    fake_openai(make_response("   \n\t ", finish_reason="stop"))
    assert run() == FALLBACK


def test_api_exception_returns_fallback(fake_openai):
    fake_openai(RuntimeError("boom"))
    assert run() == FALLBACK


def test_no_provider_keys_returns_fallback(monkeypatch):
    monkeypatch.setattr(insights, "insight_chain", lambda api_key: [])
    assert run() == FALLBACK


def test_falls_back_to_free_provider_when_deepseek_fails(fake_chain):
    deepseek, groq = fake_chain(
        ("deepseek", connection_error()),
        ("groq", make_response("Quiet market today.")),
    )
    assert run() == "Quiet market today."
    assert len(deepseek.calls) == 1
    assert groq.calls[0]["max_tokens"] == insights.MAX_TOKENS


def test_insight_chain_puts_deepseek_first_and_skips_missing_keys(monkeypatch):
    for name in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "CEREBRAS_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "o")
    chain = insights.insight_chain("d")
    assert [provider.name for provider in chain] == ["deepseek", "openrouter"]
    assert chain[0].model == insights.MODEL
    assert chain[0].max_retries == insights.DEEPSEEK_MAX_RETRIES


def test_length_truncation_keeps_only_complete_sentences():
    response = make_response(
        "GPT-5.2 jumped 100%. grok-4-fast-reasoning dropped 82%, from $1.67 to $0.",
        finish_reason="length",
    )
    assert extract_brief(response) == "GPT-5.2 jumped 100%."


def test_length_truncation_without_complete_sentence_returns_fallback(fake_openai):
    fake_openai(make_response("GPT-", finish_reason="length"))
    assert run() == FALLBACK


def test_inline_think_block_is_stripped():
    response = make_response("<think>reasoning here</think>\nMarket was quiet today.")
    assert extract_brief(response) == "Market was quiet today."


def test_unclosed_think_block_yields_fallback(fake_openai):
    fake_openai(make_response("<think>still reasoning when cut off", finish_reason="length"))
    assert run() == FALLBACK
