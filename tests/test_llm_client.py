"""Tests for the LLM client. A fake transport stands in for both providers, so nothing touches the network."""

import json
import logging
from typing import Literal

import httpx
import pytest
from pydantic import BaseModel

from stormlattice.llm import client
from stormlattice.llm.client import LLMConfig, LLMError, brief, cache_key, complete_json, write_briefing
from stormlattice.llm.guardrails import ungrounded_numbers

KEY = "FAKE-KEY-0123456789"
OTHER_KEY = "FAKE-KEY-9876543210"


class Answer(BaseModel):
    level: Literal["green", "amber", "red"]
    note: str


def gemini(tmp_path, api_key=KEY):
    return LLMConfig(provider="gemini", model="gemini-test", api_key=api_key, cache_dir=tmp_path / "llm")


def openrouter(tmp_path, api_key=KEY):
    return LLMConfig(provider="openrouter", model="google/gemini-test", api_key=api_key,
                     cache_dir=tmp_path / "llm")


def gemini_reply(text, status="completed"):
    """A Gemini Interaction body whose model output is `text`."""
    return {"id": "v1_abc", "status": status, "model": "gemini-test",
            "steps": [{"type": "thought", "signature": "x"},
                      {"type": "model_output", "content": [{"type": "text", "text": text}]}]}


def openrouter_reply(text):
    """An OpenRouter chat completion body whose message content is `text`."""
    return {"id": "gen-abc", "model": "google/gemini-test",
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}


class FakeAPI:
    """Stands in for the provider: answers with the queued (status, body) pairs and keeps the requests."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def transport(self):
        def handler(request):
            self.requests.append(request)
            status, body = self.replies.pop(0)
            return httpx.Response(status, json=body)
        return httpx.MockTransport(handler)

    def body(self, i=0):
        return json.loads(self.requests[i].content)


def no_network():
    """A transport that fails the test if anything is sent."""
    def handler(request):
        raise AssertionError(f"unexpected request to {request.url}")
    return httpx.MockTransport(handler)


GOOD = json.dumps({"level": "amber", "note": "storms near the route"})
OVERLOADED = (503, {"error": {"code": 503, "message": "The model is overloaded."}})


def test_gemini_request_and_answer(tmp_path):
    api = FakeAPI((200, gemini_reply(GOOD)))
    out = complete_json("How is the route?", Answer, gemini(tmp_path), system="Be brief.",
                        transport=api.transport())
    assert out == {"level": "amber", "note": "storms near the route"}

    request = api.requests[0]
    assert request.method == "POST"
    assert str(request.url) == "https://generativelanguage.googleapis.com/v1beta/interactions"
    assert request.headers["x-goog-api-key"] == KEY
    assert request.headers["api-revision"] == "2026-05-20"
    assert api.body() == {
        "model": "gemini-test",
        "input": "How is the route?",
        "system_instruction": "Be brief.",
        "response_format": {"type": "text", "mime_type": "application/json",
                            "schema": Answer.model_json_schema()},
        "store": False,
    }


def test_openrouter_request_and_answer(tmp_path):
    api = FakeAPI((200, openrouter_reply(GOOD)))
    out = complete_json("How is the route?", Answer, openrouter(tmp_path), system="Be brief.",
                        transport=api.transport())
    assert out == {"level": "amber", "note": "storms near the route"}

    request = api.requests[0]
    assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert api.body() == {
        "model": "google/gemini-test",
        "messages": [{"role": "system", "content": "Be brief."},
                     {"role": "user", "content": "How is the route?"}],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "Answer", "strict": True,
                                            "schema": Answer.model_json_schema()}},
        "provider": {"require_parameters": True},
        "max_tokens": 2048,
    }


def test_no_system_text_is_left_out_of_the_request(tmp_path):
    api = FakeAPI((200, gemini_reply(GOOD)), (200, openrouter_reply(GOOD)))
    complete_json("a", Answer, gemini(tmp_path), transport=api.transport())
    complete_json("b", Answer, openrouter(tmp_path), transport=api.transport())
    assert "system_instruction" not in api.body(0)
    assert api.body(1)["messages"] == [{"role": "user", "content": "b"}]


def test_second_call_comes_from_the_cache(tmp_path):
    api = FakeAPI((200, gemini_reply(GOOD)))
    first = complete_json("q", Answer, gemini(tmp_path), transport=api.transport())
    second = complete_json("q", Answer, gemini(tmp_path), transport=no_network())
    assert first == second
    assert len(api.requests) == 1


def test_cache_hit_needs_no_key_and_no_provider_match(tmp_path):
    # replay: the cache was filled with Gemini; the replay machine has no key and another provider set
    complete_json("q", Answer, gemini(tmp_path), transport=FakeAPI((200, gemini_reply(GOOD))).transport())
    out = complete_json("q", Answer, openrouter(tmp_path, api_key=""), transport=no_network())
    assert out["level"] == "amber"


def test_cache_file_is_named_by_the_input_hash_and_holds_no_key(tmp_path):
    complete_json("q", Answer, gemini(tmp_path), system="s",
                  transport=FakeAPI((200, gemini_reply(GOOD))).transport())
    files = list((tmp_path / "llm").iterdir())
    assert [f.name for f in files] == [cache_key("q", "s", Answer.model_json_schema()) + ".json"]
    assert KEY not in files[0].read_text()
    assert json.loads(files[0].read_text())["provider"] == "gemini"


def test_cache_key_depends_on_every_part_of_the_input():
    schema = Answer.model_json_schema()
    keys = {cache_key("q", "s", schema), cache_key("q2", "s", schema), cache_key("q", "s2", schema),
            cache_key("q", "s", {"type": "object"})}
    assert len(keys) == 4
    assert cache_key("q", "s", schema) == cache_key("q", "s", dict(reversed(list(schema.items()))))


def test_missing_key_raises_before_any_request(tmp_path):
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        complete_json("q", Answer, gemini(tmp_path, api_key=""), transport=no_network())


def test_unknown_provider_raises(tmp_path):
    llm = LLMConfig(provider="anthropic", model="m", api_key=KEY, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="gemini or openrouter"):
        complete_json("q", Answer, llm, transport=no_network())


@pytest.mark.parametrize("text", ["not json at all",
                                  json.dumps({"level": "purple", "note": "x"}),     # not in the enum
                                  json.dumps({"level": "green"})])                  # missing field
def test_answer_that_does_not_fit_the_schema_raises_and_is_not_cached(tmp_path, text):
    with pytest.raises(LLMError, match="does not fit Answer"):
        complete_json("q", Answer, gemini(tmp_path), transport=FakeAPI((200, gemini_reply(text))).transport())
    assert not (tmp_path / "llm").exists()


def test_gemini_status_other_than_completed_raises(tmp_path):
    api = FakeAPI((200, gemini_reply(GOOD[:10], status="incomplete")))
    with pytest.raises(LLMError, match="incomplete"):
        complete_json("q", Answer, gemini(tmp_path), transport=api.transport())


def test_openrouter_error_inside_a_200_raises(tmp_path):
    api = FakeAPI((200, {"error": {"code": 502, "message": "model is down"}}))
    with pytest.raises(LLMError, match="502: model is down"):
        complete_json("q", Answer, openrouter(tmp_path), transport=api.transport())


def test_openrouter_empty_content_raises(tmp_path):
    api = FakeAPI((200, {"choices": [{"finish_reason": "length", "message": {"content": None}}]}))
    with pytest.raises(LLMError, match="length"):
        complete_json("q", Answer, openrouter(tmp_path), transport=api.transport())


@pytest.mark.parametrize("make", [gemini, openrouter])
def test_key_never_reaches_logs_errors_or_repr(tmp_path, caplog, make):
    caplog.set_level(logging.DEBUG)
    llm = make(tmp_path)
    # a provider that echoes the key back in its error message
    api = FakeAPI((429, {"error": {"code": 429, "message": f"quota exceeded for key {KEY}"}}))
    with pytest.raises(LLMError, match=r"quota exceeded \(429\)") as raised:
        complete_json("q", Answer, llm, transport=api.transport())
    assert "for key [key]" in str(raised.value)     # the provider's body is there, with the key blanked
    assert KEY not in str(raised.value)
    assert "HTTP Request" in caplog.text        # httpx did log the request, so the next line means something
    assert KEY not in caplog.text
    assert KEY not in repr(llm)


def test_network_failure_raises_llm_error_without_the_key(tmp_path):
    calls, slept = [], []

    def handler(request):
        calls.append(request)
        raise httpx.ConnectError("connection refused", request=request)
    with pytest.raises(LLMError, match="request failed") as raised:
        complete_json("q", Answer, gemini(tmp_path), transport=httpx.MockTransport(handler),
                      sleep=slept.append)
    assert len(calls) == 3
    assert slept == [1.0, 2.0]
    assert KEY not in str(raised.value)


def test_dropped_connection_is_asked_again_until_it_answers(tmp_path):
    calls, slept = [], []

    def handler(request):
        calls.append(request)
        if len(calls) < 3:
            raise httpx.ReadError("connection reset by peer", request=request)
        return httpx.Response(200, json=gemini_reply(GOOD))
    out = complete_json("q", Answer, gemini(tmp_path), transport=httpx.MockTransport(handler),
                        sleep=slept.append)
    assert out["level"] == "amber"
    assert len(calls) == 3
    assert slept == [1.0, 2.0]


def test_overloaded_provider_is_asked_again_until_it_answers(tmp_path):
    api, slept = FakeAPI(OVERLOADED, OVERLOADED, (200, gemini_reply(GOOD))), []
    out = complete_json("q", Answer, gemini(tmp_path), transport=api.transport(), sleep=slept.append)
    assert out["level"] == "amber"
    assert len(api.requests) == 3
    assert slept == [1.0, 2.0]      # recorded, not slept: 1 s after the first 503, 2 s after the second


def test_429_is_not_retried(tmp_path):
    api, slept = FakeAPI((429, {"error": {"code": 429, "message": "Resource exhausted"}})), []
    with pytest.raises(LLMError, match=r"gemini quota exceeded \(429\).*Resource exhausted"):
        complete_json("q", Answer, gemini(tmp_path), transport=api.transport(), sleep=slept.append)
    assert len(api.requests) == 1
    assert slept == []


def with_fallback(tmp_path, fallback_key=OTHER_KEY):
    """Gemini as the primary provider, OpenRouter (with its own key) as the fallback."""
    llm = gemini(tmp_path)
    llm.fallback = openrouter(tmp_path, api_key=fallback_key)
    return llm


def test_fallback_answers_after_the_primary_gives_up(tmp_path):
    api, slept = FakeAPI(OVERLOADED, OVERLOADED, OVERLOADED, (200, openrouter_reply(GOOD))), []
    out = complete_json("q", Answer, with_fallback(tmp_path), transport=api.transport(), sleep=slept.append)
    assert out["level"] == "amber"
    assert [r.url.host for r in api.requests] == ["generativelanguage.googleapis.com"] * 3 + ["openrouter.ai"]
    assert api.requests[3].headers["authorization"] == f"Bearer {OTHER_KEY}"
    assert slept == [1.0, 2.0]

    # the cache record names the provider that answered, not the one that was asked first
    record = json.loads(next((tmp_path / "llm").iterdir()).read_text())
    assert (record["provider"], record["model"]) == ("openrouter", "google/gemini-test")
    assert record["generated_utc"].endswith("Z")


def test_fallback_gets_one_request_and_both_failures_are_reported(tmp_path):
    api, slept = FakeAPI(OVERLOADED, OVERLOADED, OVERLOADED, OVERLOADED), []
    with pytest.raises(LLMError, match="gemini returned HTTP 503.*fallback: openrouter returned HTTP 503"):
        complete_json("q", Answer, with_fallback(tmp_path), transport=api.transport(), sleep=slept.append)
    assert len(api.requests) == 4
    assert slept == [1.0, 2.0]


def test_fallback_without_a_key_is_not_tried(tmp_path):
    api = FakeAPI(OVERLOADED, OVERLOADED, OVERLOADED)
    with pytest.raises(LLMError, match="gemini returned HTTP 503"):
        complete_json("q", Answer, with_fallback(tmp_path, fallback_key=""), transport=api.transport(),
                      sleep=lambda seconds: None)
    assert len(api.requests) == 3


FACTS = {"ROUTE-1": "route risk 0.41 for a 15:10 UTC departure",
         "MRMS-1808": "radar frame 18:08 UTC, 3 storms within 20 km of the route"}


def briefing_reply(text):
    return (200, gemini_reply(json.dumps({"briefing": text})))


def test_write_briefing_returns_a_grounded_draft(tmp_path):
    draft = "Route risk is 0.41 for the 15:10 UTC departure [ROUTE-1]. 3 storms lie within 20 km [MRMS-1808]."
    api = FakeAPI(briefing_reply(draft))
    assert write_briefing(FACTS, gemini(tmp_path), transport=api.transport()) == draft
    assert len(api.requests) == 1
    assert api.body()["input"].startswith("FACTS:\n")
    assert "0.41" in api.body()["input"]
    assert api.body()["system_instruction"] == client.BRIEFING_SYSTEM


def test_write_briefing_regenerates_once_after_an_invented_number(tmp_path):
    good = "Route risk is 0.41 [ROUTE-1]."
    api = FakeAPI(briefing_reply("Route risk is about 0.4 [ROUTE-1]."), briefing_reply(good))
    assert write_briefing(FACTS, gemini(tmp_path), transport=api.transport()) == good
    assert len(api.requests) == 2
    assert client.BRIEFING_RETRY_NOTE not in api.body(0)["input"]
    assert client.BRIEFING_RETRY_NOTE in api.body(1)["input"]

    # replay: both drafts are cached, so the same facts give the same briefing with no request
    assert write_briefing(FACTS, gemini(tmp_path, api_key=""), transport=no_network()) == good


def test_write_briefing_falls_back_to_the_template(tmp_path):
    api = FakeAPI(briefing_reply("Risk is 0.4 [ROUTE-1]."), briefing_reply("Risk is 41% [ROUTE-1]."))
    text = write_briefing(FACTS, gemini(tmp_path), transport=api.transport())
    assert len(api.requests) == 2
    assert text == client.template_briefing(FACTS)
    assert "route risk 0.41 for a 15:10 UTC departure [ROUTE-1]" in text
    assert ungrounded_numbers(text, json.dumps(FACTS)) == set()


def test_write_briefing_lets_a_provider_failure_through(tmp_path):
    api, slept = FakeAPI(OVERLOADED, OVERLOADED, OVERLOADED), []
    with pytest.raises(LLMError, match="HTTP 503"):
        write_briefing(FACTS, gemini(tmp_path), transport=api.transport(), sleep=slept.append)
    assert len(api.requests) == 3
    assert slept == [1.0, 2.0]


def test_brief_from_the_llm_names_who_wrote_it_and_when(tmp_path):
    draft = "Route risk is 0.41 for the 15:10 UTC departure [ROUTE-1]. 3 storms lie within 20 km [MRMS-1808]."
    api = FakeAPI(briefing_reply(draft))
    out = brief(FACTS, gemini(tmp_path), transport=api.transport())
    record = json.loads(next((tmp_path / "llm").glob("*.json")).read_text())
    assert out == {"text": draft, "source": "llm", "provider": "gemini", "model": "gemini-test",
                   "generated_utc": record["generated_utc"], "reason": None}
    assert out["generated_utc"].endswith("Z") and len(out["generated_utc"]) == 20

    # replay, on a machine with no key and another provider set: the cached answer is used, and it
    # still names the provider that wrote it and the time it was written
    again = brief(FACTS, openrouter(tmp_path, api_key=""), transport=no_network())
    assert again == out


def test_brief_uses_the_regenerated_draft_when_it_is_grounded(tmp_path):
    good = "Route risk is 0.41 [ROUTE-1]."
    api = FakeAPI(briefing_reply("Route risk is about 0.4 [ROUTE-1]."), briefing_reply(good))
    out = brief(FACTS, gemini(tmp_path), transport=api.transport())
    assert (out["text"], out["source"], out["provider"], out["reason"]) == (good, "llm", "gemini", None)
    assert len(api.requests) == 2


def test_brief_falls_back_to_the_template_when_the_provider_is_overloaded(tmp_path):
    api, slept = FakeAPI(OVERLOADED, OVERLOADED, OVERLOADED), []
    out = brief(FACTS, gemini(tmp_path), transport=api.transport(), sleep=slept.append)
    assert len(api.requests) == 3 and slept == [1.0, 2.0]       # the client's own retries came first
    assert out["source"] == "template" and out["text"] == client.template_briefing(FACTS)
    assert "[ROUTE-1]" in out["text"] and "[MRMS-1808]" in out["text"]      # the same ids as citations
    assert out["reason"] == "LLM unavailable: gemini returned HTTP 503"
    assert out["provider"] is None and out["model"] is None and out["generated_utc"].endswith("Z")


def test_brief_falls_back_to_the_template_after_two_ungrounded_drafts(tmp_path):
    api = FakeAPI(briefing_reply("Risk is 0.4 [ROUTE-1]."), briefing_reply("Risk is 41% [ROUTE-1]."))
    out = brief(FACTS, gemini(tmp_path), transport=api.transport())
    assert len(api.requests) == 2
    assert out["source"] == "template" and out["text"] == client.template_briefing(FACTS)
    assert out["reason"] == client.UNGROUNDED_REASON and out["provider"] is None


def test_brief_without_a_key_is_the_template(tmp_path):
    out = brief(FACTS, gemini(tmp_path, api_key=""), transport=no_network())
    assert out["source"] == "template" and out["reason"] == "no API key" == client.NO_KEY_REASON
    assert out["text"] == client.template_briefing(FACTS)
    # a fallback provider with a key that fails is not "no API key"
    api = FakeAPI(OVERLOADED)
    llm = gemini(tmp_path, api_key="")
    llm.fallback = openrouter(tmp_path, api_key=OTHER_KEY)
    out = brief(FACTS, llm, transport=api.transport())
    assert out["source"] == "template" and out["reason"].startswith("LLM unavailable: no API key for gemini")


def test_load_config_reads_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("STORM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "o-key")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_FALLBACK_PROVIDER", raising=False)

    llm = client.load_config()      # Gemini is the default
    assert (llm.provider, llm.model, llm.api_key) == ("gemini", client.DEFAULT_MODEL["gemini"], "g-key")
    assert llm.cache_dir == tmp_path / "llm"
    assert llm.fallback is None

    monkeypatch.setenv("LLM_PROVIDER", "OpenRouter")
    monkeypatch.setenv("LLM_MODEL", "some/model")
    llm = client.load_config()
    assert (llm.provider, llm.model, llm.api_key) == ("openrouter", "some/model", "o-key")

    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    with pytest.raises(ValueError, match="gemini or openrouter"):
        client.load_config()


def test_load_config_reads_the_fallback_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("STORM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "o-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemini-custom")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "OpenRouter")

    fallback = client.load_config().fallback
    # LLM_MODEL belongs to the primary provider, so the fallback takes its own default
    assert (fallback.provider, fallback.model, fallback.api_key) == (
        "openrouter", client.DEFAULT_MODEL["openrouter"], "o-key")
    assert fallback.cache_dir == tmp_path / "llm"
    assert "o-key" not in repr(client.load_config())

    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "gemini")       # the primary again: nothing to fall back to
    assert client.load_config().fallback is None

    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "anthropic")
    with pytest.raises(ValueError, match="LLM_FALLBACK_PROVIDER"):
        client.load_config()


def test_load_config_without_a_key_still_loads(tmp_path, monkeypatch):
    # replay runs from the cache alone, so a missing key is only an error once a request is needed
    monkeypatch.setenv("STORM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert client.load_config().api_key == ""
