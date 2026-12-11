import pytest
import requests

from utils import llm
from utils.llm import GatewayBackend, LLMError


class FakeResp:
    def __init__(self, status=200, payload=None):
        self.status_code = status
        self._p = payload

    def json(self):
        if self._p is None:
            raise ValueError("no json")
        return self._p


def ok(text):
    return FakeResp(200, {"choices": [{"message": {"content": text}}]})


def test_gateway_returns_stripped_answer_and_sends_openai_format(monkeypatch):
    seen = {}

    def fake_post(url, json, headers, timeout):
        seen.update(url=url, json=json, headers=headers, timeout=timeout)
        return ok("  Paris.  ")

    monkeypatch.setattr(llm.requests, "post", fake_post)
    out = GatewayBackend("https://gw.example/", "k123").generate("capital of France?")
    assert out == "Paris."
    assert seen["url"] == "https://gw.example/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer k123"
    assert seen["json"]["messages"] == [{"role": "user", "content": "capital of France?"}]
    assert seen["json"]["temperature"] == 0


def test_gateway_without_key_sends_no_auth_header(monkeypatch):
    seen = {}
    monkeypatch.setattr(llm.requests, "post",
                        lambda url, json, headers, timeout: seen.update(h=headers) or ok("x"))
    GatewayBackend("https://gw.example").generate("q")
    assert "Authorization" not in seen["h"]


@pytest.mark.parametrize("status,fragment", [(401, "rejected"), (429, "rate limiting"),
                                             (502, "HTTP 502")])
def test_gateway_http_errors_become_readable(monkeypatch, status, fragment):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(status))
    with pytest.raises(LLMError, match=fragment):
        GatewayBackend("https://gw.example").generate("q")


def test_gateway_timeout_and_connection_errors(monkeypatch):
    def boom_timeout(*a, **k):
        raise requests.Timeout()

    def boom_conn(*a, **k):
        raise requests.ConnectionError()

    monkeypatch.setattr(llm.requests, "post", boom_timeout)
    with pytest.raises(LLMError, match="waking up"):
        GatewayBackend("https://gw.example").generate("q")
    monkeypatch.setattr(llm.requests, "post", boom_conn)
    with pytest.raises(LLMError, match="Could not reach"):
        GatewayBackend("https://gw.example").generate("q")


@pytest.mark.parametrize("payload", [{}, {"choices": []}, {"choices": [{"message": {}}]}])
def test_gateway_malformed_response(monkeypatch, payload):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(200, payload))
    with pytest.raises(LLMError, match="unexpected format"):
        GatewayBackend("https://gw.example").generate("q")


def test_error_messages_never_contain_the_key(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(401))
    with pytest.raises(LLMError) as e:
        GatewayBackend("https://gw.example", "SECRET-KEY-VALUE").generate("q")
    assert "SECRET-KEY-VALUE" not in str(e.value)
