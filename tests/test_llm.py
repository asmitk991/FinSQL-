import io
import json
import urllib.error
import pytest

from finsql.llm import GeminiProvider, LLMError, MissingAPIKeyError, OpenAIProvider, get_provider


def test_empty_model_env_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "   ")
    provider = GeminiProvider()
    assert provider.model == "gemini-2.0-flash"


def test_http_error_surfaces_gemini_message(monkeypatch):
    payload = json.dumps({"error": {"code": 400, "message": "API key not valid. Please pass a valid API key."}}).encode()
    http_err = urllib.error.HTTPError(
        url="https://example.com",
        code=400,
        msg="Bad Request",
        hdrs=None,
        fp=io.BytesIO(payload),
    )

    def fake_urlopen(*args, **kwargs):
        raise http_err

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = GeminiProvider(api_key="bad-key", model="gemini-2.0-flash")
    with pytest.raises(LLMError, match="HTTP Error 400: Bad Request — API key not valid"):
        provider.generate_sql("What is the average transaction amount?", "transactions(amount REAL)")


def test_http_error_without_body_still_raises_llm_error(monkeypatch):
    http_err = urllib.error.HTTPError(
        url="https://example.com",
        code=400,
        msg="Bad Request",
        hdrs=None,
        fp=None,
    )

    def fake_urlopen(*args, **kwargs):
        raise http_err

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = GeminiProvider(api_key="bad-key", model="gemini-2.0-flash")
    with pytest.raises(LLMError, match="HTTP Error 400: Bad Request"):
        provider.generate_sql("What is the average transaction amount?", "transactions(amount REAL)")


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload


def test_openai_responses_adapter_sends_prompt_and_extracts_sql(monkeypatch):
    payload = json.dumps({"output": [{"type": "message", "content": [{"type": "output_text", "text": "```sql\nSELECT COUNT(*) FROM transactions\n```"}]}]}).encode()
    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"] = req.full_url
        seen["authorization"] = req.get_header("Authorization")
        seen["body"] = json.loads(req.data)
        seen["timeout"] = timeout
        return FakeResponse(payload)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = OpenAIProvider(api_key="test-openai-key")
    sql = provider.generate_sql("How many transactions?", "transactions(transaction_id INTEGER)")

    assert sql == "SELECT COUNT(*) FROM transactions"
    assert seen["url"] == "https://api.openai.com/v1/responses"
    assert seen["authorization"] == "Bearer test-openai-key"
    assert seen["body"]["model"] == "gpt-5.4-mini"
    assert "transactions(transaction_id INTEGER)" in seen["body"]["instructions"]
    assert seen["body"]["input"] == "How many transactions?"


def test_provider_defaults_to_openai_and_requires_openai_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY"):
        get_provider()


def test_provider_can_still_select_gemini(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    assert isinstance(get_provider(), GeminiProvider)
