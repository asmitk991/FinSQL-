"""Provider-neutral natural language to SQL interface and API adapters."""
from __future__ import annotations
import json
import os
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod

class MissingAPIKeyError(RuntimeError):
    pass

class LLMError(RuntimeError):
    pass

class SQLProvider(ABC):
    @abstractmethod
    def generate_sql(self, question: str, schema: str) -> str: ...

class GeminiProvider(SQLProvider):
    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        self.model = (model or os.getenv("GEMINI_MODEL") or "").strip() or "gemini-2.0-flash"
        if not self.api_key:
            raise MissingAPIKeyError("GEMINI_API_KEY is not set. Add it to your environment or .env file, then restart FinSQL.")

    def generate_sql(self, question: str, schema: str) -> str:
        prompt = f"""You translate financial questions into SQLite SQL. Return only one SQL SELECT statement, without markdown or explanation. Read only the table and columns below. Do not use PRAGMA or other tables. Do not invent columns. Use ISO date strings for date filters.\n\nSchema: {schema}\nQuestion: {question}\nSQL:"""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0}}).encode()
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                data = json.loads(response.read())
            result = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except urllib.error.HTTPError as exc:
            detail = self._extract_error_detail(exc)
            suffix = f" — {detail}" if detail else ""
            raise LLMError(f"Gemini request failed: {exc}{suffix}") from exc
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"Gemini request failed: {exc}") from exc
        result = re.sub(r"^```(?:sql)?\s*|\s*```$", "", result, flags=re.IGNORECASE).strip()
        return result

    @staticmethod
    def _extract_error_detail(exc: urllib.error.HTTPError) -> str:
        """Extract Gemini's JSON error message from an HTTP error response."""
        try:
            body = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            return ""
        if not body:
            return ""
        try:
            parsed = json.loads(body)
        except ValueError:
            return body
        error_obj = parsed.get("error") if isinstance(parsed, dict) else None
        if isinstance(error_obj, dict) and error_obj.get("message"):
            return str(error_obj["message"])
        return body


class OpenAIProvider(SQLProvider):
    """OpenAI Responses API adapter using only the standard library."""

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = (api_key or os.getenv("OPENAI_API_KEY") or "").strip()
        self.model = (model or os.getenv("OPENAI_MODEL") or "").strip() or "gpt-5.4-mini"
        if not self.api_key:
            raise MissingAPIKeyError("OPENAI_API_KEY is not set. Add your OpenAI API key to .env, then restart FinSQL.")

    def generate_sql(self, question: str, schema: str) -> str:
        instructions = (
            "You translate financial questions into SQLite SQL. Return only one SQL SELECT statement, "
            "without markdown or explanation. Read only the table and columns in the schema below. "
            "Do not use PRAGMA or other tables. Do not invent columns. Use ISO date strings for date filters.\n\n"
            f"Schema: {schema}"
        )
        payload = json.dumps({
            "model": self.model,
            "instructions": instructions,
            "input": question,
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                data = json.loads(response.read())
            text_parts = [
                part["text"]
                for item in data.get("output", [])
                for part in item.get("content", [])
                if item.get("type") == "message" and part.get("type") == "output_text" and part.get("text")
            ]
            result = "\n".join(text_parts).strip()
            if not result:
                raise LLMError("OpenAI returned no SQL text. Try rephrasing the question.")
        except urllib.error.HTTPError as exc:
            detail = GeminiProvider._extract_error_detail(exc)
            suffix = f" — {detail}" if detail else ""
            raise LLMError(f"OpenAI request failed: {exc}{suffix}") from exc
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"OpenAI request failed: {exc}") from exc
        return re.sub(r"^```(?:sql)?\s*|\s*```$", "", result, flags=re.IGNORECASE).strip()


def get_provider(name: str | None = None) -> SQLProvider:
    """Build the selected provider. OpenAI is the default; Gemini remains available."""
    selected = (name or os.getenv("LLM_PROVIDER") or "openai").strip().lower()
    if selected == "openai":
        return OpenAIProvider()
    if selected == "gemini":
        return GeminiProvider()
    raise LLMError(f"Unknown LLM_PROVIDER {selected!r}. Choose 'openai' or 'gemini'.")


def provider_label(name: str | None = None) -> str:
    selected = (name or os.getenv("LLM_PROVIDER") or "openai").strip().lower()
    return "Gemini" if selected == "gemini" else "OpenAI"


def provider_key_name(name: str | None = None) -> str:
    selected = (name or os.getenv("LLM_PROVIDER") or "openai").strip().lower()
    return "GEMINI_API_KEY" if selected == "gemini" else "OPENAI_API_KEY"
