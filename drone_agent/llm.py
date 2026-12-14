"""Minimal Gemini client over REST (no SDK dependency), with an on-disk cache and graceful fallback.

Set GEMINI_API_KEY (free key from Google AI Studio). Optional GEMINI_MODEL overrides the model.
If no key is set or the call fails, callers fall back to deterministic templates, so the app never breaks.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import requests

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MODELS = ["gemini-2.5-flash", "gemini-flash-latest", "gemini-2.0-flash"]
CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "llm_cache.json"
_lock = threading.Lock()


class LLMError(RuntimeError):
    pass


def api_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def available() -> bool:
    return bool(api_key())


class Gemini:
    def __init__(self, model: str | None = None, timeout: int = 60):
        self.models = [model or os.environ.get("GEMINI_MODEL")] if (model or os.environ.get("GEMINI_MODEL")) else DEFAULT_MODELS
        self.timeout = timeout
        self.active_model: str | None = None
        self._cache = self._load_cache()

    # ------------------------------------------------------------ cache
    def _load_cache(self) -> dict:
        try:
            return json.loads(CACHE_PATH.read_text())
        except Exception:
            return {}

    def _save_cache(self):
        with _lock:
            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            CACHE_PATH.write_text(json.dumps(self._cache, indent=1))

    @staticmethod
    def cache_key(*parts) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:24]

    def cached(self, key: str):
        return self._cache.get(key)

    # ------------------------------------------------------------ raw call
    def _post(self, body: dict) -> dict:
        key = api_key()
        if not key:
            raise LLMError("GEMINI_API_KEY not set")
        last_err = None
        models = [self.active_model] if self.active_model else self.models
        for model in models:
            for attempt in range(3):
                try:
                    r = requests.post(API.format(model=model), json=body, timeout=self.timeout,
                                      headers={"x-goog-api-key": key, "Content-Type": "application/json"})
                except requests.RequestException as e:
                    last_err = str(e); time.sleep(1.5 * (attempt + 1)); continue
                if r.status_code == 200:
                    self.active_model = model
                    return r.json()
                last_err = f"{model}: HTTP {r.status_code} {r.text[:300]}"
                if r.status_code in (429, 500, 503):
                    time.sleep(2.0 * (attempt + 1)); continue
                break   # 400/403/404: try next model
        raise LLMError(last_err or "unknown error")

    def generate(self, prompt: str, system: str | None = None, json_mode: bool = False,
                 cache_key: str | None = None, temperature: float = 0.3) -> str:
        if cache_key and cache_key in self._cache:
            return self._cache[cache_key]
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": temperature}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"
        data = self._post(body)
        text = "".join(p.get("text", "") for p in data["candidates"][0]["content"].get("parts", []))
        if cache_key:
            self._cache[cache_key] = text
            self._save_cache()
        return text

    def chat_with_tools(self, messages: list[dict], tools: list[dict], dispatch, system: str,
                        max_steps: int = 6) -> tuple[str, list[dict]]:
        """Run a function-calling loop. `messages` is Gemini `contents`. Returns (answer, tool_trace)."""
        contents = list(messages)
        trace = []
        for _ in range(max_steps):
            body = {"contents": contents, "systemInstruction": {"parts": [{"text": system}]},
                    "tools": [{"functionDeclarations": tools}], "generationConfig": {"temperature": 0.2}}
            data = self._post(body)
            content = data["candidates"][0].get("content", {"role": "model", "parts": []})
            parts = content.get("parts", [])
            calls = [p["functionCall"] for p in parts if "functionCall" in p]
            if not calls:
                return "".join(p.get("text", "") for p in parts).strip(), trace
            contents.append(content)          # keep the model turn verbatim (incl. thought signatures)
            responses = []
            for c in calls:
                try:
                    result = dispatch(c["name"], c.get("args", {}) or {})
                except Exception as e:      # tool errors are returned to the model, not raised
                    result = {"error": str(e)}
                trace.append({"tool": c["name"], "args": c.get("args", {}), "result_preview": str(result)[:300]})
                responses.append({"functionResponse": {"name": c["name"], "response": {"result": result}}})
            contents.append({"role": "user", "parts": responses})
        return "I could not finish reasoning within the step limit; try a narrower question.", trace
