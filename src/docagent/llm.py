"""Minimal client for a self-hosted Ollama server. The only network call the agent makes.

The host comes from OLLAMA_URL (default: this machine). Nothing is sent anywhere else.
Responses are cached on disk by a hash of (model digest, prompt, images, schema, options):
re-running an evaluation, or re-scoring after a scorer change, does not call the model
again, and a changed model build (new digest) never reuses old answers.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:11434"


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int | None
    output_tokens: int | None
    latency_s: float
    cache_hit: bool
    cache_key: str


class OllamaClient:
    def __init__(self, url: str | None = None, cache_dir: Path | str | None = "artifacts/cache/llm",
                 timeout_s: int = 600):
        self.url = (url or os.environ.get("OLLAMA_URL") or DEFAULT_URL).rstrip("/")
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.timeout_s = timeout_s
        self._digests: dict[str, str] = {}

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(f"{self.url}{path}", timeout=30) as r:
            return json.load(r)

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(f"{self.url}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return json.load(r)

    def digest(self, model: str) -> str:
        if model not in self._digests:
            tags = {m["name"]: m["digest"] for m in self._get("/api/tags")["models"]}
            if model not in tags:
                raise RuntimeError(f"model {model} is not installed on {self.url}")
            self._digests[model] = tags[model]
        return self._digests[model]

    def describe(self, model: str) -> dict:
        """Recorded with every result: the same model gave different answers on two hosts."""
        return {"host": self.url, "ollama_version": self._get("/api/version")["version"],
                "model": model, "digest": self.digest(model)[:12]}

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        return self._post("/api/embed", {"model": model, "input": texts})["embeddings"]

    def generate(self, model: str, prompt: str, images: list[bytes] = (), schema: dict | None = None,
                 options: dict | None = None) -> LLMResult:
        # Hard limits: without num_predict a looping model generated 23k tokens (7 min) for one tile.
        # num_ctx 8192: prompt + image take ~1.5k tokens, the default 4096 left too little room.
        options = {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 2048, **(options or {})}
        key = hashlib.sha256(json.dumps({
            "digest": self.digest(model), "prompt": prompt, "schema": schema, "options": options,
            "images": [hashlib.sha256(i).hexdigest() for i in images]}, sort_keys=True).encode()).hexdigest()
        cached = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if cached and cached.exists():
            d = json.loads(cached.read_text())
            return LLMResult(d["text"], d["prompt_tokens"], d["output_tokens"], d["latency_s"], True, key)

        body = {"model": model, "prompt": prompt, "stream": False, "options": options, "think": False,
                "images": [base64.b64encode(i).decode() for i in images]}
        if schema:
            body["format"] = schema  # constrained decoding: the answer is valid JSON for this schema
        t0 = time.perf_counter()
        resp = self._post("/api/generate", body)
        result = LLMResult(resp["response"], resp.get("prompt_eval_count"), resp.get("eval_count"),
                           round(time.perf_counter() - t0, 2), False, key)
        if cached:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps({"text": result.text, "prompt_tokens": result.prompt_tokens,
                                          "output_tokens": result.output_tokens,
                                          "latency_s": result.latency_s}))
        return result
