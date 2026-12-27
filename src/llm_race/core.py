"""Core logic for LLM Race: race one prompt across OpenAI-compatible providers."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

# name -> (base_url, env var, default model)
PRESETS: dict[str, tuple[str, str, str]] = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-4o-mini"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "openai/gpt-4o-mini"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY", "meta-llama/Llama-3.3-70B-Instruct-Turbo"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY", "mistral-small-latest"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", "deepseek-chat"),
    "cerebras": ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY", "llama-3.3-70b"),
    "sambanova": ("https://api.sambanova.ai/v1", "SAMBANOVA_API_KEY", "Meta-Llama-3.3-70B-Instruct"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", "gemini-2.0-flash"),
}


class ConfigError(Exception):
    pass


@dataclass
class Provider:
    name: str
    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    # USD per 1M tokens; None = unknown (free tiers: set 0)
    price_in: float | None = None
    price_out: float | None = None


@dataclass
class Result:
    provider: str
    model: str
    ok: bool
    error_class: str = ""
    error: str = ""
    ttft_ms: float | None = None
    total_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    tokens_estimated: bool = False
    cost_usd: float | None = None
    output: str = ""

    @property
    def tokens_per_sec(self) -> float | None:
        if self.ok and self.completion_tokens and self.total_ms:
            return self.completion_tokens / (self.total_ms / 1000)
        return None

    def to_dict(self, show_output: bool = False) -> dict:
        d = asdict(self)
        d["tokens_per_sec"] = round(self.tokens_per_sec, 2) if self.tokens_per_sec else None
        if not show_output:
            d.pop("output", None)
        return d


def classify_error(status: int | None, exc: BaseException | None = None) -> str:
    if isinstance(exc, TimeoutError) or (exc is not None and "timed out" in str(exc).lower()):
        return "timeout"
    if status in (401, 403):
        return "auth"
    if status == 429:
        return "rate_limit"
    if status is not None and status >= 500:
        return "server"
    if status is not None:
        return "client"
    return "network"


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


def compute_cost(p: Provider, prompt_tokens: int | None, completion_tokens: int | None) -> float | None:
    if p.price_in is None or p.price_out is None:
        return None
    return ((prompt_tokens or 0) * p.price_in + (completion_tokens or 0) * p.price_out) / 1_000_000


def detect_providers(env: dict | None = None) -> list[Provider]:
    env = os.environ if env is None else env
    out = []
    for name, (url, var, model) in PRESETS.items():
        key = env.get(var, "").strip()
        if key:
            out.append(Provider(name, url, env.get(f"{name.upper()}_MODEL", model), key))
    return out


def parse_provider_spec(spec: str, env: dict | None = None) -> Provider:
    """name=base_url:model  (key from <NAME>_API_KEY env, optional)."""
    env = os.environ if env is None else env
    if "=" not in spec:
        raise ConfigError(f"provider spec must be name=base_url:model, got: {spec!r}")
    name, rest = spec.split("=", 1)
    name = name.strip()
    if ":" not in rest.rsplit("/", 1)[-1]:
        raise ConfigError(f"provider spec must end with :model, got: {spec!r}")
    url, model = rest.rsplit(":", 1)
    if not name or not url.startswith(("http://", "https://")) or not model:
        raise ConfigError(f"invalid provider spec: {spec!r}")
    return Provider(name, url.rstrip("/"), model, env.get(f"{name.upper()}_API_KEY", ""))


def load_config(path: str | Path, env: dict | None = None) -> list[Provider]:
    env = os.environ if env is None else env
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        data = json.loads(text)
    elif path.suffix == ".toml":
        try:
            import tomllib
        except ModuleNotFoundError as e:
            raise ConfigError("TOML config needs Python 3.11+; use JSON on older Python") from e
        data = tomllib.loads(text)
    else:
        raise ConfigError("config must be .toml or .json")
    providers = []
    for entry in data.get("providers", []):
        key = ""
        if entry.get("api_key_env"):
            key = env.get(entry["api_key_env"], "")
        if entry.get("api_key"):
            raise ConfigError("do not put api_key in config; use api_key_env")
        providers.append(Provider(
            name=entry["name"], base_url=entry["base_url"].rstrip("/"),
            model=entry["model"], api_key=key,
            price_in=entry.get("price_in"), price_out=entry.get("price_out"),
        ))
    return providers


def _request(p: Provider, prompt: str, max_tokens: int, timeout: float, stream: bool):
    body = json.dumps({
        "model": p.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": stream,
        **({"stream_options": {"include_usage": True}} if stream else {}),
    }).encode()
    req = urllib.request.Request(
        p.base_url.rstrip("/") + "/chat/completions", data=body, method="POST",
        headers={"Content-Type": "application/json",
                 **({"Authorization": f"Bearer {p.api_key}"} if p.api_key else {})},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def race_one(p: Provider, prompt: str, max_tokens: int = 256,
             timeout: float = 60.0, stream: bool = True) -> Result:
    start = time.perf_counter()
    try:
        resp = _request(p, prompt, max_tokens, timeout, stream)
    except urllib.error.HTTPError as e:
        return Result(p.name, p.model, False, classify_error(e.code),
                      f"HTTP {e.code}", total_ms=(time.perf_counter() - start) * 1000)
    except Exception as e:  # network / timeout
        return Result(p.name, p.model, False, classify_error(None, e), str(e)[:200],
                      total_ms=(time.perf_counter() - start) * 1000)
    ttft = None
    output_parts: list[str] = []
    usage = {}
    try:
        if stream:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices", []):
                    text = (choice.get("delta") or {}).get("content") or ""
                    if text:
                        if ttft is None:
                            ttft = (time.perf_counter() - start) * 1000
                        output_parts.append(text)
        else:
            data = json.loads(resp.read().decode("utf-8", "replace"))
            usage = data.get("usage") or {}
            output_parts.append(data["choices"][0]["message"]["content"] or "")
    except Exception as e:
        return Result(p.name, p.model, False, "bad_response", str(e)[:200],
                      total_ms=(time.perf_counter() - start) * 1000)
    total = (time.perf_counter() - start) * 1000
    output = "".join(output_parts)
    pt = usage.get("prompt_tokens")
    ct = usage.get("completion_tokens")
    estimated = pt is None or ct is None
    if pt is None:
        pt = estimate_tokens(prompt)
    if ct is None:
        ct = estimate_tokens(output)
    return Result(p.name, p.model, True, ttft_ms=ttft, total_ms=total,
                  prompt_tokens=pt, completion_tokens=ct, tokens_estimated=estimated,
                  cost_usd=compute_cost(p, pt, ct), output=output)


def race(providers: list[Provider], prompt: str, max_tokens: int = 256,
         timeout: float = 60.0, stream: bool = True) -> list[Result]:
    with ThreadPoolExecutor(max_workers=max(1, len(providers))) as pool:
        results = list(pool.map(lambda p: race_one(p, prompt, max_tokens, timeout, stream), providers))
    # winners first: ok by total time, then failures
    return sorted(results, key=lambda r: (not r.ok, r.total_ms if r.total_ms is not None else 1e18))
