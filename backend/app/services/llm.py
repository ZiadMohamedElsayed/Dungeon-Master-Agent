"""Provider connections and runtime model selection.

LiteLLM handles provider translation; this module stores connections (encrypted,
server-side), discovers chat models, and builds the LangChain chat model.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import httpx
import litellm
from cryptography.fernet import Fernet
from langchain_litellm import ChatLiteLLM

from app.core.config import settings


class LLMError(Exception):
    """Base error for model/connection problems."""


class InvalidModelError(LLMError):
    """Requested model or provider is invalid/not connected."""


class NotConfiguredError(LLMError):
    """No LLM provider has been connected yet."""


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    label: str
    litellm_provider: str
    env_key: str = ""
    needs_key: bool = True
    needs_base_url: bool = False
    default_base_url: str = ""


PROVIDERS: dict[str, ProviderSpec] = {
    "gemini": ProviderSpec("gemini", "Google Gemini", "gemini", env_key="GEMINI_API_KEY"),
    "openai": ProviderSpec("openai", "OpenAI", "openai", env_key="OPENAI_API_KEY"),
    "anthropic": ProviderSpec("anthropic", "Anthropic", "anthropic", env_key="ANTHROPIC_API_KEY"),
    "groq": ProviderSpec("groq", "Groq", "groq", env_key="GROQ_API_KEY", default_base_url="https://api.groq.com/openai/v1"),
    "openrouter": ProviderSpec("openrouter", "OpenRouter", "openrouter", env_key="OPENROUTER_API_KEY"),
    "ollama": ProviderSpec(
        "ollama", "Ollama (local)", "ollama",
        needs_key=False, needs_base_url=True, default_base_url="http://localhost:11434",
    ),
    "openai_compatible": ProviderSpec(
        "openai_compatible", "OpenAI-compatible", "openai",
        needs_key=False, needs_base_url=True,
    ),
}


def _store_dir() -> Path:
    path = Path(settings.lore_db_persist_dir).expanduser().resolve().parent
    path.mkdir(parents=True, exist_ok=True)
    return path


def _connections_path() -> Path:
    return _store_dir() / "connections.json"


def _key_path() -> Path:
    return _store_dir() / ".connections.key"


def _fernet() -> Fernet:
    env_key = os.getenv("CONNECTIONS_KEY", "").strip()
    if env_key:
        return Fernet(env_key.encode())
    path = _key_path()
    if path.exists():
        key = path.read_bytes().strip()
    else:
        key = Fernet.generate_key()
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(key)
    return Fernet(key)


def _read_saved() -> dict:
    path = _connections_path()
    if not path.exists():
        return {}
    try:
        return json.loads(_fernet().decrypt(path.read_bytes()))
    except Exception:
        return {}


_CONNECTION_VERSION = 0
_MODEL_CACHE: dict[tuple, ChatLiteLLM] = {}


def connection_version() -> int:
    """Increments whenever saved connections change, invalidating chat clients."""
    return _CONNECTION_VERSION


def _write_saved(data: dict) -> None:
    global _CONNECTION_VERSION
    token = _fernet().encrypt(json.dumps(data).encode())
    path = _connections_path()
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(token)
    os.replace(tmp, path)
    _CONNECTION_VERSION += 1
    _MODEL_CACHE.clear()


def _env_key(spec: ProviderSpec) -> str:
    return os.getenv(spec.env_key, "") if spec.env_key else ""


def _connection_for(spec: ProviderSpec, saved: dict | None = None) -> dict | None:
    saved = _read_saved() if saved is None else saved
    entry = saved.get(spec.id)
    if entry is not None:
        key = (entry.get("api_key") or "").strip()
        if spec.needs_key and not key:
            return None
        return {"api_key": key, "base_url": entry.get("base_url") or None, "source": "saved"}
    key = _env_key(spec).strip()
    if spec.needs_key and not key:
        return None
    if spec.needs_base_url:
        return None
    return {"api_key": key, "base_url": None, "source": "env"}


def _split_model(model: str) -> tuple[ProviderSpec, str]:
    if "/" not in (model or ""):
        raise InvalidModelError("Model must be formatted as 'provider/model'.")
    provider_id, name = model.split("/", 1)
    spec = PROVIDERS.get(provider_id)
    if spec is None or not name.strip():
        raise InvalidModelError(f"Unknown or invalid model '{model}'.")
    return spec, name.strip()


def _model_id(spec: ProviderSpec, raw: str) -> str | None:
    name = (raw or "").strip()
    if not name:
        return None
    prefix = f"{spec.litellm_provider}/"
    if name.startswith(prefix):
        name = name[len(prefix):]
    if not name:
        return None
    return f"{spec.id}/{name}"


_NON_CHAT = (
    "embed", "tts", "image", "audio", "realtime", "whisper", "transcribe",
    "moderation", "rerank", "guard", "lyria", "veo", "robotics",
    "computer-use", "dall-e", "imagen", "sora",
)


def _is_chat_model(spec: ProviderSpec, model_id: str) -> bool:
    name = model_id.split("/", 1)[1]
    lower = model_id.lower()
    if any(word in lower for word in _NON_CHAT):
        return False
    info = None
    for candidate in (model_id, f"{spec.litellm_provider}/{name}", name):
        info = litellm.model_cost.get(candidate)
        if info:
            break
    mode = (info or {}).get("mode")
    return mode == "chat" if mode else True


def _list_http_models(spec: ProviderSpec, api_key: str, base_url: str | None) -> list[str]:
    base = (base_url or spec.default_base_url).rstrip("/")
    if not base:
        return []
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    if spec.id == "ollama":
        resp = httpx.get(f"{base}/api/tags", headers=headers, timeout=10)
        resp.raise_for_status()
        return [m.get("name", "") for m in resp.json().get("models", [])]
    urls = [f"{base}/models"]
    if not base.endswith("/v1"):
        urls.append(f"{base}/v1/models")
    last_exc: Exception | None = None
    for url in urls:
        try:
            resp = httpx.get(url, headers=headers, timeout=10)
            if resp.status_code == 404 and url != urls[-1]:
                continue
            resp.raise_for_status()
            return [m.get("id", "") for m in resp.json().get("data", [])]
        except Exception as exc:
            last_exc = exc
    if last_exc:
        raise last_exc
    return []


def _fetch_raw_models(spec: ProviderSpec, api_key: str, base_url: str | None) -> list[str]:
    # Groq's LiteLLM discovery falls back to a static list even for bad keys;
    # its free /models endpoint validates the key properly.
    if spec.id in ("ollama", "openai_compatible", "groq"):
        return _list_http_models(spec, api_key, base_url)
    return litellm.get_valid_models(
        check_provider_endpoint=True,
        custom_llm_provider=spec.litellm_provider,
        api_key=api_key or None,
        api_base=base_url or None,
    )


async def discover_provider_models(provider_id: str, api_key: str, base_url: str | None) -> list[str]:
    spec = PROVIDERS.get(provider_id)
    if spec is None:
        return []
    try:
        raw = await asyncio.to_thread(_fetch_raw_models, spec, api_key, base_url)
    except Exception:
        return []
    models = {
        mid for item in (raw or [])
        if (mid := _model_id(spec, item)) and _is_chat_model(spec, mid)
    }
    return sorted(models)


async def list_models() -> list[str]:
    saved = _read_saved()
    connections = [
        (spec, conn)
        for spec in PROVIDERS.values()
        if (conn := _connection_for(spec, saved)) is not None
    ]
    if not connections:
        return []
    results = await asyncio.gather(*(
        discover_provider_models(spec.id, conn.get("api_key", ""), conn.get("base_url"))
        for spec, conn in connections
    ))
    return sorted({model for models in results for model in models})


def _pick_default(models: list[str]) -> str | None:
    field_default = type(settings).model_fields["llm_model"].default or ""
    for preferred in ((settings.llm_model or "").strip(), field_default.strip()):
        if not preferred:
            continue
        if preferred in models:
            return preferred
        for model in models:
            if model.split("/", 1)[1] == preferred:
                return model
    stable = [
        model for model in models
        if not any(w in model.lower() for w in ("preview", "experimental", "alpha", "beta"))
    ]
    return (stable or models)[0] if models else None


async def connection_status() -> dict:
    saved = _read_saved()
    providers = []
    for spec in PROVIDERS.values():
        conn = _connection_for(spec, saved)
        providers.append({
            "id": spec.id,
            "label": spec.label,
            "connected": conn is not None,
            "source": conn["source"] if conn else None,
            "needs_key": spec.needs_key,
            "needs_base_url": spec.needs_base_url,
            "default_base_url": spec.default_base_url,
        })
    models = await list_models()
    return {"providers": providers, "models": models, "default": _pick_default(models)}


async def connect_provider(provider_id: str, api_key: str = "", base_url: str = "") -> list[str]:
    spec = PROVIDERS.get(provider_id)
    if spec is None:
        raise ValueError("Unknown provider.")
    key = (api_key or "").strip()
    base = (base_url or spec.default_base_url or "").strip().rstrip("/")
    if spec.needs_key and not key:
        raise ValueError("API key is required.")
    if spec.needs_base_url and not base:
        raise ValueError("Base URL is required.")
    models = await discover_provider_models(spec.id, key, base or None)
    if not models:
        raise ValueError("Could not connect: no models found. Check the key and URL.")
    saved = _read_saved()
    saved[spec.id] = {"api_key": key, "base_url": base or None}
    _write_saved(saved)
    return models


async def disconnect_provider(provider_id: str) -> dict:
    spec = PROVIDERS.get(provider_id)
    if spec is None:
        raise ValueError("Unknown provider.")
    saved = _read_saved()
    saved.pop(spec.id, None)
    _write_saved(saved)
    return await connection_status()


def get_chat_model(
    model: str,
    *,
    temperature: float | None = None,
    streaming: bool = False,
) -> ChatLiteLLM:
    spec, name = _split_model(model)
    conn = _connection_for(spec)
    if conn is None:
        raise InvalidModelError(f"Provider '{spec.id}' is not connected.")
    fingerprint = hashlib.sha256(
        f"{conn.get('api_key') or ''}\0{conn.get('base_url') or ''}".encode()
    ).hexdigest()
    key = (model, temperature, streaming, fingerprint)
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    kwargs = {
        "model": f"{spec.litellm_provider}/{name}",
        "api_key": conn.get("api_key") or "not-needed",
        "request_timeout": 60,
        "streaming": streaming,
    }
    if conn.get("base_url"):
        kwargs["api_base"] = conn["base_url"]
    if temperature is not None:
        kwargs["temperature"] = temperature
    chat = ChatLiteLLM(**kwargs)
    _MODEL_CACHE[key] = chat
    return chat


async def resolve_model(model: str | None = None) -> str:
    if model:
        spec, _ = _split_model(model)
        if _connection_for(spec) is None:
            raise InvalidModelError(f"Provider '{spec.id}' is not connected.")
        return model
    preferred = (settings.llm_model or "").strip()
    if preferred:
        try:
            spec, _ = _split_model(preferred)
            if _connection_for(spec) is not None:
                return preferred
        except InvalidModelError:
            pass
    models = await list_models()
    if models:
        chosen = _pick_default(models)
        if chosen:
            return chosen
    raise NotConfiguredError("No LLM connected. Choose a provider to begin.")
