"""Provider connections: encrypted storage, env fallback, response redaction."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import llm

client = TestClient(app)


@pytest.fixture
def isolated_store(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "_store_dir", lambda: tmp_path)
    return tmp_path


@pytest.mark.asyncio
async def test_connect_encrypts_key_and_hides_it(monkeypatch, isolated_store):
    calls = {}

    async def fake_discover(provider_id, api_key, base_url):
        calls[provider_id] = (api_key, base_url)
        return [f"{provider_id}/model-a"]

    monkeypatch.setattr(llm, "discover_provider_models", fake_discover)

    status = await llm.connect_provider("openai", "sk-secret-123")
    assert status == ["openai/model-a"]
    raw = (isolated_store / "connections.json").read_bytes()
    assert b"sk-secret-123" not in raw
    assert (isolated_store / ".connections.key").stat().st_mode & 0o777 == 0o600

    payload = await llm.connection_status()
    assert "sk-secret-123" not in json.dumps(payload)
    assert any(p["id"] == "openai" and p["connected"] for p in payload["providers"])

    model = llm.get_chat_model("openai/model-a")
    key = getattr(model.api_key, "get_secret_value", lambda: model.api_key)()
    assert model.model == "openai/model-a"
    assert key == "sk-secret-123"

    await llm.disconnect_provider("openai")
    assert llm._read_saved() == {}


@pytest.mark.asyncio
async def test_env_key_is_preconnected(monkeypatch, isolated_store):
    monkeypatch.setenv("GEMINI_API_KEY", "env-secret")
    seen = {}

    async def fake_discover(provider_id, api_key, base_url):
        seen[provider_id] = api_key
        return [f"{provider_id}/gem"]

    monkeypatch.setattr(llm, "discover_provider_models", fake_discover)
    payload = await llm.connection_status()
    assert seen == {"gemini": "env-secret"}
    assert payload["models"] == ["gemini/gem"]
    assert "env-secret" not in json.dumps(payload)
    assert await llm.resolve_model(None) == "gemini/gem"


@pytest.mark.asyncio
async def test_custom_base_url_and_validation(monkeypatch, isolated_store):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    async def fake_discover(provider_id, api_key, base_url):
        if provider_id == "openai_compatible":
            assert base_url == "http://localhost:1234/v1"
            return ["openai_compatible/local-model"]
        raise AssertionError("unexpected discovery")

    monkeypatch.setattr(llm, "discover_provider_models", fake_discover)
    await llm.connect_provider("openai_compatible", "", "http://localhost:1234/v1")
    model = llm.get_chat_model("openai_compatible/local-model")
    assert model.model == "openai/local-model"
    assert model.api_base == "http://localhost:1234/v1"

    with pytest.raises(llm.InvalidModelError):
        await llm.resolve_model("unknown/model")
    with pytest.raises(llm.InvalidModelError):
        llm.get_chat_model("ollama/missing")


def test_chat_model_cached_and_invalidated(monkeypatch, isolated_store):
    monkeypatch.setenv("GEMINI_API_KEY", "env-secret")
    version_before = llm.connection_version()
    first = llm.get_chat_model("gemini/gem", streaming=True)
    assert llm.get_chat_model("gemini/gem", streaming=True) is first
    assert llm.connection_version() >= version_before

    llm._write_saved({})
    assert llm.connection_version() > version_before
    assert llm.get_chat_model("gemini/gem", streaming=True) is not first


@pytest.mark.asyncio
async def test_connections_api_connect_list_disconnect(monkeypatch, isolated_store):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    async def fake_discover(provider_id, api_key, base_url):
        return [f"{provider_id}/model-a"]

    monkeypatch.setattr(llm, "discover_provider_models", fake_discover)
    r = client.post(
        "/connections/",
        json={"provider": "groq", "api_key": "gsk-secret"},
    )
    assert r.status_code == 200
    assert r.json() == {"provider": "groq", "models": ["groq/model-a"]}
    assert "gsk-secret" not in r.text

    listing = client.get("/connections/")
    assert listing.status_code == 200
    data = listing.json()
    assert "groq/model-a" in data["models"]
    assert "gsk-secret" not in listing.text

    removed = client.delete("/connections/groq")
    assert removed.status_code == 200
    assert not any(p["id"] == "groq" and p["connected"] for p in removed.json()["providers"])
    assert not Path(isolated_store / "connections.json").read_bytes().count(b"gsk-secret")

    bad = client.post("/connections/", json={"provider": "groq", "api_key": ""})
    assert bad.status_code == 400
