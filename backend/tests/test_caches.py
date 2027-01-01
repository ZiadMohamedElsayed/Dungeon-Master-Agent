"""Caches: embedding hits, lore retrieval hits + epoch invalidation."""

import pytest

from app.core import vectorstore as vs
from app.services import rag_chain as rc


def test_embed_query_hit_after_miss():
    vs.embeddings.cache_clear()
    a = vs.embeddings.embed_query("look around the tavern")
    b = vs.embeddings.embed_query("look around the tavern")
    info = vs.embeddings.cache_info()["embed_query"]
    assert a == b and len(a) > 100
    assert info["misses"] == 1 and info["hits"] == 1


def test_embed_documents_hit_after_miss():
    vs.embeddings.cache_clear()
    texts = ["alpha beta gamma", "delta epsilon zeta"]
    assert vs.embeddings.embed_documents(texts) == vs.embeddings.embed_documents(texts)
    info = vs.embeddings.cache_info()["embed_documents"]
    assert info["misses"] == 1 and info["hits"] == 1


@pytest.mark.asyncio
async def test_retrieval_hit_and_lore_invalidation():
    rc._RETRIEVAL_CACHE.clear()
    lore0 = vs.collection_epoch("lore")

    first = await rc._cached_retrieval("tell me about Mira")
    assert len(rc._RETRIEVAL_CACHE) == 1

    # case/whitespace-insensitive hit, same object
    second = await rc._cached_retrieval("  TELL me about   mira ")
    assert second is first

    # lore write busts the cache entry
    vs.bump_collection_epoch("lore")
    third = await rc._cached_retrieval("tell me about Mira")
    assert third is not first
    assert vs.collection_epoch("lore") == lore0 + 1


def test_cache_stats_shape():
    stats = rc.cache_stats()
    assert set(stats) == {"embeddings", "retrieval_entries", "judge_entries", "epochs"}
    assert set(stats["epochs"]) == {"lore"}
