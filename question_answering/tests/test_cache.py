from qa.cache import SemanticCache


class FakeRedis:
    def __init__(self):
        self.data = {}

    def scan_iter(self, match="*"):
        prefix = match.rstrip("*")
        return [k for k in self.data if k.startswith(prefix)]

    def mget(self, keys):
        return [self.data.get(k) for k in keys]

    def setex(self, key, ttl, value):
        self.data[key] = value

    def set(self, key, value):
        self.data[key] = value

    def delete(self, *keys):
        removed = 0
        for k in keys:
            if k in self.data:
                del self.data[k]
                removed += 1
        return removed


def test_memory_cache_hit_miss_and_scope():
    cache = SemanticCache(use_redis=False, similarity_threshold=0.90)
    assert cache.backend == "memory"

    emb_attrition = [1.0, 0.0, 0.0]
    emb_similar = [0.99, 0.10, 0.0]
    emb_different = [0.0, 1.0, 0.0]

    cache.store(
        query="What is the attrition rate?",
        query_embedding=emb_attrition,
        response={"found": True, "answer": "Attrition was 12.8%."},
        company_name="HCLTech",
        fiscal_year="2025-26",
    )

    hit = cache.lookup(emb_similar, company_name="HCLTech", fiscal_year="2025-26")
    assert hit is not None
    assert hit["cache_hit"] is True
    assert hit["answer"] == "Attrition was 12.8%."

    # Different filter scope must not collide
    assert cache.lookup(emb_similar, company_name="Infosys", fiscal_year="2025-26") is None
    # Unrelated embedding must miss
    assert cache.lookup(emb_different, company_name="HCLTech", fiscal_year="2025-26") is None


def test_redis_client_store_lookup_and_clear():
    fake_redis = FakeRedis()
    cache = SemanticCache(redis_client=fake_redis, similarity_threshold=0.95)
    assert cache.backend == "redis"

    cache.store("revenue?", [1.0, 0.0], {"found": True, "answer": "INR 100 crore"})
    hit = cache.lookup([1.0, 0.0])
    assert hit is not None and hit["cache_backend"] == "redis"

    assert cache.clear() == 1
    assert cache.lookup([1.0, 0.0]) is None
