import asyncio

import config
from router import ModelRouter


class StubClient:
    def __init__(self):
        self.called_tiers = []

    def is_available(self):
        return True

    async def call_tier(self, tier, messages, **kwargs):
        self.called_tiers.append(tier)
        if kwargs.get("response_format"):
            return {
                "content": '{"category":"complex_reasoning","reasoning":"test"}',
                "usage": {},
            }
        return {"content": "answer", "model": config.TIER_CONFIGS[tier]["model"], "usage": {}}


def test_frontier_category_uses_mid_when_frontier_is_disabled(monkeypatch):
    monkeypatch.setattr(config, "ENABLE_FRONTIER", False)
    stub = StubClient()
    router = ModelRouter(model_client=stub)

    result = asyncio.run(router.route_and_execute("Analyze a complex policy"))

    assert result["category"] == "complex_reasoning"
    assert result["tier"] == "mid"
    assert stub.called_tiers == ["fast", "mid"]
