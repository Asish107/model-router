import config


def test_simple_tasks_use_fast_tier():
    assert config.ROUTING_TABLE["simple_qa"] == "fast"
    assert config.ROUTING_TABLE["formatting_extraction"] == "fast"
    assert config.ROUTING_TABLE["summarization_translation"] == "fast"


def test_specialized_tasks_use_mid_tier():
    assert config.ROUTING_TABLE["code_generation_debugging"] == "mid"
    assert config.ROUTING_TABLE["math_logic"] == "mid"


def test_difficult_tasks_use_frontier_tier():
    assert config.ROUTING_TABLE["complex_reasoning"] == "frontier"
    assert config.ROUTING_TABLE["creative_architecture"] == "frontier"


def test_expected_models_are_configured():
    assert config.TIER_CONFIGS["fast"]["model"] == "google/gemini-3.5-flash-lite"
    assert config.TIER_CONFIGS["mid"]["model"] == "anthropic/claude-sonnet-5"
    assert config.TIER_CONFIGS["frontier"]["model"] == "openai/gpt-5.6-sol"


def test_cost_guardrails_have_bounded_defaults():
    assert 0 < config.MAX_OUTPUT_TOKENS <= 1000
    assert 0 < config.MAX_PROMPT_CHARS <= 20000
    assert 0 < config.MAX_UPLOAD_BYTES <= 5 * 1024 * 1024
    assert 0 < config.RATE_LIMIT_REQUESTS <= 60
    assert config.ENABLE_FRONTIER is False
