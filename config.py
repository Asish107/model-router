import os

# Defined task categories
CATEGORIES = [
    "simple_qa",
    "formatting_extraction",
    "summarization_translation",
    "code_generation_debugging",
    "math_logic",
    "complex_reasoning",
    "creative_architecture",
]

# Category definitions to guide the classifier
CATEGORY_DESCRIPTIONS = {
    "simple_qa": "Factual questions, quick explanations, simple definitions, and direct Q&A.",
    "formatting_extraction": "Data parsing, JSON/CSV extraction, reformatting text, converting data structures.",
    "summarization_translation": "Summarizing text, translating between languages, proofreading, rewriting.",
    "code_generation_debugging": "Writing code snippets, fixing bugs, refactoring, code reviews, writing tests.",
    "math_logic": "Mathematical problem solving, algorithmic challenges, formal logic, calculations.",
    "complex_reasoning": "Multi-step logical reasoning, deep root cause analysis, policy analysis, multi-constraint problems.",
    "creative_architecture": "System architecture design, open-ended brainstorming, creative writing, high-level strategy.",
}

# Routing Table: Maps each category to a model tier
ROUTING_TABLE = {
    "simple_qa": "fast",
    "formatting_extraction": "fast",
    "summarization_translation": "fast",
    "code_generation_debugging": "mid",
    "math_logic": "mid",
    "complex_reasoning": "frontier",
    "creative_architecture": "frontier",
}

# Model tier configurations (Verified live OpenRouter model IDs)
TIER_CONFIGS = {
    "fast": {
        "model": "google/gemini-3.5-flash-lite",
        "reasoning_effort": None,
    },
    "mid": {
        "model": "anthropic/claude-sonnet-5",
        "reasoning_effort": None,
    },
    "frontier": {
        "model": "openai/gpt-5.6-sol",
        "reasoning_effort": None,
    },
}

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_TIMEOUT = 30.0  # seconds
MAX_SESSION_HISTORY = 20  # max turns saved per session_id
APP_ENV = os.environ.get("APP_ENV", "development").lower()
MAX_PROMPT_CHARS = int(os.environ.get("MAX_PROMPT_CHARS", "20000"))
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "800"))
RATE_LIMIT_REQUESTS = int(os.environ.get("RATE_LIMIT_REQUESTS", "20"))
RATE_LIMIT_WINDOW_SECONDS = int(os.environ.get("RATE_LIMIT_WINDOW_SECONDS", "60"))
ENABLE_FRONTIER = os.environ.get("ENABLE_FRONTIER", "false").lower() in {"1", "true", "yes"}
PORT = 8000

def get_openrouter_api_key():
    """Retrieve OpenRouter API key from environment variables."""
    return os.environ.get("OPENROUTER_API_KEY", "")


def is_production() -> bool:
    return APP_ENV == "production"
