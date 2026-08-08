import sys
import asyncio
from typing import Dict, Any, Optional, List
import config

try:
    from openai import AsyncOpenAI
except ImportError:
    AsyncOpenAI = None


class AsyncModelClient:
    """Asynchronous wrapper around OpenRouter's OpenAI-compatible API client."""

    def __init__(self, api_key: Optional[str] = None, timeout: float = config.DEFAULT_TIMEOUT):
        self.api_key = api_key or config.get_openrouter_api_key()
        self.timeout = timeout
        if AsyncOpenAI is not None and self.api_key:
            self.client = AsyncOpenAI(
                base_url=config.OPENROUTER_BASE_URL,
                api_key=self.api_key,
                timeout=self.timeout,
            )
        else:
            self.client = None

    def is_available(self) -> bool:
        """Check if client and API key are initialized."""
        return self.client is not None

    async def call_tier(
        self,
        tier: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, Any]] = None,
        custom_timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Asynchronously calls the OpenRouter model for the given tier ('fast', 'mid', 'frontier').
        Returns dict containing 'content', 'model', 'tier', and 'usage'.
        """
        if tier not in config.TIER_CONFIGS:
            raise ValueError(f"Unknown tier '{tier}'. Valid options: {list(config.TIER_CONFIGS.keys())}")

        tier_cfg = config.TIER_CONFIGS[tier]
        model_name = tier_cfg["model"]
        reasoning_effort = tier_cfg.get("reasoning_effort")

        if not self.client:
            raise RuntimeError(
                "AsyncOpenAI client is not initialized. Please set OPENROUTER_API_KEY environment variable."
            )

        kwargs: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
        if response_format:
            kwargs["response_format"] = response_format

        extra_body = {}
        if reasoning_effort:
            extra_body["reasoning_effort"] = reasoning_effort
        if extra_body:
            kwargs["extra_body"] = extra_body

        timeout_val = custom_timeout or self.timeout
        
        # Non-blocking async API call with timeout
        response = await asyncio.wait_for(
            self.client.chat.completions.create(**kwargs),
            timeout=timeout_val
        )

        choice = response.choices[0]
        content = choice.message.content or ""

        usage = {}
        if hasattr(response, "usage") and response.usage:
            usage = {
                "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                "completion_tokens": getattr(response.usage, "completion_tokens", 0),
                "total_tokens": getattr(response.usage, "total_tokens", 0),
            }

        return {
            "content": content,
            "model": model_name,
            "tier": tier,
            "usage": usage,
        }