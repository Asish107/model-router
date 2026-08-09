import sys
import time
import asyncio
from typing import Dict, Any, Optional, List
import config
from model import AsyncModelClient
from classifier import TaskClassifier
from session_manager import SessionManager
from file_processor import format_prompt_with_attachments


class ModelRouter:
    """
    Asynchronous Model Router.
    Routes incoming prompts to appropriate model tiers ('fast', 'mid', 'frontier'),
    supports session conversation memory, document attachments, and enforces a 1-retry fallback to the 'fast' tier on failure/timeout.
    """

    def __init__(
        self,
        model_client: Optional[AsyncModelClient] = None,
        session_manager: Optional[SessionManager] = None,
    ):
        self.client = model_client or AsyncModelClient()
        self.classifier = TaskClassifier(self.client)
        self.sessions = session_manager or SessionManager()

    async def route_and_execute(
        self,
        prompt: str,
        session_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
        api_key: Optional[str] = None,
        attachments: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """
        Classifies prompt (including attached documents/code), includes session history,
        routes to target model tier, executes call, and retries on 'fast' tier if primary tier fails.
        """
        start_time = time.time()

        # Format effective prompt with attached files
        effective_prompt = format_prompt_with_attachments(prompt, attachments or [])

        # Pick active client (per-request api_key or default client)
        active_client = AsyncModelClient(api_key=api_key) if api_key else self.client
        classifier = TaskClassifier(active_client) if api_key else self.classifier

        # Step 1: Classify task asynchronously
        classification = await classifier.classify(effective_prompt)
        category = classification["category"]

        # Step 2: Determine target tier
        target_tier = config.ROUTING_TABLE.get(category, "fast")
        if target_tier == "frontier" and not config.ENABLE_FRONTIER:
            target_tier = "mid"
        tier_cfg = config.TIER_CONFIGS.get(target_tier, {})
        model_name = tier_cfg.get("model", "unknown")

        # Handle dry-run / unconfigured API key mode
        if not active_client.is_available():
            dry_response = "[Dry Run] OPENROUTER_API_KEY environment variable is not set. Model call skipped."
            if session_id:
                self.sessions.add_message(session_id, "user", effective_prompt)
                self.sessions.add_message(session_id, "assistant", dry_response)
            latency = round(time.time() - start_time, 3)
            return {
                "response": dry_response,
                "category": category,
                "tier": target_tier,
                "model": model_name,
                "fallback_used": False,
                "latency_seconds": latency,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "classification_reasoning": classification.get("reasoning", ""),
                "session_id": session_id,
            }

        # Step 3: Assemble message history from SessionManager
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        history = []
        if session_id:
            history = self.sessions.get_history(session_id)
            messages.extend(history)

        messages.append({"role": "user", "content": effective_prompt})

        # Step 4: Execute call to target tier
        try:
            response = await active_client.call_tier(
                target_tier, messages, max_tokens=config.MAX_OUTPUT_TOKENS
            )
            assistant_content = response["content"]
            fallback_used = False
            primary_error = None
        except Exception as primary_err:
            # Step 5: One-retry fallback to 'fast' tier if primary tier fails or times out
            if target_tier != "fast":
                print(f"[Warning] Call to tier '{target_tier}' failed ({primary_err}). Retrying fallback on 'fast' tier.")
                try:
                    fallback_response = await active_client.call_tier(
                        "fast", messages, max_tokens=config.MAX_OUTPUT_TOKENS
                    )
                    assistant_content = fallback_response["content"]
                    model_name = fallback_response["model"]
                    response = fallback_response
                    fallback_used = True
                    primary_error = str(primary_err)
                except Exception as fallback_err:
                    assistant_content = f"[API Error] Primary tier '{target_tier}' failed ({primary_err}) and fallback tier 'fast' also failed ({fallback_err})."
                    fallback_used = True
                    primary_error = f"{primary_err} | Fallback: {fallback_err}"
                    response = {"content": assistant_content, "model": model_name, "usage": {}}
            else:
                assistant_content = f"[API Error] Call to '{target_tier}' failed: {primary_err}"
                fallback_used = False
                primary_error = str(primary_err)
                response = {"content": assistant_content, "model": model_name, "usage": {}}

        # Save turn to session state if session_id provided
        if session_id:
            self.sessions.add_message(session_id, "user", effective_prompt)
            self.sessions.add_message(session_id, "assistant", assistant_content)

        latency = round(time.time() - start_time, 3)

        res = {
            "response": assistant_content,
            "category": category,
            "tier": target_tier if not fallback_used else "fast",
            "model": model_name,
            "fallback_used": fallback_used,
            "latency_seconds": latency,
            "usage": response.get("usage", {}),
            "classification_reasoning": classification.get("reasoning", ""),
            "session_id": session_id,
        }
        if primary_error:
            res["primary_error"] = primary_error

        return res


async def demo_main():
    print("=" * 60)
    print("Async Model Router CLI Demo")
    print("=" * 60)

    router = ModelRouter()

    if not config.get_openrouter_api_key():
        print("\n[NOTE] OPENROUTER_API_KEY environment variable is not set.")
        print("To make live calls via OpenRouter: export OPENROUTER_API_KEY=your-key\n")

    sample_tasks = [
        "What is the capital of France and what is its population?",
        "Extract the names and email addresses into JSON from this text: Contact Alice at alice@example.com.",
        "Write a Python function to check if a binary tree is balanced.",
        "Analyze the multi-step policy trade-offs of a carbon tax.",
    ]

    for idx, prompt in enumerate(sample_tasks, 1):
        print(f"\n--- Task #{idx} ---")
        print(f"Prompt: {prompt}")
        result = await router.route_and_execute(prompt)
        print(f"Category: {result['category']} | Tier: {result['tier']} | Model: {result['model']}")
        print(f"Response: {result['response']}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    asyncio.run(demo_main())
