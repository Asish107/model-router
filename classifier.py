import json
import re
import asyncio
from typing import Dict, Any, Optional
import config
from model import AsyncModelClient


CLASSIFIER_SYSTEM_PROMPT = """You are an expert AI task classification system.
Your sole job is to analyze the user's prompt and assign it to EXACTLY ONE of the following 7 categories:

1. simple_qa: Factual questions, quick explanations, simple definitions, and direct Q&A.
2. formatting_extraction: Data parsing, JSON/CSV extraction, reformatting text, converting data structures.
3. summarization_translation: Summarizing text, translating between languages, proofreading, rewriting.
4. code_generation_debugging: Writing code snippets, fixing bugs, refactoring, code reviews, writing tests.
5. math_logic: Mathematical problem solving, algorithmic challenges, formal logic, calculations.
6. complex_reasoning: Multi-step logical reasoning, deep root cause analysis, policy analysis, multi-constraint problems.
7. creative_architecture: System architecture design, open-ended brainstorming, creative writing, high-level strategy.

Instructions:
- Output MUST be valid JSON only.
- Include keys "category" and "reasoning".
- "category" MUST be one of: simple_qa, formatting_extraction, summarization_translation, code_generation_debugging, math_logic, complex_reasoning, creative_architecture.

Example response:
{"category": "math_logic", "reasoning": "The user is asking to solve a quadratic equation step by step."}
"""


class TaskClassifier:
    """Classifies user tasks into one of the predefined categories asynchronously using the fast model tier."""

    def __init__(self, model_client: Optional[AsyncModelClient] = None):
        self.client = model_client or AsyncModelClient()

    async def classify(self, prompt: str) -> Dict[str, Any]:
        """
        Asynchronously classifies a user prompt.
        Returns dict with 'category', 'reasoning', 'confidence', and 'tier_used'.
        """
        if not self.client.is_available():
            fallback_category = self._heuristic_fallback(prompt)
            return {
                "category": fallback_category,
                "reasoning": "Fallback classification (API key not provided).",
                "tier_used": "fast",
            }

        messages = [
            {"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        try:
            response = await self.client.call_tier(
                tier="fast",
                messages=messages,
                temperature=0.0,
                max_tokens=150,
                response_format={"type": "json_object"},
            )
            raw_content = response["content"].strip()
            parsed = self._parse_json_response(raw_content)

            category = parsed.get("category", "").lower().strip()
            if category not in config.CATEGORIES:
                matched = [cat for cat in config.CATEGORIES if cat in category]
                category = matched[0] if matched else self._heuristic_fallback(prompt)

            return {
                "category": category,
                "reasoning": parsed.get("reasoning", "Classified via fast tier model."),
                "tier_used": "fast",
                "usage": response.get("usage", {}),
            }
        except Exception as err:
            fallback_cat = self._heuristic_fallback(prompt)
            return {
                "category": fallback_cat,
                "reasoning": f"Classifier call failed ({err}); using heuristic fallback.",
                "tier_used": "fast",
            }

    def _parse_json_response(self, text: str) -> Dict[str, Any]:
        """Extract and parse JSON object from model response."""
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass
            return {}

    def _heuristic_fallback(self, prompt: str) -> str:
        """Heuristic classifier as offline / emergency fallback."""
        lowered = prompt.lower()
        if any(w in lowered for w in ["json", "csv", "extract", "parse", "reformat", "xml", "markdown table", "data structure"]):
            return "formatting_extraction"
        if any(w in lowered for w in ["def ", "class ", "bug", "python", "javascript", "function", "sql", "unit test", "pytest", "refactor"]):
            return "code_generation_debugging"
        if any(w in lowered for w in ["math", "equation", "quadratic", "probability", "derivative", "integral", "logic puzzle", "algebraic"]):
            return "math_logic"
        if any(w in lowered for w in ["summarize", "summary", "translate", "spanish", "french", "proofread"]):
            return "summarization_translation"
        if any(w in lowered for w in ["microservice architecture", "system architecture", "brainstorm", "short story", "fiction"]):
            return "creative_architecture"
        if any(w in lowered for w in ["trade-offs", "tradeoffs", "root cause analysis", "multi-step", "cbdcs", "policy"]):
            return "complex_reasoning"
        return "simple_qa"


def classify(prompt: str, client=None) -> str:
    """Module-level helper function to classify a prompt string."""
    classifier = TaskClassifier()
    res = asyncio.run(classifier.classify(prompt))
    return res["category"]
