import json
import os
import sys
import asyncio
from collections import defaultdict
from typing import Dict, List, Any
import config
from classifier import TaskClassifier, classify


def load_eval_dataset(filepath: str = "eval_data.json") -> List[Dict[str, Any]]:
    """Loads evaluation dataset from JSON file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Evaluation dataset not found at '{filepath}'")
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


async def run_evaluation_async(data_path: str = "eval_data.json"):
    print("=" * 70)
    print("Model Router Classifier Benchmark")
    print("=" * 70)

    dataset = load_eval_dataset(data_path)
    total_samples = len(dataset)
    classifier = TaskClassifier()

    if not config.get_openrouter_api_key():
        print("\n[NOTE] OPENROUTER_API_KEY environment variable is not set.")
        print("Running benchmark using heuristic classifier mode...\n")
    else:
        print(f"\nRunning benchmark on {total_samples} samples using OpenRouter ('fast' tier)...\n")

    correct = 0
    misses = []
    confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for item in dataset:
        sample_id = item.get("id", 0)
        prompt = item.get("prompt") or item.get("task", "")
        expected = item.get("category") or item.get("expected_category", "")

        result = await classifier.classify(prompt)
        predicted = result["category"]

        confusion[expected][predicted] += 1

        if predicted == expected:
            correct += 1
        else:
            misses.append({
                "id": sample_id,
                "prompt": prompt,
                "expected": expected,
                "predicted": predicted,
                "reasoning": result.get("reasoning", "")
            })

    accuracy = (correct / total_samples) * 100 if total_samples > 0 else 0.0

    print("=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"Total Samples: {total_samples}")
    print(f"Correct:       {correct}")
    print(f"Incorrect:     {len(misses)}")
    print(f"Accuracy:      {accuracy:.2f}%\n")

    if misses:
        print("-" * 70)
        print("MISCLASSIFIED EXAMPLES")
        print("-" * 70)
        for miss in misses:
            print(f"ID #{miss['id']}")
            print(f"  Prompt:    {miss['prompt']}")
            print(f"  Expected:  {miss['expected']}")
            print(f"  Predicted: {miss['predicted']}")
            print(f"  Reasoning: {miss['reasoning']}\n")

    print("-" * 70)
    print("CONFUSION BREAKDOWN (Expected -> Predicted)")
    print("-" * 70)
    
    for cat in config.CATEGORIES:
        predictions = confusion[cat]
        cat_total = sum(predictions.values())
        if cat_total == 0:
            continue
        
        details = ", ".join([f"{pred}: {cnt}" for pred, cnt in predictions.items()])
        status = "✓ 100%" if predictions.get(cat, 0) == cat_total else f"✗ {predictions.get(cat, 0)}/{cat_total}"
        print(f"• {cat:<28} [{status:<7}] Breakdown: {details}")

    print("=" * 70)


def run_evaluation():
    asyncio.run(run_evaluation_async())


if __name__ == "__main__":
    run_evaluation()