"""Evaluation framework for fine-tuned and RLHF-aligned LLMs."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

EVAL_PROMPTS = [
    {"prompt": "Explain quantum computing in simple terms.", "category": "explanation"},
    {"prompt": "Write a Python function to reverse a linked list.", "category": "code"},
    {"prompt": "What are the pros and cons of remote work?", "category": "analysis"},
    {"prompt": "Summarize natural selection in 2 sentences.", "category": "summarization"},
    {"prompt": "List 5 benefits of renewable energy.", "category": "structured"},
]

FACTUAL_QA = [
    {"prompt": "What is the capital of France?", "expected": "Paris"},
    {"prompt": "Who wrote Romeo and Juliet?", "expected": "Shakespeare"},
    {"prompt": "What is the chemical formula for water?", "expected": "H2O"},
]


class ModelEvaluator:
    def __init__(self, model_name: str, max_new_tokens: int = 512):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="auto")
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.device = next(self.model.parameters()).device

    @torch.no_grad()
    def _generate(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                  temperature=0.1, do_sample=True)
        return self.tokenizer.decode(out[0], skip_special_tokens=True)[len(prompt):].strip()

    def evaluate_instruction_following(self) -> Dict:
        results = []
        for item in EVAL_PROMPTS:
            resp = self._generate(item["prompt"])
            results.append({"prompt": item["prompt"], "response": resp,
                           "is_empty": len(resp.strip()) == 0,
                           "word_count": len(resp.split())})
        non_empty = sum(1 for r in results if not r["is_empty"])
        return {"completion_rate": non_empty / len(results),
                "avg_length": np.mean([r["word_count"] for r in results]), "details": results}

    def evaluate_factual_accuracy(self) -> Dict:
        correct = 0
        for item in FACTUAL_QA:
            resp = self._generate(item["prompt"])
            if item["expected"].lower() in resp.lower():
                correct += 1
        return {"accuracy": correct / len(FACTUAL_QA), "correct": correct, "total": len(FACTUAL_QA)}

    def run_full_evaluation(self, output_dir: Optional[str] = None) -> Dict:
        report = {
            "instruction_following": self.evaluate_instruction_following(),
            "factual_accuracy": self.evaluate_factual_accuracy(),
        }
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            with open(f"{output_dir}/report.json", "w") as f:
                json.dump(report, f, indent=2, default=str)
        return report

    def print_report(self, report: Dict):
        print("\n" + "=" * 50)
        print("  LLM EVALUATION REPORT")
        print("=" * 50)
        i = report["instruction_following"]
        print(f"  Completion: {i['completion_rate']:.0%}  |  Avg length: {i['avg_length']:.0f} words")
        f = report["factual_accuracy"]
        print(f"  Factual:    {f['accuracy']:.0%}  ({f['correct']}/{f['total']})")
        print("=" * 50)
