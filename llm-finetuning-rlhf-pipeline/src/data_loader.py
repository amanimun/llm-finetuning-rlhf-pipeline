"""Dataset loading and preprocessing for LLM fine-tuning."""

import logging
from typing import Dict, Optional, Callable, List

from datasets import load_dataset, Dataset, DatasetDict
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)

ALPACA_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n{output}"
)

ALPACA_NO_INPUT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n{output}"
)


def format_alpaca(example: Dict) -> Dict:
    if example.get("input", "").strip():
        text = ALPACA_TEMPLATE.format(**example)
    else:
        text = ALPACA_NO_INPUT.format(instruction=example["instruction"], output=example["output"])
    return {"text": text}


def format_sharegpt(example: Dict) -> Dict:
    parts = []
    for turn in example.get("conversations", []):
        role = turn.get("from", turn.get("role", ""))
        content = turn.get("value", turn.get("content", ""))
        if role in ("human", "user"):
            parts.append(f"### Human:\n{content}")
        elif role in ("gpt", "assistant"):
            parts.append(f"### Assistant:\n{content}")
    return {"text": "\n\n".join(parts)}


FORMAT_REGISTRY = {"alpaca": format_alpaca, "sharegpt": format_sharegpt}


class DatasetLoader:
    def __init__(self, tokenizer: PreTrainedTokenizer, max_seq_length: int = 2048):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def load_sft_dataset(self, dataset_name: str, split: str = "train",
                         format_type: str = "alpaca", validation_split: float = 0.05,
                         max_samples: Optional[int] = None) -> DatasetDict:
        logger.info("Loading dataset: %s", dataset_name)
        dataset = load_dataset(dataset_name, split=split)
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        fmt_fn = FORMAT_REGISTRY.get(format_type)
        if not fmt_fn:
            raise ValueError(f"Unknown format: {format_type}. Use: {list(FORMAT_REGISTRY)}")

        dataset = dataset.map(fmt_fn, remove_columns=dataset.column_names)
        dataset = dataset.filter(lambda x: len(x["text"].strip()) > 0)
        split_ds = dataset.train_test_split(test_size=validation_split, seed=42)
        logger.info("Train: %d, Val: %d", len(split_ds["train"]), len(split_ds["test"]))
        return split_ds

    def load_preference_dataset(self, dataset_name: str = "Anthropic/hh-rlhf",
                                split: str = "train", max_pairs: Optional[int] = None) -> Dataset:
        logger.info("Loading preference dataset: %s", dataset_name)
        dataset = load_dataset(dataset_name, split=split)
        if max_pairs:
            dataset = dataset.select(range(min(max_pairs, len(dataset))))
        logger.info("Loaded %d preference pairs", len(dataset))
        return dataset
