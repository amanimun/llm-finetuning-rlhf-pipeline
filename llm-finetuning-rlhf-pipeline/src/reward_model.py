"""Reward Model training on human preference data."""

import logging
from typing import Dict

import torch
import torch.nn as nn
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments, Trainer,
)

from .config import RewardConfig
from .data_loader import DatasetLoader

logger = logging.getLogger(__name__)


class RewardModelTrainer:
    def __init__(self, config: RewardConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForSequenceClassification.from_pretrained(
            config.model_name, num_labels=1, torch_dtype=torch.bfloat16, device_map="auto",
        )
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

    def _preprocess(self, examples: Dict) -> Dict:
        chosen_tok = self.tokenizer(examples["chosen"], truncation=True,
                                    max_length=self.config.max_seq_length, padding="max_length")
        rejected_tok = self.tokenizer(examples["rejected"], truncation=True,
                                      max_length=self.config.max_seq_length, padding="max_length")
        return {
            "chosen_input_ids": chosen_tok["input_ids"],
            "chosen_attention_mask": chosen_tok["attention_mask"],
            "rejected_input_ids": rejected_tok["input_ids"],
            "rejected_attention_mask": rejected_tok["attention_mask"],
        }

    class _PairwiseTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            chosen_r = model(input_ids=inputs["chosen_input_ids"],
                           attention_mask=inputs["chosen_attention_mask"]).logits.squeeze(-1)
            rejected_r = model(input_ids=inputs["rejected_input_ids"],
                             attention_mask=inputs["rejected_attention_mask"]).logits.squeeze(-1)
            loss = -nn.functional.logsigmoid(chosen_r - rejected_r).mean()
            return (loss, {"chosen": chosen_r, "rejected": rejected_r}) if return_outputs else loss

    def train(self):
        loader = DatasetLoader(self.tokenizer, self.config.max_seq_length)
        dataset = loader.load_preference_dataset(self.config.dataset_name)
        dataset = dataset.map(self._preprocess, batched=False, remove_columns=dataset.column_names)
        split = dataset.train_test_split(test_size=0.05, seed=42)

        args = TrainingArguments(
            output_dir=self.config.output_dir, num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.per_device_batch_size,
            learning_rate=self.config.learning_rate, bf16=self.config.bf16,
            eval_strategy="steps", eval_steps=500, load_best_model_at_end=True,
            report_to="wandb" if self.config.use_wandb else "none",
        )

        trainer = self._PairwiseTrainer(model=self.model, args=args,
                                        train_dataset=split["train"], eval_dataset=split["test"])
        logger.info("Starting reward model training ...")
        trainer.train()

    @torch.no_grad()
    def score(self, text: str) -> float:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True,
                                max_length=self.config.max_seq_length).to(self.model.device)
        return self.model(**inputs).logits.squeeze().item()

    def save_model(self, path: str):
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
