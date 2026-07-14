"""Supervised Fine-Tuning (SFT) with LoRA/QLoRA."""

import logging
from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from trl import SFTTrainer

from .config import SFTConfig
from .data_loader import DatasetLoader

logger = logging.getLogger(__name__)


class SFTFineTuner:
    def __init__(self, config: SFTConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self._setup()

    def _setup(self):
        logger.info("Loading model: %s", self.config.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.tokenizer_name or self.config.model_name
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        quant_config = None
        if self.config.use_qlora:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type=self.config.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=self.config.use_double_quant,
            )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name, quantization_config=quant_config,
            device_map="auto", torch_dtype=torch.bfloat16,
        )

        if self.config.use_qlora:
            self.model = prepare_model_for_kbit_training(self.model)

        if self.config.use_lora or self.config.use_qlora:
            lora_config = LoraConfig(
                r=self.config.lora_r, lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                target_modules=self.config.lora_target_modules,
                bias="none", task_type=TaskType.CAUSAL_LM,
            )
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()

    def train(self, resume_from: Optional[str] = None):
        loader = DatasetLoader(self.tokenizer, self.config.max_seq_length)
        dataset = loader.load_sft_dataset(self.config.dataset_name,
                                          validation_split=self.config.validation_split)

        args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.per_device_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            warmup_ratio=self.config.warmup_ratio,
            lr_scheduler_type=self.config.lr_scheduler_type,
            bf16=self.config.bf16,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            eval_strategy="steps", eval_steps=self.config.save_steps,
            load_best_model_at_end=True,
            report_to="wandb" if self.config.use_wandb else "none",
        )

        trainer = SFTTrainer(
            model=self.model, args=args,
            train_dataset=dataset["train"], eval_dataset=dataset["test"],
            tokenizer=self.tokenizer, dataset_text_field="text",
            max_seq_length=self.config.max_seq_length,
        )
        logger.info("Starting SFT training ...")
        trainer.train(resume_from_checkpoint=resume_from)
        logger.info("Training complete.")

    def save_model(self, path: str):
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        logger.info("Model saved to %s", path)

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 256) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                      temperature=0.7, do_sample=True)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
