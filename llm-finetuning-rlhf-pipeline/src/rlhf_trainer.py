"""RLHF training with Proximal Policy Optimization (PPO)."""

import logging
from typing import List

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead
from datasets import load_dataset

from .config import RLHFConfig

logger = logging.getLogger(__name__)


class RLHFTrainer:
    def __init__(self, config: RLHFConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLMWithValueHead.from_pretrained(
            config.model_name, torch_dtype=torch.bfloat16, device_map="auto")
        self.ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(
            config.model_name, torch_dtype=torch.bfloat16, device_map="auto")

        self.reward_model = AutoModelForSequenceClassification.from_pretrained(
            config.reward_model_name, num_labels=1, torch_dtype=torch.bfloat16, device_map="auto")
        self.reward_model.eval()

    @torch.no_grad()
    def _get_rewards(self, texts: List[str]) -> List[torch.Tensor]:
        rewards = []
        for text in texts:
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True,
                                    max_length=512).to(self.reward_model.device)
            reward = self.reward_model(**inputs).logits.squeeze()
            rewards.append(reward.cpu())
        return rewards

    def train(self):
        ppo_config = PPOConfig(
            learning_rate=self.config.learning_rate, batch_size=self.config.batch_size,
            mini_batch_size=self.config.mini_batch_size, ppo_epochs=self.config.ppo_epochs,
            init_kl_coef=self.config.init_kl_coef, target_kl=self.config.target_kl,
            cliprange=self.config.clip_range,
        )

        dataset = load_dataset("Anthropic/hh-rlhf", split="train")
        dataset = dataset.map(
            lambda ex: {"query": ex["chosen"].split("\n\nAssistant:")[0].strip()},
            remove_columns=dataset.column_names)

        ppo_trainer = PPOTrainer(config=ppo_config, model=self.model, ref_model=self.ref_model,
                                 tokenizer=self.tokenizer, dataset=dataset)

        gen_kwargs = {"max_new_tokens": self.config.max_new_tokens,
                      "temperature": self.config.temperature, "do_sample": True}

        logger.info("Starting RLHF-PPO training ...")
        for step, batch in enumerate(ppo_trainer.dataloader):
            if step >= self.config.total_steps:
                break

            query_tensors = [self.tokenizer.encode(q, return_tensors="pt").squeeze().to(
                self.model.pretrained_model.device) for q in batch["query"]]

            response_tensors = ppo_trainer.generate(query_tensors, **gen_kwargs)
            responses = [self.tokenizer.decode(r.squeeze(), skip_special_tokens=True)
                        for r in response_tensors]

            rewards = self._get_rewards([q + r for q, r in zip(batch["query"], responses)])
            stats = ppo_trainer.step(query_tensors, response_tensors, rewards)
            ppo_trainer.log_stats(stats, batch, rewards)

            mean_reward = torch.stack(rewards).mean().item()
            if step % 50 == 0:
                logger.info("Step %d — mean reward: %.4f", step, mean_reward)

            if self.config.early_stopping and mean_reward >= self.config.target_reward:
                logger.info("Target reward reached — stopping.")
                break

    def save_model(self, path: str):
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
