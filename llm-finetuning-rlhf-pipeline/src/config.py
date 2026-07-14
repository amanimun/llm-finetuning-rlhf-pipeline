"""Configuration classes for the LLM Fine-Tuning & RLHF Pipeline."""

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class SFTConfig:
    model_name: str = "meta-llama/Llama-2-7b-hf"
    tokenizer_name: Optional[str] = None
    max_seq_length: int = 2048
    dataset_name: str = "tatsu-lab/alpaca"
    dataset_split: str = "train"
    validation_split: float = 0.05
    use_lora: bool = True
    use_qlora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    bnb_4bit_quant_type: str = "nf4"
    use_double_quant: bool = True
    num_epochs: int = 3
    per_device_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    bf16: bool = True
    output_dir: str = "models/sft-output"
    logging_steps: int = 10
    save_steps: int = 500
    use_wandb: bool = True
    wandb_project: str = "llm-finetuning"


@dataclass
class RewardConfig:
    model_name: str = "models/sft-output"
    max_seq_length: int = 512
    dataset_name: str = "Anthropic/hh-rlhf"
    num_epochs: int = 1
    learning_rate: float = 1e-5
    per_device_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    bf16: bool = True
    output_dir: str = "models/reward-model"
    use_wandb: bool = True


@dataclass
class RLHFConfig:
    model_name: str = "models/sft-output"
    reward_model_name: str = "models/reward-model"
    ppo_epochs: int = 4
    batch_size: int = 16
    mini_batch_size: int = 4
    learning_rate: float = 1.5e-5
    init_kl_coef: float = 0.2
    target_kl: float = 6.0
    clip_range: float = 0.2
    max_new_tokens: int = 256
    temperature: float = 0.7
    total_steps: int = 10000
    early_stopping: bool = True
    target_reward: float = 3.0
    output_dir: str = "models/rlhf-output"
    save_steps: int = 500
    use_wandb: bool = True


@dataclass
class EvalConfig:
    model_name: str = "models/rlhf-output"
    max_new_tokens: int = 512
    temperature: float = 0.1
    num_samples: int = 500
    output_dir: str = "evaluation_results"
