# LLM Fine-Tuning & RLHF Alignment Pipeline

An end-to-end pipeline for fine-tuning open-source LLMs (LLaMA-2, Mistral) using parameter-efficient methods (LoRA/QLoRA) and aligning them with Reinforcement Learning from Human Feedback (RLHF).

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Base Model     │────▶│  SFT Fine-Tuning  │────▶│  SFT Model      │
│ (LLaMA/Mistral) │     │  (LoRA/QLoRA)     │     │                 │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                          │
                        ┌──────────────────┐              │
                        │  Reward Model     │◀─────────────┤
                        │  Training         │              │
                        └────────┬─────────┘              │
                                 │                        │
                        ┌────────▼─────────┐     ┌───────▼─────────┐
                        │  Reward Model     │────▶│  PPO Training    │
                        │                  │     │  (RLHF)         │
                        └──────────────────┘     └────────┬────────┘
                                                          │
                                                 ┌───────▼─────────┐
                                                 │  Aligned Model   │
                                                 └─────────────────┘
```

## Project Structure

```
llm-finetuning-rlhf-pipeline/
├── src/
│   ├── __init__.py
│   ├── config.py              # Training configurations
│   ├── data_loader.py         # Dataset loading & formatting
│   ├── sft_trainer.py         # Supervised fine-tuning (LoRA/QLoRA)
│   ├── reward_model.py        # Reward model training
│   ├── rlhf_trainer.py        # PPO-based RLHF training
│   ├── evaluate.py            # Evaluation framework
│   └── utils.py               # Utilities
├── data/
│   └── README.md
├── models/
│   └── README.md
├── tests/
│   └── test_pipeline.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

```python
from src.sft_trainer import SFTFineTuner
from src.config import SFTConfig

config = SFTConfig(model_name="meta-llama/Llama-2-7b-hf", use_qlora=True)
trainer = SFTFineTuner(config)
trainer.train()
trainer.save_model("models/sft-llama2")
```

## Technologies

Python 3.10+ | PyTorch | Hugging Face Transformers & TRL | PEFT | bitsandbytes | Weights & Biases

## License

MIT License
