"""Unit tests."""
import pytest
from src.config import SFTConfig, RewardConfig, RLHFConfig
from src.data_loader import format_alpaca, format_sharegpt

class TestConfigs:
    def test_sft(self):
        c = SFTConfig(); assert c.lora_r == 16
    def test_reward(self):
        c = RewardConfig(); assert c.dataset_name == "Anthropic/hh-rlhf"
    def test_rlhf(self):
        c = RLHFConfig(); assert c.ppo_epochs == 4

class TestFormatting:
    def test_alpaca_with_input(self):
        r = format_alpaca({"instruction": "Translate", "input": "Hello", "output": "Hola"})
        assert "### Instruction:" in r["text"] and "Hola" in r["text"]
    def test_alpaca_no_input(self):
        r = format_alpaca({"instruction": "Tell a joke", "input": "", "output": "Why..."})
        assert "### Input:" not in r["text"]

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
