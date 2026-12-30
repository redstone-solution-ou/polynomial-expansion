"""Tests of the guard against Claude models of polynomial expansion."""
import pytest

from polynomial_expansion import refuse_claude_model


@pytest.mark.parametrize("model", ["claude-opus-5-6", "Claude Fable 5.2", "us.anthropic.CLAUDE-sonnet-4", "opus",
                                   "Sonnet", "haiku-4", "fable", "Anthropic/x"])
def test_the_guard_refuses_a_claude_model(model):
    with pytest.raises(ValueError, match="Claude"):
        refuse_claude_model(model)


@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-0.8B", "gpt-6.2-sol", "meta-llama/Llama-3.1-8B"])
def test_the_guard_accepts_another_model(model):
    assert refuse_claude_model(model) is None
