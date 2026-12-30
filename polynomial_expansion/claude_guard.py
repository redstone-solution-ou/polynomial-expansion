"""The guard against Claude models: never send the polynomial expansion prompt of the thinking (questions.prompt_text)
to a Claude model, because it asks the model to think in a given way. The prompt for a Claude model
(questions.claude_prompt_text) asks only for a format of the reply.

This module imports only the standard library. Thus a script can load this file from its path, also in a Python
environment that cannot import the package.
"""
CLAUDE_NAMES = ("claude", "anthropic", "opus", "sonnet", "haiku", "fable")


def refuse_claude_model(model: str) -> None:
    """Raise ValueError when the model name is the name of a Claude model, with no case difference. A script that
    sends the prompt of the thinking uses it first."""
    found = [name for name in CLAUDE_NAMES if name in model.lower()]
    if found:
        raise ValueError(f"the model {model!r} is a Claude model ({found[0]}): never send it the polynomial expansion "
                         "prompt of the thinking, because it asks the model to think in a given way. Send it only "
                         "the items for a Claude model (claude=True)")
