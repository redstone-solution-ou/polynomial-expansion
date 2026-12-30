"""The RL part: the rows of a GRPO trainer and their reward.

The training source is source.PolynomialExpansionSource: it makes the questions of one set and level from a seed, and
it never gives the product of a held-out question. grpo_row(item) gives the row of an item for a trainer: the prompt
(chat messages), the id, the question and the key claude.

reward(prompts, completions, question, claude, **columns) has the signature that the GRPO trainer of TRL calls: a list
of values for each column of the rows. It gives the score of each completion from 0 to 1 (steps.score). A completion
is a text, or a list of chat messages: then the score reads the content of the last message.

Give the reward the full completion, with the thinking and </think>: the score reads the steps in the thinking. The
chat template of Qwen 3.5 ends the prompt with <think>, thus the completion starts in the thinking.
"""
from .steps import score


def grpo_row(item: dict) -> dict:
    """The row of an item for a GRPO trainer: the prompt, the id, the question and the key claude."""
    metadata = item["metadata"]
    return {"prompt": item["prompt"], "id": item["id"], "question": metadata["question"],
            "claude": bool(metadata.get("claude"))}


def completion_text(completion) -> str:
    """The text of a completion: the text, or the content of the last message of a list of chat messages."""
    return completion if isinstance(completion, str) else completion[-1]["content"]


def reward(prompts: list, completions: list, question: list, claude: list | None = None, **columns) -> list[float]:
    """The score of each completion for the question of its row, from 0 to 1."""
    claude = claude or [False] * len(completions)
    return [score({"metadata": {"question": q, "claude": c}}, completion_text(completion))
            for completion, q, c in zip(completions, question, claude)]
