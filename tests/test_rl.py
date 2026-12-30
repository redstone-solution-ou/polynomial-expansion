"""Tests of the RL part: the rows of a GRPO trainer and their reward."""
from polynomial_expansion import PolynomialExpansionSource, question_item
from polynomial_expansion.expressions import text
from polynomial_expansion.parser import parse
from polynomial_expansion.rl import grpo_row, reward
from polynomial_expansion.solver import solve


def solver_completion(row: dict, reference: str) -> str:
    lines = [text(expression) for expression in solve(parse(row["question"]))]
    steps = "\n".join(f"STEP: {line}" for line in lines[1:])
    return f"{steps}\n</think>\n\nFINAL ANSWER: {reference}"


def test_a_row_has_the_prompt_the_id_the_question_and_the_key_claude():
    item = question_item("xyz", 3, 5)
    assert grpo_row(item) == {"prompt": item["prompt"], "id": "xyz/3/5", "question": item["metadata"]["question"],
                              "claude": False}
    assert grpo_row(question_item("xyz", 3, 5, claude=True))["claude"] is True


def test_the_reward_takes_the_call_of_a_grpo_trainer_and_gives_the_score_of_each_completion():
    items = list(PolynomialExpansionSource("x", 3, seed=0, size=3))
    rows = [grpo_row(item) for item in items]
    completions = [solver_completion(rows[0], items[0]["reference"]), "STEP: x\n</think>\n\nFINAL ANSWER: x",
                   [{"role": "assistant", "content": solver_completion(rows[2], items[2]["reference"])}]]
    columns = {key: [row[key] for row in rows] for key in ("id", "question", "claude")}
    rewards = reward(prompts=[row["prompt"] for row in rows], completions=completions, completion_ids=[[1], [2], [3]],
                     trainer_state=None, **columns)
    assert rewards == [1.0, 0.0, 1.0]


def test_the_reward_with_no_column_claude_reads_the_thinking():
    row = grpo_row(question_item("x", 2, 4))
    completion = solver_completion(row, question_item("x", 2, 4)["reference"])
    assert reward([row["prompt"]], [completion], question=[row["question"]]) == [1.0]
    assert reward([row["prompt"]], [completion.replace("</think>", "")], question=[row["question"]]) == [0.0]
