"""Tests of the polynomial expansion source: its items, its items for a Claude model, its held-out items and its
training source."""
import functools
import hashlib
import json
import multiprocessing

import pytest

from polynomial_expansion.items import ITEM_KEYS, is_held_out
from polynomial_expansion.expressions import polynomial_text, text
from polynomial_expansion.parser import parse
from polynomial_expansion.questions import (EXAMPLES, SETS, claude_prompt_text, held_out_seeds,
                                            make_question, product_key, prompt_text)
from polynomial_expansion.solver import polynomial, remaining, solve
from polynomial_expansion.source import NAME, PolynomialExpansionSource, held_out_items, question_item
from polynomial_expansion.steps import check_reply, score, step_trace


def solver_lines(item: dict) -> list[str]:
    return list(question_lines(item["metadata"]["question"]))


@functools.lru_cache(maxsize=None)
def question_lines(question: str) -> tuple:
    """The solver lines of a question. The tests of the 2 reply formats get the same lines."""
    return tuple(text(expression) for expression in solve(parse(question)))


def solver_steps_text(item: dict) -> str:
    return "\n".join(f"STEP: {line}" for line in solver_lines(item)[1:])


def solver_reply(item: dict) -> str:
    return f"{solver_steps_text(item)}\n</think>\n\nFINAL ANSWER: {item['reference']}"


def tagged_solver_reply(item: dict) -> str:
    return f"{solver_steps_text(item)}\nFINAL ANSWER: {item['reference']}"


def test_an_item_has_the_prompt_the_expanded_polynomial_and_the_question_in_its_metadata():
    item = question_item("x", 3, 7)
    question = make_question("x", 3, 7)
    assert tuple(item) == ITEM_KEYS
    assert (item["source"], item["id"]) == (NAME, "x/3/7") == ("polynomial_expansion", "x/3/7")
    assert item["prompt"] == [{"role": "user", "content": prompt_text("x", question)}]
    assert item["metadata"] == {"set": "x", "level": 3, "seed": 7, "question": question,
                                "solver_steps": len(solve(parse(question))) - 1}
    assert item["reference"] == polynomial_text(polynomial(parse(question)))
    assert remaining(parse(item["reference"])) == 0
    assert score(item, solver_reply(item)) == 1.0


def test_the_held_out_items_are_the_questions_of_the_held_out_seeds():
    items = held_out_items()
    assert len(items) == 400 and all(is_held_out(item) for item in items)
    assert [item["id"] for item in items] == [f"{e['set']}/{e['level']}/{e['seed']}" for e in held_out_seeds()]
    assert [item["metadata"]["question"] for item in items] == [e["question"] for e in held_out_seeds()]
    assert len(held_out_items({"level": 3})) == 100 and len(held_out_items({"set": "xyz"})) == 200
    group = held_out_items({"level": 2, "set": "x"})
    assert len(group) == 50 and {(i["metadata"]["set"], i["metadata"]["level"]) for i in group} == {("x", 2)}
    assert all(score(item, solver_reply(item)) == 1.0 for item in group)


def solver_reply_score(item: dict) -> float:
    """The score of the solver reply of the item, in the reply format of the item."""
    return score(item, tagged_solver_reply(item) if item["metadata"].get("claude") else solver_reply(item))


def solver_reply_scores(items: list) -> list:
    """The scores of the solver replies of the items, in 4 processes: the same checks in a quarter of the time."""
    with multiprocessing.get_context("fork").Pool(4) as pool:
        return pool.map(solver_reply_score, items, chunksize=10)


def test_the_solver_reply_of_each_held_out_item_gets_the_score_1():
    items = held_out_items()
    scores = solver_reply_scores(items)
    assert len(scores) == 400 and [item["id"] for item, found in zip(items, scores) if found != 1.0] == []


# The item xyz/2/3, its replies, and the hashes of the 400 held-out items and of their 400 items for a Claude model are
# frozen. A change of these values changes the held-out items.
FROZEN_ITEM = {
    "source": "polynomial_expansion", "id": "xyz/2/3",
    "prompt": [{"role": "user", "content": (
        "Expand the product. In your thinking, write one STEP: line for each step. Each step applies one math "
        "property and writes the full expression. After your thinking, write the expanded polynomial on one FINAL "
        "ANSWER: line.\n\nExample: (x + 3y)(x - 10y)\n\n<think>\nSTEP: x(x - 10y) + 3y(x - 10y)\n"
        "STEP: x*x - 10xy + 3y(x - 10y)\nSTEP: x^2 - 10xy + 3y(x - 10y)\nSTEP: x^2 - 10xy + 3xy - 3*10y*y\n"
        "STEP: x^2 - 10xy + 3xy - 30y*y\nSTEP: x^2 - 10xy + 3xy - 30y^2\nSTEP: x^2 - 7xy - 30y^2\n</think>\n\n"
        "FINAL ANSWER: x^2 - 7xy - 30y^2\n\nQuestion: (z - 4y)(x + 3z)")}],
    "reference": "-4xy + xz - 12yz + 3z^2",
    "metadata": {"set": "xyz", "level": 2, "seed": 3, "question": "(z - 4y)(x + 3z)", "solver_steps": 5}}
FROZEN_STEPS = ["z(x + 3z) - 4y(x + 3z)", "xz + 3z*z - 4y(x + 3z)", "xz + 3z^2 - 4y(x + 3z)",
                "xz + 3z^2 - 4xy - 4*3yz", "xz + 3z^2 - 4xy - 12yz"]
FROZEN_STEP_LINES = "\n".join(f"STEP: {line}" for line in FROZEN_STEPS)
FROZEN_CHECKS = [
    (f"{FROZEN_STEP_LINES}\n</think>\n\nFINAL ANSWER: -4xy + xz - 12yz + 3z^2", (5, 0, True, 1.0)),
    ("\n".join(f"- {line}" for line in FROZEN_STEPS) + "\n</think>\n\n\\boxed{-4xy + xz - 12yz + 3z^2}",
     (0, 5, False, 0.0)),
    (f"{FROZEN_STEP_LINES}\nFINAL ANSWER: -4xy + xz - 12yz + 3z^2", (0, 0, False, 0.0)),
    (f"{FROZEN_STEP_LINES}\nFINAL ANSWER: -4xy + xz - 12yz + 3z^2\n</think>", (5, 0, False, 0.0)),
    ("STEP: (z - 4y)(x + 3z)\nSTEP: z(x + 3z) - 4y(x + 3z)\nSTEP: xz + 3z*z - 4y(x + 3z)\n</think>\n"
     "FINAL ANSWER: xz - 4xy", (2, 3, False, 0.0)),
]
FROZEN_TRACE = [("(z - 4y)(x + 3z)", 5, False, False), ("z(x + 3z) - 4y(x + 3z)", 4, True, False),
                ("xz + 3z*z - 4y(x + 3z)", 3, True, False), ("xz - 4xy", None, False, True)]
FROZEN_HELD_OUT_ITEMS_SHA256 = "7e37ca8f38e69076524038a68bcd0b8d967e54ae63809a7d5b675e7f14f8286c"
FROZEN_CLAUDE_ITEMS_SHA256 = "1e82364bfc5a78e1288cce0d976cbed397963a7139fd8257300d24dd94078fe9"


def test_an_item_and_its_replies_get_the_frozen_prompt_checks_and_scores():
    item = question_item("xyz", 2, 3)
    assert item == FROZEN_ITEM
    assert hashlib.sha256(json.dumps(held_out_items()).encode()).hexdigest() == FROZEN_HELD_OUT_ITEMS_SHA256
    claude_items = json.dumps(held_out_items({"claude": True})).encode()
    assert hashlib.sha256(claude_items).hexdigest() == FROZEN_CLAUDE_ITEMS_SHA256
    for reply, (valid, skipped, correct, value) in FROZEN_CHECKS:
        assert check_reply(item, reply) == {"valid_steps": valid, "skipped_steps": skipped, "solver_steps": 5,
                                            "correct": correct, "failed": False, "score": value}
    trace = step_trace(item, FROZEN_CHECKS[-1][0])
    assert [(r["expression"], r["remaining"], r["valid"], r["answer"]) for r in trace] == FROZEN_TRACE


def test_an_item_for_a_claude_model_has_the_prompt_for_a_claude_model_and_the_key_claude():
    item, other = question_item("x", 3, 7, claude=True), question_item("x", 3, 7)
    assert item["prompt"] == [{"role": "user", "content": claude_prompt_text("x", make_question("x", 3, 7))}]
    assert item["metadata"] == {**other["metadata"], "claude": True}
    assert tuple(item) == ITEM_KEYS
    assert {**item, "prompt": None, "metadata": None} == {**other, "prompt": None, "metadata": None}
    assert (score(item, tagged_solver_reply(item)), score(item, solver_reply(item))) == (1.0, 1.0)
    assert (score(other, solver_reply(item)), score(other, tagged_solver_reply(item))) == (1.0, 0.0)


def test_the_config_claude_gives_the_held_out_items_with_the_prompt_for_a_claude_model():
    """The tagged solver reply of every 4th item, of each set and level, gets the score 1. The solver reply of each
    held-out item gets it (test_the_solver_reply_of_each_held_out_item_gets_the_score_1), with the same step check."""
    items, other_items = held_out_items({"claude": True}), held_out_items()
    assert [item["id"] for item in items] == [item["id"] for item in other_items]
    assert all(item["metadata"] == {**other["metadata"], "claude": True} for item, other in zip(items, other_items))
    assert all(is_held_out(item) for item in items) and held_out_items({"claude": False}) == other_items
    assert solver_reply_scores(items[::4]) == [1.0] * 100


@pytest.mark.parametrize("claude", ["true", 1, None, [True]])
def test_a_config_claude_that_is_not_true_or_false_raises(claude):
    with pytest.raises(ValueError, match="true or false"):
        held_out_items({"level": 2, "claude": claude})


@pytest.mark.parametrize("config", [{"level": "3"}, {"level": True}, {"level": 6}, {"level": 3.0}, {"set": "xy"},
                                    {"set": None}, {"levels": 3}, {"level": 3, "task": "x"}])
def test_a_wrong_config_of_the_held_out_items_raises(config):
    with pytest.raises(ValueError):
        held_out_items(config)


def test_the_same_seed_gives_the_same_training_questions_and_another_seed_other_questions():
    first, again, other = (PolynomialExpansionSource("xyz", 4, seed, 50) for seed in (3, 3, 4))
    assert len(first) == 50 and list(first) == list(again)
    assert len({item["metadata"]["question"] for item in first}) > 45
    assert not {i["metadata"]["question"] for i in first} & {i["metadata"]["question"] for i in other}
    assert first[10]["id"].startswith("xyz/4/3/10") and not is_held_out(first[10])
    with pytest.raises(IndexError):
        first[50]


@pytest.mark.parametrize("question_set", SETS)
def test_a_training_source_never_gives_the_product_of_a_held_out_question(question_set):
    held_out = {product_key(e["question"]) for e in held_out_seeds() if e["set"] == question_set and e["level"] == 2}
    source = PolynomialExpansionSource(question_set, 2, seed=0, size=3000)
    drawn = [make_question(question_set, 2, f"0/{index}") for index in range(3000)]
    given = [product_key(item["metadata"]["question"]) for item in source]
    assert sum(product_key(question) in held_out for question in drawn) > (500 if question_set == "x" else 5)
    assert not set(given) & (held_out | {product_key(example) for example in EXAMPLES.values()})
    assert all(item["metadata"]["level"] == 2 and item["metadata"]["set"] == question_set for item in source)


def test_a_wrong_set_or_level_of_a_training_source_raises():
    for question_set, level in [("xy", 2), ("x", 1), ("x", 6), ("x", "2")]:
        with pytest.raises(ValueError):
            PolynomialExpansionSource(question_set, level, seed=0, size=10)

