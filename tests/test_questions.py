"""Tests of the questions of polynomial expansion: the factors, the text, the 2 prompts with their examples, and the
held-out seeds."""
import json
from collections import Counter

import pytest

from polynomial_expansion.expressions import text
from polynomial_expansion.parser import parse
from polynomial_expansion.questions import (COEFFICIENTS, EXAMPLES, HELD_OUT_PATH, LEVELS, SETS,
                                            build_held_out_seeds, claude_prompt_text, example_lines,
                                            held_out_seeds, make_factors, make_question, product_key,
                                            prompt_text)
from polynomial_expansion.solver import solve
from polynomial_expansion.steps import check_reply

PAIRS = {(u, v) for u in "xyz" for v in "xyz" if u != v}


def test_the_level_is_the_number_of_factors_and_each_factor_is_in_its_set():
    for level in LEVELS:
        for seed in range(50):
            assert [(u, v) for u, _, v in make_factors("x", level, seed)] == [("x", "")] * level
            assert all((u, v) in PAIRS for u, _, v in make_factors("xyz", level, seed))
            assert all(c in COEFFICIENTS for s in SETS for _, c, _ in make_factors(s, level, seed))


def test_the_coefficients_and_the_pairs_of_unknowns_have_their_full_spread():
    assert COEFFICIENTS == [c for c in range(-9, 10) if c != 0]
    coefficients = Counter(c for seed in range(400) for _, c, _ in make_factors("x", 3, seed))
    pairs = Counter((u, v) for seed in range(400) for u, _, v in make_factors("xyz", 3, seed))
    assert set(coefficients) == set(COEFFICIENTS) and min(coefficients.values()) > 30
    assert set(pairs) == PAIRS and min(pairs.values()) > 120


def test_the_same_seed_gives_the_same_question_and_the_text_of_a_question():
    assert make_question("x", 3, 7) == make_question("x", 3, 7)
    assert len({make_question("x", 3, seed) for seed in range(100)}) > 90
    assert make_question("x", 3, "0/5") != make_question("x", 3, "0/6")
    for seed in range(20):
        factors = make_factors("xyz", 2, seed)
        expected = "".join(f"({u} {'+' if c > 0 else '-'} {abs(c) if abs(c) != 1 else ''}{v})" for u, c, v in factors)
        assert make_question("xyz", 2, seed) == expected
        expected = "".join(f"(x {'+' if c > 0 else '-'} {abs(c)})" for _, c, _ in make_factors("x", 4, seed))
        assert make_question("x", 4, seed) == expected


def test_the_example_of_the_prompt_is_the_solver_steps_of_2_factors_with_a_coefficient_out_of_the_questions():
    for question_set, example in EXAMPLES.items():
        assert example_lines(question_set) == [text(expression) for expression in solve(parse(example))]
        assert example.count("(") == 2 and "10" in example


def example_steps(question_set: str) -> str:
    return "\n".join(f"STEP: {line}" for line in example_lines(question_set)[1:])


def example_thinking_reply(question_set: str) -> str:
    """The example of the prompt as a reply: the template of the chat opens the thinking before the reply."""
    return f"{example_steps(question_set)}\n</think>\n\nFINAL ANSWER: {example_lines(question_set)[-1]}"


def test_the_prompt_asks_for_step_lines_in_the_thinking_then_a_final_answer_line_after_it():
    question = make_question("xyz", 3, 4)
    prompt = prompt_text("xyz", question)
    instruction = prompt.split("\n\n")[0]
    assert instruction.index("In your thinking") < instruction.index("STEP:") < instruction.index("After your thinking")
    assert instruction.index("After your thinking") < instruction.index("FINAL ANSWER:")
    assert prompt.endswith(f"\n\nExample: {EXAMPLES['xyz']}\n\n<think>\n{example_thinking_reply('xyz')}\n\n"
                           f"Question: {question}")
    assert example_thinking_reply("x") in prompt_text("x", make_question("x", 2, 0))


@pytest.mark.parametrize("question_set", SETS)
def test_the_prompt_has_no_label_line_no_bullet_and_no_box(question_set):
    prompt = prompt_text(question_set, make_question(question_set, 4, 0))
    assert [line for line in prompt.splitlines() if line.endswith(":") or line.startswith("- ")] == []
    assert "Thinking" not in prompt and "boxed" not in prompt and "bullet" not in prompt


@pytest.mark.parametrize("question_set", SETS)
def test_the_example_of_the_prompt_as_a_reply_gets_the_score_1(question_set):
    item = {"source": "polynomial_expansion", "id": "example", "metadata": {"question": EXAMPLES[question_set]}}
    result = check_reply(item, example_thinking_reply(question_set))
    assert (result["valid_steps"], result["correct"], result["score"]) == (len(example_lines(question_set)) - 1,
                                                                           True, 1.0)


FORMAT_LINES = ("STEP: <one step of the computation>\nSTEP: <one step of the computation>\n"
                "FINAL ANSWER: <the expanded polynomial>")


def example_reply(question_set: str) -> str:
    return f"{example_steps(question_set)}\nFINAL ANSWER: {example_lines(question_set)[-1]}"


def test_the_prompt_for_a_claude_model_gives_the_format_then_an_example_reply_then_the_question():
    question = make_question("xyz", 3, 4)
    prompt = claude_prompt_text("xyz", question)
    assert prompt.index(FORMAT_LINES) < prompt.index(EXAMPLES["xyz"]) < prompt.index(example_reply("xyz"))
    assert prompt.endswith(f"Example: {EXAMPLES['xyz']}\n\nReply:\n{example_reply('xyz')}\n\nQuestion: {question}")
    assert example_reply("x") in claude_prompt_text("x", make_question("x", 2, 0))


@pytest.mark.parametrize("question_set", SETS)
def test_the_example_reply_of_the_prompt_for_a_claude_model_gets_the_score_1(question_set):
    item = {"source": "polynomial_expansion", "id": "example",
            "metadata": {"question": EXAMPLES[question_set], "claude": True}}
    result = check_reply(item, example_reply(question_set))
    assert (result["valid_steps"], result["score"]) == (len(example_lines(question_set)) - 1, 1.0)


@pytest.mark.parametrize("question_set", SETS)
def test_the_prompt_for_a_claude_model_asks_nothing_about_the_thinking(question_set):
    prompt = claude_prompt_text(question_set, make_question(question_set, 4, 0)).lower()
    assert [word for word in ("think", "thought", "reason", "bullet", "boxed") if word in prompt] == []


def test_the_file_of_the_held_out_seeds_is_the_output_of_the_generator():
    entries = held_out_seeds()
    assert entries == build_held_out_seeds() == json.loads(HELD_OUT_PATH.read_text(encoding="utf-8"))
    assert Counter((e["set"], e["level"]) for e in entries) == {(s, level): 50 for s in SETS for level in LEVELS}
    assert all(e["question"] == make_question(e["set"], e["level"], e["seed"]) for e in entries)
    for question_set in SETS:
        for level in LEVELS:
            group = [e for e in entries if (e["set"], e["level"]) == (question_set, level)]
            assert len({product_key(e["question"]) for e in group}) == 50
            assert [e["seed"] for e in group] == sorted(e["seed"] for e in group)


def test_no_held_out_question_has_the_product_of_an_example():
    examples = {product_key(example) for example in EXAMPLES.values()}
    assert not examples & {product_key(e["question"]) for e in held_out_seeds()}
