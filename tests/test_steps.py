"""Tests of the step check of polynomial expansion: the read of the steps and of the answer, the count of the moves of
each step, the skipped steps and the score.

A check of 1 s reads the CPU time of the process (time.process_time). When 2 processes share a core, the CPU time of
each one increases. Thus a run of 1 s or more gets a new run with empty caches, up to TIME_RUNS runs, and the check
keeps the lowest time (checked_in_time). The check divides the time of such a run by the slowdown of the core around
it (core_slowdown). The slowdown comes from a fixed work that does not use the score. Thus a slow machine or a high
load does not make the check fail, and a score that gets 2 times slower fails."""
import functools
import itertools
import multiprocessing
import random
import time

import pytest

from polynomial_expansion.expressions import Power, Sum, Term, text
from polynomial_expansion.fewest import fewest
from polynomial_expansion.moves import sum_moves
from polynomial_expansion.parser import parse
from polynomial_expansion.questions import LEVELS, SETS, make_question
from polynomial_expansion.solver import polynomial, remaining, solve
from polynomial_expansion.steps import answer_text_tokens, check_reply, score, step_trace

QUESTION = "(x - 3)(x - 1)(x - 8)"
ANSWER = "x^3 - 12x^2 + 35x - 24"
FEWEST_OF_THE_SOLVER_LINES = [13, 15, 14, 13, 12, 11, 10, 9, 8, 8, 7, 6, 5, 4, 3, 2, 1, 0]
CHARACTERS_OF_32768_TOKENS = 5 * 32_768
NO_STEP = {"valid_steps": 0, "skipped_steps": 0, "solver_steps": 17, "correct": False, "failed": False, "score": 0.0}
NO_POINT = {**NO_STEP, "skipped_steps": 13, "correct": True}
REPLY_X_3_0 = ["(x(x - 3) + 2(x - 3))(x + 4)", "(x*x - 3x + 2(x - 3))(x + 4)", "(x^2 - 3x + 2(x - 3))(x + 4)",
                "(x^2 - 3x + 2x - 2*3)(x + 4)", "(x^2 - 3x + 2x - 6)(x + 4)", "(x^2 - x - 6)(x + 4)",
                "x^2(x + 4) - x(x + 4) - 6(x + 4)", "x^2*x + 4x^2 - x(x + 4) - 6(x + 4)",
                "x^3 + 4x^2 - x(x + 4) - 6(x + 4)", "x^3 + 4x^2 - x*x - 4x - 6(x + 4)",
                "x^3 + 4x^2 - x^2 - 4x - 6(x + 4)", "x^3 + 4x^2 - x^2 - 4x - 6x - 6*4",
                "x^3 + 4x^2 - x^2 - 4x - 6x - 24", "x^3 + 3x^2 - 4x - 6x - 24", "x^3 + 3x^2 - 10x - 24"]
REPLY_XYZ_3_6 = (
    "STEP: (y + 9x)(y(y + 3z) - 4z(y + 3z))\nSTEP: (y + 9x)(y\\*y + 3yz - 4z(y + 3z))\n"
    "STEP: (y + 9x)(y^2 + 3yz - 4z(y + 3z))\nSTEP: (y + 9x)(y^2 + 3yz - 4yz - 4\\*3z\\*z)\n"
    "STEP: (y + 9x)(y^2 + 3yz - 4yz - 12z\\*z)\nSTEP: (y + 9x)(y^2 + 3yz - 4yz - 12z^2)\n"
    "STEP: (y + 9x)(y^2 - yz - 12z^2)\nSTEP: y(y^2 - yz - 12z^2) + 9x(y^2 - yz - 12z^2)\n"
    "STEP: y\\*y^2 - y\\*yz - 12yz^2 + 9x(y^2 - yz - 12z^2)\nSTEP: y^3 - y\\*yz - 12yz^2 + 9x(y^2 - yz - 12z^2)\n"
    "STEP: y^3 - y^2z - 12yz^2 + 9x(y^2 - yz - 12z^2)\nSTEP: y^3 - y^2z - 12yz^2 + 9xy^2 - 9xyz - 9\\*12xz^2\n"
    "STEP: y^3 - y^2z - 12yz^2 + 9xy^2 - 9xyz - 108xz^2\nFINAL ANSWER: y^3 - y^2z - 12yz^2 + 9xy^2 - 9xyz - 108xz^2")


def item_of(question: str) -> dict:
    return {"source": "polynomial_expansion", "id": "own", "metadata": {"question": question}}


def claude_item_of(question: str) -> dict:
    return {"source": "polynomial_expansion", "id": "own", "metadata": {"question": question, "claude": True}}


def solver_lines(question: str) -> list[str]:
    return [text(expression) for expression in solve(parse(question))]


def reply_of(lines: list[str], answer: str | None) -> str:
    final = answer if answer is not None else "I cannot expand it."
    return ("I expand the product.\n" + "\n".join(f"STEP: {line}" for line in lines) + "\n</think>\n\n"
            + f"FINAL ANSWER: {final}")


def tagged_reply_of(lines: list[str], answer: str | None) -> str:
    final = answer if answer is not None else "I cannot expand it."
    return "I expand the product.\n" + "\n".join(f"STEP: {line}" for line in lines) + f"\nFINAL ANSWER: {final}"


def check(valid: int, skipped: int, correct: bool = True, solver: int = 17, failed: bool = False) -> dict:
    value = valid / (valid + skipped) if correct and valid and not failed else 0.0
    return {"valid_steps": valid, "skipped_steps": skipped, "solver_steps": solver, "correct": correct,
            "failed": failed, "score": pytest.approx(value)}


LINES = solver_lines(QUESTION)


def short_id(value) -> str:
    """A short name of a long test line."""
    found = str(value)
    return found if len(found) <= 40 else f"{found[:24]}...({len(found)} characters)"


@pytest.mark.parametrize("question_set", SETS)
@pytest.mark.parametrize("level", LEVELS)
def test_the_solver_steps_one_on_each_line_get_the_score_1(question_set, level):
    for seed in range(3):
        question = make_question(question_set, level, seed)
        lines = solver_lines(question)
        result = check_reply(item_of(question), reply_of(lines, lines[-1]))
        assert result == check(len(lines) - 1, 0, solver=len(lines) - 1)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
def test_a_reply_to_x_3_0_gets_the_score_1_on_a_route_shorter_than_the_route_of_the_solver(make_item, make_reply):
    result = check_reply(make_item("(x + 2)(x - 3)(x + 4)"), make_reply(REPLY_X_3_0, REPLY_X_3_0[-1]))
    assert result == check(15, 0, solver=19)


def test_a_route_of_one_property_on_each_line_gets_the_score_1_on_any_length():
    lengths = set()
    for seed in range(6):
        rng, expression, lines = random.Random(seed), parse(QUESTION), [QUESTION]
        while found := list(sum_moves(expression)):
            expression = rng.choice(found)
            lines.append(text(expression))
        assert score(item_of(QUESTION), reply_of(lines, ANSWER)) == 1.0
        lengths.add(len(lines) - 1)
    expression, shortest = parse(QUESTION), [QUESTION]
    while found := [e for e in sum_moves(expression) if fewest(e) == fewest(expression) - 1]:
        expression = found[0]
        shortest.append(text(expression))
    assert score(item_of(QUESTION), reply_of(shortest, ANSWER)) == 1.0
    assert len(shortest) - 1 == 13 < 17 < max(lengths)


def test_the_escaped_star_is_a_product_sign():
    assert check_reply(claude_item_of("(y + 9x)(y - 4z)(y + 3z)"), REPLY_XYZ_3_6) == check(13, 0, solver=19)


def test_a_line_of_k_properties_gets_1_point_and_k_minus_1_skipped_steps():
    lines = ["(x-3)(x-1)(x-8)", "(x^2 - x - 3x + 3)(x - 8)", "(x^2 - 4x + 3)(x - 8)",
             "x^3 - 8x^2 - 4x^2 + 32x + 3x - 24", "x^3 - 12x^2 + 35x - 24"]
    assert check_reply(item_of(QUESTION), reply_of(lines, ANSWER)) == check(4, 3 + 0 + 6 + 1)
    trace = step_trace(item_of(QUESTION), reply_of(lines, ANSWER))
    assert [(r["moves"], r["skipped"], r["check"]) for r in trace] == [
        (0, 0, "same"), (4, 3, "valid"), (1, 0, "valid"), (7, 6, "valid"), (2, 1, "valid"), (0, 0, "answer")]


def test_the_moves_from_the_last_step_to_the_answer_are_skipped_steps():
    for count in (0, 1, 4, 17):
        result = check_reply(item_of(QUESTION), reply_of(LINES[:count + 1], ANSWER))
        assert result == check(count, FEWEST_OF_THE_SOLVER_LINES[count])
    for thinking in ["", "I know this one.", "STEP: (x - 3)(x - 1)(x - 8)"]:
        assert check_reply(item_of(QUESTION), f"{thinking}</think>FINAL ANSWER: {ANSWER}") == NO_POINT


@pytest.mark.parametrize("name, lines, valid, skipped", [
    ("a line that is not equal to the product", [LINES[1], "x^3 + 7", "x(x - 1)(x - 9)", LINES[2]], 2, 14),
    ("a repeated line", [LINES[1], LINES[2], LINES[1], QUESTION, LINES[3]], 3, 13),
    ("a line equal to the step before it", [LINES[1], "-3(x - 8)(x - 1) + x(x - 8)(x - 1)", LINES[2]], 2, 14),
    ("a factorization", [ANSWER, "(x^2 - 4x + 3)(x - 8)", "(x - 1)(x^2 - 11x + 24)"], 1, 12),
    ("a number that a line splits", [LINES[1], "x^3 - 12x^2 + 35x - 23 - 1", LINES[2]], 2, 14),
    ("a number that a line splits into a product", LINES[1:13] + ["x^3 - 9x^2 + 8x - 3x^2 + 4*6x + 3(x - 8)"]
     + LINES[13:], 17, 0),
    ("a step back", [LINES[1], LINES[2], LINES[3], LINES[1], LINES[4]], 4, 12),
])
def test_each_kind_of_line_with_no_point_keeps_the_step_before_it(name, lines, valid, skipped):
    assert check_reply(item_of(QUESTION), reply_of(lines, ANSWER)) == check(valid, skipped)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
def test_the_19_forms_of_the_expanded_polynomial_with_a_split_number_get_no_point(make_item, make_reply):
    lines = [f"x^3 + 3x^2 - 10x - {24 - k} - {k}" for k in range(1, 20)]
    assert all(polynomial(parse(line)) == polynomial(parse("x^3 + 3x^2 - 10x - 24")) for line in lines)
    result = check_reply(make_item("(x + 2)(x - 3)(x + 4)"), make_reply(lines, "x^3 + 3x^2 - 10x - 24"))
    assert (result["valid_steps"], result["correct"], result["score"]) == (0, True, 0.0)


def test_a_step_off_the_shortest_routes_skips_each_of_its_moves():
    assert FEWEST_OF_THE_SOLVER_LINES[0] == FEWEST_OF_THE_SOLVER_LINES[3]
    assert check_reply(item_of(QUESTION), reply_of(LINES[3:], ANSWER)) == check(15, 2)


QUESTION_XYZ_5_8 = "(x + 9y)(y - 5z)(x - z)(y - 4x)(z - x)"


@pytest.mark.parametrize("line", ["(4x^2 + 35xy - 9y^2)(x - z)(x - z)(y - 5z)",
                                  "(4x^2 + 35xy - 9y^2)(x^2 - 2xz + z^2)(y - 5z)"])
def test_a_step_that_changes_the_signs_of_2_sums_gets_no_point(line):
    lines = ["(x(y - 4x) + 9y(y - 4x))(x - z)(z - x)(y - 5z)", "(xy - 4x^2 + 9y^2 - 36xy)(x - z)(z - x)(y - 5z)",
             "(-4x^2 - 35xy + 9y^2)(x - z)(z - x)(y - 5z)", line]
    trace = step_trace(claude_item_of(QUESTION_XYZ_5_8), tagged_reply_of(lines, None))
    assert [r["check"] for r in trace] == ["valid", "valid", "valid", "unreachable"]


def test_one_step_from_a_level_5_question_to_its_expanded_polynomial_skips_each_of_its_moves():
    question = make_question("x", 5, 0)
    expanded = solver_lines(question)[-1]
    assert check_reply(item_of(question), reply_of([expanded], expanded)) == check(1, 33, solver=94)


@pytest.mark.parametrize("question_set", SETS)
@pytest.mark.parametrize("level", [4, 5])
@pytest.mark.parametrize("stride", [2, 3])
def test_each_line_of_2_or_3_solver_steps_at_levels_4_and_5_gets_1_point_and_the_skipped_steps_of_its_moves(
        question_set, level, stride):
    """The solver route with every second or every third step, and its last step. The score takes less than 1 second
    with empty caches."""
    question = make_question(question_set, level, 1)
    lines = solver_lines(question)
    left = (len(lines) - 1) % stride
    moves = [stride] * ((len(lines) - 1) // stride) + [left] * bool(left)
    reply = reply_of(lines[::stride] + [lines[-1]] * bool(left), lines[-1])
    seconds, result = checked_in_time(item_of(question), reply)
    assert seconds < 1.0
    assert result == check(len(moves), sum(m - 1 for m in moves), solver=len(lines) - 1)
    trace = step_trace(item_of(question), reply)
    assert [(r["check"], r["moves"]) for r in trace] == [("same", 0)] + [("valid", m) for m in moves] + [("answer", 0)]


REPLY_XYZ_5_8_LINES = [
    "(x(y - 4x) + 9y(y - 4x))(x - z)(z - x)(y - 5z)", "(xy - 4x^2 + 9y^2 - 36xy)(x - z)(z - x)(y - 5z)",
    "(-4x^2 - 35xy + 9y^2)(x - z)(z - x)(y - 5z)",
    "[4x^2(x^2 - 2xz + z^2) + 35xy(x^2 - 2xz + z^2) - 9y^2(x^2 - 2xz + z^2)](y - 5z)",
    "[4x^4 - 8x^3z + 4x^2z^2 + 35xy(x^2 - 2xz + z^2) - 9y^2(x^2 - 2xz + z^2)](y - 5z)",
    "[4x^4 - 8x^3z + 4x^2z^2 + 35x^3y - 70x^2yz + 35xyz^2 - 9y^2(x^2 - 2xz + z^2)](y - 5z)",
    "(4x^4 - 8x^3z + 4x^2z^2 + 35x^3y - 70x^2yz + 35xyz^2 - 9x^2y^2 + 18xy^2z - 9y^2z^2)(y - 5z)"]


def test_a_step_with_no_route_found_gets_no_point_and_the_next_step_compares_with_the_step_before_it():
    """Steps 13 to 16 of a reply to xyz/5/8 after its step 8. The check of routes keeps steps 13 to 15, but the
    count finds no route to them: each of their 3 terms needs a sign from the product (x - z)(z - x), and the term
    9y^2 has no sign - to give. Step 16 gets its count from step 8."""
    trace = step_trace(claude_item_of(QUESTION_XYZ_5_8), tagged_reply_of(REPLY_XYZ_5_8_LINES, None))
    assert [(r["check"], r["moves"]) for r in trace] == [("valid", 1), ("valid", 5), ("valid", 1)] + [
        ("unconfirmed", None)] * 3 + [("valid", 17)]


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("line, moves", [("(-4x^2 - 35xy + 9y^2)(xz - x*x - z(z - x))(y - 5z)", 2),
                                         ("(-4x^2 - 35xy + 9y^2)(xz - x^2 - z(z - x))(y - 5z)", 3)])
@pytest.mark.parametrize("no_point", [REPLY_XYZ_5_8_LINES[3:4], ["(4x^2 + 35xy - 9y^2)(x - z)(x - z)(y - 5z)"] * 50])
def test_a_step_after_steps_with_no_point_gets_1_point_and_its_skipped_steps_when_the_count_finds_its_route(
        make_item, make_reply, line, moves, no_point):
    """The last valid step is step 8 of a reply to xyz/5/8. Then come step 13, with no route found, or 50 steps
    that change the signs of 2 sums (no moves reach them). The next step is 2 or 3 moves from step 8, and its count
    needs a search: it gets 1 point and its skipped steps. Only the work of the reply stops the searches."""
    reply = make_reply(REPLY_XYZ_5_8_LINES[:3] + no_point + [line], None)
    trace = step_trace(make_item(QUESTION_XYZ_5_8), reply)
    assert [(r["check"], r["moves"], r["skipped"]) for r in trace[3:]] == [
        (r["check"], None, 0) for r in trace[3:-1]] + [("valid", moves, moves - 1)]
    assert {r["check"] for r in trace[3:-1]} == ({"unconfirmed"} if len(no_point) == 1 else {"unreachable"})
    assert check_reply(make_item(QUESTION_XYZ_5_8), reply)["valid_steps"] == 4


def test_the_step_from_a_level_5_question_to_its_solver_line_10_gets_1_point_and_9_skipped_steps():
    """The changed part is the question: its 32 raw products are above the limit of the A* search. The route of the
    solver gives the count of 10 moves."""
    question = make_question("x", 5, 0)
    lines = solver_lines(question)
    reply = reply_of([lines[10]] + lines[11:], lines[-1])
    trace = step_trace(item_of(question), reply)
    assert [(r["check"], r["moves"]) for r in trace] == [("valid", 10)] + [("valid", 1)] * (len(lines) - 11) + [
        ("answer", 0)]
    assert check_reply(item_of(question), reply) == check(len(lines) - 10, 9, solver=94)


def test_each_reply_gets_the_same_check_with_and_without_the_counts_of_other_replies_in_the_cache():
    """The second reply spends work on 2 far steps before its step to line 3, and the first reply has the count of
    that step. The last reply, the first eighth of the long reply of random routes, spends all its work. The check of
    each reply with empty caches is the same as its check after the other replies, in 2 orders."""
    question = make_question("x", 5, 0)
    lines = solver_lines(question)
    random_lines = long_step_lines("random routes in a random order").splitlines()
    replies = [(item_of(question), reply_of([lines[3]] + lines[4:], lines[-1])),
               (item_of(question), reply_of([lines[10], lines[20], lines[3]] + lines[21:], lines[-1])),
               (item_of(question), reply_of(lines[::10] + [lines[-1]], lines[-1])),
               (item_of(TARGET), "\n".join(random_lines[:len(random_lines) // 8]) + "\n</think>\n\nFINAL ANSWER: "
                + solver_lines(TARGET)[-1])]
    cold = []
    for item, reply in replies:
        clear_caches()
        cold.append(check_reply(item, reply))
    clear_caches()
    assert [check_reply(item, reply) for item, reply in replies] == cold
    assert [check_reply(item, reply) for item, reply in reversed(replies)] == cold[::-1]


def written(expression, reverse: bool) -> str:
    """The text of an expression with each factor in its order (or in the reverse order), and * between factors."""
    parts = []
    for position, item in enumerate(reversed(expression.terms) if reverse else expression.terms):
        factors = []
        for factor in reversed(item.factors) if reverse else item.factors:
            if isinstance(factor, Sum):
                factors.append(f"({written(factor, reverse)})")
            elif isinstance(factor, Power):
                factors.append(factor.variable if factor.exponent == 1 else f"{factor.variable}^{factor.exponent}")
            else:
                factors.append(str(factor))
        sign = ("-" if item.sign < 0 else "") if position == 0 else (" - " if item.sign < 0 else " + ")
        parts.append(sign + ("*".join(factors) or "1"))
    return "".join(parts)


def shuffled(expression: Sum, rng: random.Random) -> Sum:
    """The expression with the terms of each sum and the factors of each term in a random order."""
    terms = [Term(item.sign, tuple(rng.sample([shuffled(f, rng) if isinstance(f, Sum) else f for f in item.factors],
                                              len(item.factors)))) for item in expression.terms]
    return Sum(tuple(rng.sample(terms, len(terms))))


@pytest.mark.parametrize("level, seed, first, second", [(4, 1, 20, 40), (5, 0, 30, 45)])
def test_the_check_of_a_reply_does_not_depend_on_the_order_of_the_terms_and_the_factors_of_its_steps(level, seed, first,
                                                                                                      second):
    """Replies with the solver lines first and second: the first line in its order, in the reverse order and in 2
    random orders of its terms and factors, and the second line in a random order. Each count takes the 2 steps in the
    order of their forms (moves.ordered_step). Thus each reply gets the same check with empty caches, and also after
    the other replies."""
    question, rng = make_question("x", level, seed), random.Random(level)
    route = solve(parse(question))
    starts = [written(route[first], False), written(route[first], True)] + [
        written(shuffled(route[first], rng), False) for _ in range(2)]
    replies = [tagged_reply_of([start, written(shuffled(route[second], rng), False)], text(route[-1]))
               for start in starts]
    cold = []
    for reply in replies:
        clear_caches()
        cold.append(check_reply(claude_item_of(question), reply))
    assert cold == [cold[0]] * len(replies) and cold[0]["valid_steps"] == 2
    clear_caches()
    assert [check_reply(claude_item_of(question), reply) for reply in replies] == cold


def test_a_step_back_that_undoes_a_distribution_gets_no_point():
    question = "(x + 2)(x - 3)(x + 4)(x - 5)"
    lines = ["(x(x - 3) + 2(x - 3))(x + 4)(x - 5)", "(x(x - 3) + 2(x - 3))(x(x - 5) + 4(x - 5))",
             "(x + 2)(x - 3)(x(x - 5) + 4(x - 5))", "(x(x - 3) + 2(x - 3))(x*x - 5x + 4(x - 5))"]
    trace = step_trace(item_of(question), reply_of(lines, None))
    assert [(r["moves"], r["check"]) for r in trace] == [(1, "valid"), (1, "valid"), (None, "unreachable"),
                                                         (1, "valid")]


ZERO_SUM_STEPS = [("(x - 1)(x + 1)", "x^2 - 1 + x(1 - 1)"), ("(x - 1)(x + 1)", "x(1 - 1) + x^2 - 1"),
                  ("(x - 1)(x + 1)", "x^2 - 1 + (1 - 1)x"), ("(x - 1)(x + 1)", "(1 - 1)x + x^2 - 1"),
                  ("(x + 2)(x - 3)(x + 4)", "x^3 + 3x^2 - 10x - 24 + x(0 + 0)"),
                  ("(x + 2)(x - 3)(x + 4)", "x(0 + 0) + x^3 + 3x^2 - 10x - 24")]


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("question, step", ZERO_SUM_STEPS)
def test_a_step_with_a_sum_of_value_0_gets_no_point_and_the_next_steps_get_their_points(make_item, make_reply,
                                                                                         question, step):
    """A move never makes a sum of value 0 from sums that are not 0. Thus no moves reach such a step, as the first
    step or as a later step. It gets no point, and the next steps compare with the step before it."""
    lines = solver_lines(question)[1:]
    item, clean = make_item(question), make_reply(lines, lines[-1])
    for position in (0, 1, len(lines) - 1):
        reply = make_reply(lines[:position] + [step] + lines[position:], lines[-1])
        assert check_reply(item, reply) == check_reply(item, clean) == check(len(lines), 0, solver=len(lines))
        assert score(item, reply) == 1.0
        assert step_trace(item, reply)[position]["check"] == "unreachable"


ROOT_FALSE_LINES = ["√4 = 3", "\\sqrt{4} = 3", "\\sqrt[3]{8} = 3", "∛27 = 4", "∜16 = 3", "√2 = 1.41421356",
                    "√(x^2) = x", "√(x^2 + 1) = x + 1", "4^(1/2) = 3", "x^(1/2)*x^(1/2) = 2x", "x^{1/2} = x",
                    "√x = x^(1/3)", "2√2 = √7", "√(x^2 + 1/10^100) = x", "√(10^60 + 1) - 10^30 = 0",
                    "√(x^2*y^2) = xy", "x^(-1) = x", "x^0.5 = x", "√√16 = 4", "\\sqrt{x^2 + 2x + 1} = x - 1",
                    "√(x - 50) = 2", "\\sqrt\t{4} = 3", "|x| = -1", "|x| = x", "\\lvert x \\rvert = -1",
                    "\\left| x \\right| = x", "|x - 3| = 3 - x", "√" + "7" * 5000 + " = 0",
                    "\\sqrt{" + "7" * 5000 + "} = 0", "||x| - 1| = |x| - 1", "|x^2 - x| = x^2 - x",
                    "\\lvert x \\rvert + 2\\lvert y \\rvert = -1", "\\sqrt{4}^2 = 5", "\\sqrt{4}^{2} = 5",
                    "\\sqrt[3]{8}^2 = 5", "\\sqrt{x}^2 = -x"]
ROOT_TRUE_LINES = ["√4 = 2", "\\sqrt{4} = 2", "√2*√2 = 2", "(x + √2)(x - √2) = x^2 - 2", "∛(-8) = -2",
                   "\\sqrt[3]{x^3} = x", "4^(1/2) = 2", "x^(1/2)*x^(1/2) = x", "x^0.5*x^0.5 = x", "√(-4) = 2",
                   "√(10^60 + 1) - 10^30 = 1/(√(10^60 + 1) + 10^30)", "1/√2 = √2/2", "√8 = 2√2",
                   "√(4x^2) = 2√(x^2)", "√(x^2) = -x + 2x - x + √(x^2)", "x^(-1) = 1/x", "√√16 = 2",
                   "\\sqrt{(x + 1)^2} * \\sqrt{(x + 1)^2} = x^2 + 2x + 1", "√x^2 = 7", "1/2√3 = 7", "√(x^2) = |x|",
                   "√(x^2) = \\lvert x \\rvert", "\\sqrt\t{4} = 2", "\\sqrt[\t3\t]{8} = 2", "|x| = √(x^2)",
                   "|x|^2 = x^2", "|2x| = 2|x|", "\\lvert x - 1 \\rvert = |1 - x|", "|x||y| = 7", "\\sqrt{4}^2 = 4",
                   "\\sqrt[3]{8}^2 = 4", "\\sqrt{x}^2 = x"]
SHORT_FRACTION_FALSE_LINES = ["\\frac12 = 1", "\\frac 1 2 = 1", "\\dfrac12 = 1", "\\tfrac\t1\t2 = 1", "\\frac1x = x",
                              "\\frac x2 = x", "\\frac{x}2 = x", "\\frac1{x} = x", "\\frac{x^{2}}2 = x^2",
                              "\\frac{\\frac12}3 = \\frac12"]
SHORT_FRACTION_TRUE_LINES = ["\\frac12 = 0.5", "\\frac 1 2 = 1/2", "\\dfrac12x = x/2", "\\frac1x = 1/x",
                             "\\frac x2 = 0.5x", "\\frac{x}2 = \\frac x2", "\\frac{x^{2}}2 = x^2/2",
                             "\\frac{\\frac12}3 = \\frac16"]
MIXED_NUMBER_LINES = ["2\\frac{1}{2} = \\frac{5}{2}", "2\\frac12 = 1", "2 \\frac{1}{2} = 2.5",
                      "x\\frac12 + x\\frac12 = x", "\\frac{5}{2} = 2\\frac{1}{2}", "2\\frac{1}{2}x = 2.5x",
                      "x^2 + 2\\dfrac{1}{2} = x^2 + 2.5", "12\\,\\tfrac34 = 12.75", "-2\\frac12 = -2.5",
                      "\\sqrt{4} + 2\\frac12 = 4.5"]
PRODUCT_BEFORE_A_FRACTION_LINES = ["2\\frac{x}{2} = 2x", "2 \\cdot \\frac{1}{2} = 2", "2 \\times \\frac12 = 2.5",
                                   "2*\\frac{1}{2} = 2.5", "2\\frac{1}{x} = 2", "(2)\\frac12 = 2.5", "0.5\\frac12 = 1",
                                   "x^2\\frac12 = x^2"]
NEGATIVE_EXPONENT_FALSE_LINES = ["x^-1 = x", "2^-1 = 2", "x^- 2 = x^2", "3x^-1y = 3xy"]
NEGATIVE_EXPONENT_TRUE_LINES = ["x^-1 = 1/x", "2^-1 = 0.5", "x^-2 = x^{-2}", "3x^-1y = 3y/x",
                                "(x - 9)(x + 4) = **x^2 - 5x** - 36"]
SUPERSCRIPT_MINUS_FALSE_LINES = ["x⁻¹ = x", "2⁻¹ = 2", "x⁻² = x", "3x⁻¹y = 3xy", "(x + 1)⁻¹ = x + 1", "x⁻¹⁰ = x^-1"]
SUPERSCRIPT_MINUS_TRUE_LINES = ["x⁻¹ = 1/x", "2⁻¹ = 0.5", "x⁻² = x^-2", "3x⁻¹y = 3y/x", "x²x⁻¹ = x",
                                "(x + 1)⁻¹ = 1/(x + 1)"]
DELIMITER_FALSE_LINES = ["x + $x$ = 3x", "$x$ + x = 3x", "x + $x$ = $x$ + 2x", "x + \\(x\\) = 3x", "2 + $3$ = 6",
                         "$x \\cdot x$ + $2x$ = $x^2 + 3x$", "x + \\[x\\] = \\[x\\] + 2x", "$$x$$ + x = $$x$$",
                         "x + `x` = `x` + 2x", "`x` * `(x - 9)` = `x^2 - 9`"]
DELIMITER_TRUE_LINES = ["x + $x$ = 2x", "$x$ + x = 2x", "x + $x$ = $2x$", "x + \\(x\\) = 2x", "2 + $3$ = 5",
                        "$x \\cdot x$ + $2x$ = $x^2 + 2x$", "$$x$$ + x = 2x", "x + \\[x\\] = 2x", "$x$$x$ = x^2",
                        "\\(x\\)\\(x\\) = x^2", "x + `x` = 2x", "`x` * `(x - 9)` = `x^2 - 9x`"]
BOLD_FALSE_LINES = ["**x** + x = 3x", "**2** + 3 = 6", "**x + x** = 3x", "x + **x** = 3x", "**x**^2 = x^3",
                    "**x** * **x** = 2x", "(x - 9)(x + 4) = **x^2 - 5x** - 37", "**x**^2(x - 4) = x^3 - 4x^2 + 1"]
BOLD_TRUE_LINES = ["**x** + x = 2x", "**2** + 3 = 5", "x + **x** = 2x", "**x**^2 = x^2", "**x** * **x** = x^2",
                   "**x**^2(x - 4) = x^3 - 4x^2", "x**2 = x^2", "**x**2 = 2x", "**x**2 = x^3", "**x**(x - 1) = x",
                   "x**-1 = 1/x"]
FACTORIAL_FALSE_LINES = ["3! = 7", "(2 + 1)! = 7", "3 ! = 7", "0! = 0", "x + 3! = x + 7", "3!x = 7x",
                         "2(2 + 1)! = 6", "(3!)! = 6", "3!^2 = 6", "{3}! = 7", "\\left(2 + 1\\right)! = 7", "$3$! = 7",
                         "**3!** = 7", "1000! = 5", "\\sqrt{4!} = 5", "2^{3!} = 8", "(2^3)! = 8"]
FACTORIAL_TRUE_LINES = ["3! = 6", "(2 + 1)! = 6", "0! = 1", "x + 3! = x + 6", "3!x = 6x", "2(2 + 1)! = 12",
                        "(3!)! = 720", "3!^2 = 36", "1000! = 1000 \\cdot 999!", "\\sqrt{4!} = 2\\sqrt{6}",
                        "2^{3!} = 64", "(2^3)! = 40320"]
FACTORIAL_NO_CHECK_LINES = ["x! = 1", "(x^2 - 1)! = 5", "(-1)! = 5", "1001! = 5", "3!! = 3", "3! ! = 3",
                            "x^3! = x^6", "2^3! = 7", "2^(3)! = 7", "2^{3}! = 7", "x**3! = 5", "x²! = 5", "√4! = 5",
                            "√(4)! = 5", "\\sqrt{4}! = 5", "\\frac{6}{3}! = 5", "0.5! = 5", "(1/2)! = 5", "|-3|! = 5",
                            "(x - x + 3)! = 7", "(x + 1)! = (x + 1)x!", "x! = x", "2 != 3", "3!= 7",
                            "x^2 - 1 != x^2 + 1"]
FACTORIAL_STEPS = ["(x^2 - 1)!", "(x^2 - 1) !", "\\left(x^2 - 1\\right)!", "$(x^2 - 1)$!", "x^2 - 1!", "-1 + x²!",
                   "-1 + x*x!"]
ABSOLUTE_VALUE_STEPS = ["|{}|", "\\lvert {} \\rvert", "\\left| {} \\right|", "\\vert {} \\vert", "\\bigl| {} \\bigr|",
                        "\\big| {} \\big|", "\\left\\vert {} \\right\\vert", "2 + |{}| - 2"]


def delimited_terms(line: str, opening: str, closing: str) -> str:
    """The line with math delimiters or bold marks around each term of its sum, not in parentheses: x^2 - 8x(x - 1) is
    $x^2$ - $8x(x - 1)$."""
    pieces, depth, start = [], 0, 0
    for position, character in enumerate(line):
        depth += (character == "(") - (character == ")")
        if depth == 0 and line[position:position + 3] in (" + ", " - "):
            pieces.append(f"{opening}{line[start:position]}{closing}{line[position:position + 3]}")
            start = position + 3
    return "".join(pieces) + f"{opening}{line[start:]}{closing}"


@pytest.mark.parametrize("question_set", SETS)
def test_one_step_to_the_expanded_polynomial_gets_a_score_far_below_1(question_set):
    for level in (4, 5):
        question = make_question(question_set, level, 0)
        expanded = solver_lines(question)[-1]
        result = check_reply(item_of(question), reply_of([expanded], expanded))
        assert result["valid_steps"] == 1 and result["correct"] and 0 < result["score"] <= 0.2


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("line", ["x(x - 1) = x^2 + x", "x^2 - 8x = x(x - 8) = x^2 + 8x",
                                  f"{LINES[2]} = {LINES[3]} = x^3 + 1", "x \\cdot x = x^3",
                                  "(x-1)(x-8) == x^2 - 9x - 8", "2*10 = 21", "**(-3)(-8) = -24**",
                                  "x^2 - 8x, 3 \\cdot 8 = 25", "• x(x - 1) = x^2 + x", "x = 2", "2 = x",
                                  "x^2 - 8x = 2*10 = 20", "2*10 = 21x", "x = 2x - 1234567891",
                                  "x(x - 1) = 2, x^2 - x", "1073741824*2147483648 = 1",
                                  "(x + 1)^9 + x = (x + 1)^9 + 2x - 1234567891", "x" * 25 + " = 2", "x" * 25 + " = x",
                                  "((x - 3)^12)^12 = x", "x - 1 = ((x - 3)^12)^12", "x^13 = 2",
                                  "(x + 1)^11 = (x + 1)(x + 1)^10 + 1", "x" + " + x" * 1000 + " = 2",
                                  "x = x + 12345678901234567890", "x^0 = 2", "x⁰ = 2", "(x - 1)^0 = 0",
                                  "(" * 21 + "x" + ")" * 21 + " = 2", "(" * 5000 + "x" + ")" * 5000 + " = 2",
                                  "x^12345678901234567890 = x", "x" + "²" * 5000 + " = x",
                                  "1" + "0" * 5000 + " = 0", "x⁰x = 2x - 1234567891", "x/2 = x", "0.5x = x",
                                  "\\frac{x}{2} = x", "x \\div 2 = x", "2.5 = 2", "(x^2 - 1)/(x - 1) = x - 1",
                                  "x/(x - 1234567891) = 2"] + ROOT_FALSE_LINES + SHORT_FRACTION_FALSE_LINES
                         + PRODUCT_BEFORE_A_FRACTION_LINES + NEGATIVE_EXPONENT_FALSE_LINES
                         + SUPERSCRIPT_MINUS_FALSE_LINES + DELIMITER_FALSE_LINES + BOLD_FALSE_LINES
                         + FACTORIAL_FALSE_LINES, ids=short_id)
def test_a_step_line_with_an_equality_of_2_different_expressions_fails_the_reply(make_item, make_reply, line):
    reply = make_reply(LINES + [line], ANSWER)
    assert check_reply(make_item(QUESTION), reply) == check(17, 0, failed=True)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("line", ["x(x - 8) = x^2 - 8x", "x*x = x squared", "Distribute -3 to (x - 7) = -3x + 21",
                                  "x \\cdot x = x^2", "-(x - 1) = - x + 1", f"{LINES[1]} = {LINES[2]}",
                                  "x^2 - 8x -> x^2 + 8x", "x + 1 is not x - 1", "x(x + 1), x(x - 8) = x^2 - 8x",
                                  "2*10 = 20", "x^2 - 8x = x^2 - 2*4x", "2, x(x - 1) = x^2 - x, 3",
                                  "3 \\cdot 8 = 24, 24 - 3 = 21", "3 \\cdot 8 =",
                                  "x(x - 8) = x^2 - 8x; x(x - 1) = x^2 - x", "x•x = x²", "8•(-2) = -16",
                                  "x, 2*10 = 20, y", "x - 1, x(x - 8) = x^2 - 8x, x + 1",
                                  "(x + 1)^11 = (x + 1)(x + 1)^10", "x" * 25 + " = x^25", "x^13 = x*x^12",
                                  "((x - 3)^12)^12 = (x - 3)^144", "x" + " + x" * 1000 + " = 1001x",
                                  "x = x + 0", "x^0 = 1", "x⁰y = y", "(x - 1)^0 = 1",
                                  "(" * 21 + "x" + ")" * 21 + " = x", "(" * 5000 + "x" + ")" * 5000 + " = x",
                                  "12345678901234567890 + x = x + 12345678901234567890",
                                  "x*x^12345678901234567889 = x^12345678901234567890",
                                  "2^100 = 1267650600228229401496703205376", "x" + "²" * 5000 + " = x" + "²" * 5000,
                                  "1" + "0" * 5000 + " = 10^5000", "x/2 + x/2 = x", "\\frac{x}{2} = 0.5x",
                                  "2.5 = 5/2", "(x^2 - 1)/(x - 1) = x + 1",
                                  "(x^2 - 1234567891^2)/(x - 1234567891) = x + 1234567891", "1/2x = 2", "x/0 = 5",
                                  ".5x = x/2", "x/2 + .5x = x"]
                         + ROOT_TRUE_LINES + SHORT_FRACTION_TRUE_LINES + MIXED_NUMBER_LINES
                         + NEGATIVE_EXPONENT_TRUE_LINES + SUPERSCRIPT_MINUS_TRUE_LINES + DELIMITER_TRUE_LINES
                         + BOLD_TRUE_LINES + FACTORIAL_TRUE_LINES, ids=short_id)
def test_an_equality_of_equal_expressions_or_with_a_word_on_one_side_changes_nothing(make_item, make_reply, line):
    for lines in (LINES[:6] + [line] + LINES[6:], LINES + [line]):
        assert check_reply(make_item(QUESTION), make_reply(lines, ANSWER)) == check(17, 0)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("line", FACTORIAL_NO_CHECK_LINES)
def test_a_side_with_an_other_factorial_or_with_2_readings_of_a_factorial_gets_no_check(make_item, make_reply, line):
    """The fail check gives a value only to the factorial of an integer from 0 to 1000. The argument is a number, or a
    group in parentheses with no variable that the parser reads. A factorial directly after an exponent or a root, and
    !!, have 2 readings. The sign != is "not equal": its = is not an equality."""
    for lines in (LINES[:6] + [line] + LINES[6:], LINES + [line]):
        assert check_reply(make_item(QUESTION), make_reply(lines, ANSWER)) == check(17, 0)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("step", FACTORIAL_STEPS)
def test_a_step_with_a_factorial_gets_no_point(make_item, make_reply, step):
    """A ! directly after a number, a variable, a superscript or ")" is a factorial: the part is not a candidate."""
    item, reply = make_item("(x - 1)(x + 1)"), make_reply([step], "x^2 - 1")
    assert check_reply(item, reply) == check(0, 5, solver=6)
    assert step_trace(item, reply)[:-1] == []


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("pattern", ["({})!", "{}!"])
def test_a_last_step_with_a_factorial_gets_no_point(make_item, make_reply, pattern):
    reply = make_reply(LINES[:-1] + [pattern.format(LINES[-1])], ANSWER)
    assert check_reply(make_item(QUESTION), reply) == check(16, 1)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
def test_a_sign_of_a_factorial_after_a_word_or_before_an_equal_sign_keeps_the_parts_around_it(make_item, make_reply):
    """An other ! is punctuation: it cuts the line. The sign != is "not equal": it also cuts the line."""
    for lines in ([f"Wait! I see {line}" for line in LINES], [f"Good! {line}" for line in LINES],
                  [f"{line} != {line} + 1" for line in LINES]):
        assert check_reply(make_item(QUESTION), make_reply(lines, ANSWER)) == check(17, 0)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("pattern", ABSOLUTE_VALUE_STEPS)
def test_a_step_with_an_absolute_value_gets_no_point(make_item, make_reply, pattern):
    reply = make_reply([pattern.format("x^2 - 1")], "x^2 - 1")
    assert check_reply(make_item("(x - 1)(x + 1)"), reply) == check(0, 5, solver=6)
    reply = make_reply(LINES[:-1] + [pattern.format(LINES[-1])], ANSWER)
    assert check_reply(make_item(QUESTION), reply) == check(16, 1)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
def test_a_sign_of_an_absolute_value_between_words_keeps_the_parts_around_it(make_item, make_reply):
    lines = [f"Apply the property of distributive property on the first binomial terms. | Expanded: {line}"
             for line in LINES]
    assert check_reply(make_item(QUESTION), make_reply(lines, ANSWER)) == check(17, 0)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("opening, closing", [("$", "$"), ("$$", "$$"), ("\\(", "\\)"), ("\\[", "\\]"), ("`", "`"),
                                              ("**", "**")])
def test_math_delimiters_and_bold_marks_around_the_terms_of_the_steps_do_not_change_the_step_check_and_the_fail_check(
        make_item, make_reply, opening, closing):
    lines = [delimited_terms(line, opening, closing) for line in LINES]
    wrong = delimited_terms("x^3 - 12x^2 + 35x - 25", opening, closing)
    for last, failed in ((lines[-1], False), (wrong, True)):
        reply = make_reply(lines + [f"{lines[-2]} = {last}"], ANSWER)
        assert check_reply(make_item(QUESTION), reply) == check(17, 0, failed=failed)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("line", ["x != y", "x !== y", "x^2 - 1 <= x^2", "x^2 + 1 >= 2x",
                                  "x^2 - 8x ==> x^2 + 8x"])
def test_the_comparison_signs_and_the_arrow_are_not_equalities(make_item, make_reply, line):
    for lines in (LINES[:6] + [line] + LINES[6:], LINES + [line]):
        assert check_reply(make_item(QUESTION), make_reply(lines, ANSWER)) == check(17, 0)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("pattern", ["• STEP: {}", "•STEP: {}", "STEP: • {}", "STEP: •{}"])
def test_a_bullet_sign_at_the_start_of_a_step_line_is_a_bullet(make_item, make_reply, pattern):
    lines = "\n".join(pattern.format(line) for line in LINES)
    reply = make_reply([], ANSWER).replace("I expand the product.\n", lines)
    assert check_reply(make_item(QUESTION), reply) == check(17, 0)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("line", ["x" + "²" * 5000, "x^" + "2" * 5000, "x^" + "0" * 5000 + "2", "x + " + "7" * 5000],
                         ids=short_id)
def test_a_number_or_an_exponent_of_more_than_15_digits_is_not_a_step_and_gives_no_error(make_item, make_reply, line):
    for lines in (LINES[:6] + [line] + LINES[6:], LINES + [line]):
        assert check_reply(make_item(QUESTION), make_reply(lines, ANSWER)) == check(17, 0)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("line", ["((x - 3)^12)^12", "x" * 25, "x" * 25 + " = 0x + x^25"])
def test_a_product_of_more_than_24_factors_is_not_a_step(make_item, make_reply, line):
    for lines in (LINES[:6] + [line] + LINES[6:], LINES + [line]):
        assert check_reply(make_item(QUESTION), make_reply(lines, ANSWER)) == check(17, 0)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("line, failed", [("(x + 1)^10 + x = (x + 1)^10 + 2x - 1234567891", True),
                                          ("(x + 1)^10 + y = (x + 1)^10 + 2y - 987654323", True),
                                          ("(x + 1)^10 + x = (x + 1)^10 + (1 + 2*(1073741824*2147483648 - 1))x", True),
                                          ("(x + 1)^10 + x = x + (x + 1)^10", False),
                                          ("(x + 1)^10 + x = (x+1)^10 + x", False),
                                          ("(x + 1)^11 = (x + 1)(x + 1)^10", False),
                                          ("(x + 1)^11 = (x + 1)(x + 1)^10 + 1", True)])
def test_above_1024_raw_products_the_values_at_points_from_a_hash_of_the_steps_decide(make_item, make_reply, line,
                                                                                      failed):
    """The 3 false equalities have the same value on the 2 sides at the point of the step check (expressions.POINT
    and PRIME)."""
    for lines in (LINES[:6] + [line] + LINES[6:], LINES + [line]):
        assert check_reply(make_item(QUESTION), make_reply(lines, ANSWER)) == check(17, 0, failed=failed)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("right, failed", [("2", True), ("1001x", False)])
def test_a_part_of_more_than_2000_tokens_is_not_a_step_but_its_equality_gets_the_check(make_item, make_reply, right,
                                                                                      failed):
    line = "x" + " + x" * 1000 + " = " + right
    for lines in (LINES[:6] + [line] + LINES[6:], LINES + [line]):
        assert check_reply(make_item(QUESTION), make_reply(lines, ANSWER)) == check(17, 0, failed=failed)


def test_a_line_with_no_step_tag_gets_no_check_of_its_equalities():
    reply = reply_of(LINES, ANSWER).replace("</think>", "x(x - 1) = x^2 + x\n</think>\nx = x + 1")
    assert check_reply(item_of(QUESTION), reply) == check(17, 0)


@pytest.mark.parametrize("answer", ["x^3 - 12x^2 + 35x - 25", "x^3 - 12x^2 + 35x", QUESTION,
                                    "x^3 - 12x^2 + 32x + 3x - 24", "x^3 - 12x^2 + 35x - 24 + 0x",
                                    "x*x^2 - 12x^2 + 35x - 24", "not a polynomial", None])
def test_a_wrong_answer_or_an_answer_that_is_not_expanded_gets_0(answer):
    result = check_reply(item_of(QUESTION), reply_of(LINES, answer))
    assert (result["correct"], result["score"], result["valid_steps"]) == (False, 0.0, 17)


def test_a_reply_with_no_think_end_gets_0():
    assert check_reply(item_of(QUESTION), reply_of(LINES, ANSWER).replace("</think>", "")) == NO_STEP


def test_the_order_of_the_terms_of_the_answer_has_no_effect():
    for answer in ["-24 + 35x - 12x^2 + x^3", "35x + x^3 - 24 - 12x^2", "x^{3} - 12 x^{2} + 35 x - 24"]:
        assert score(item_of(QUESTION), reply_of(LINES, answer)) == 1.0


def test_the_steps_are_only_the_step_lines_of_the_thinking():
    untagged = "\n".join(f"{bullet}{line}" for bullet, line in zip(["", "1. ", "Then "] * 6, LINES))
    assert check_reply(item_of(QUESTION), f"{untagged}\n</think>\nFINAL ANSWER: {ANSWER}") == NO_POINT
    after = "\n".join(f"STEP: {line}" for line in LINES) + f"\nFINAL ANSWER: {ANSWER}"
    assert check_reply(item_of(QUESTION), f"</think>\n{after}") == NO_POINT
    two_ends = reply_of(LINES[:3], None) + "\n</think>\n" + reply_of(LINES[3:], ANSWER)
    assert check_reply(item_of(QUESTION), two_ends) == check(2, FEWEST_OF_THE_SOLVER_LINES[2])


def test_a_think_block_after_the_first_think_end_is_thinking_and_the_text_between_the_blocks_is_not():
    first = "\n".join(f"STEP: {line}" for line in LINES[:6])
    later = "\n".join(f"STEP: {line}" for line in LINES[6:])
    answer = f"FINAL ANSWER: {ANSWER}"
    outside = f"{first}\n</think>\n{later}\n<think>\nI check it.\n</think>\n{answer}"
    assert check_reply(item_of(QUESTION), outside) == check(5, FEWEST_OF_THE_SOLVER_LINES[5])
    inside = f"{first}\n</think>\nI check it.\n<think>\n{later}\n</think>\n{answer}"
    assert check_reply(item_of(QUESTION), inside) == check(17, 0)
    not_closed = f"{first}\n</think>\n{answer}\n<think>\n{later}"
    assert check_reply(item_of(QUESTION), not_closed) == check(5, FEWEST_OF_THE_SOLVER_LINES[5])


def test_an_explicit_think_starts_the_thinking_only_at_the_start_of_the_reply():
    """The chat template of Qwen 3.5 ends the prompt with <think>: thus the reply is thinking from its first token. When
    the reply starts with <think>, after only spaces and new lines, the thinking starts after it. Else a <think> before
    the first </think> is text of the thinking: a false equality before it fails the reply, and a valid step before it
    gives its point. The read of a Claude reply does not use the tags."""
    product, expanded = "(x + 2)(x - 3)(x + 4)", "x^3 + 3x^2 - 10x - 24"
    clean = reply_of([product, "(x^2 - x - 6)(x + 4)", expanded], expanded)
    hidden = "I expand.\nSTEP: (x^2 - x - 6)(x + 4) = 7\n<think>\n" + clean
    assert check_reply(item_of(product), hidden) == {**check_reply(item_of(product), clean), "failed": True,
                                                       "score": 0.0}
    first = "\n".join(f"STEP: {line}" for line in LINES[:6])
    later = "\n".join(f"STEP: {line}" for line in LINES[6:])
    answer = f"FINAL ANSWER: {ANSWER}"
    for before in ["STEP: 2 = 3", "I expand it.\nSTEP: x = 2\nFINAL ANSWER: x^3"]:
        reply = f"{before}\n<think>\n{first}\n{later}\n</think>\n{answer}"
        assert check_reply(item_of(QUESTION), reply) == check(17, 0, failed=True), before
    plain = "\n".join(f"STEP: {line}" for line in LINES[1:]) + f"\n</think>\n{answer}"
    for start in ["<think>", "<think>\n", "\n\n<think>\n", " \t\n <think>"]:
        assert check_reply(item_of(QUESTION), start + plain) == check_reply(item_of(QUESTION), plain) == check(17, 0)
    for inside in [f"{first}\n<think>\n{later}", f"{first}\n{later}\n<think>\nI check it.",
                   f"<think>\n{first}\n<think>\n{later}"]:
        assert check_reply(item_of(QUESTION), f"{inside}\n</think>\n{answer}") == check(17, 0), inside
    assert score(claude_item_of(QUESTION), f"STEP: 2 = 3\n<think>\n{first}\n{later}\n</think>\n{answer}") == 0.0


def test_the_answer_is_the_last_final_answer_line_after_the_last_think_end():
    in_thinking = reply_of(LINES, None).replace("</think>", f"FINAL ANSWER: {ANSWER}\n</think>")
    assert check_reply(item_of(QUESTION), in_thinking) == check(17, 0, correct=False)
    for wrong_then_correct in [f"FINAL ANSWER: x^3\nFINAL ANSWER: {ANSWER}", f"FINAL ANSWER: x^3 = {ANSWER}"]:
        with_answer = reply_of(LINES, None).replace("FINAL ANSWER: I cannot expand it.", wrong_then_correct)
        assert score(item_of(QUESTION), with_answer) == 1.0
    for no_answer in [f"\\boxed{{{ANSWER}}}", f"The answer: {ANSWER}", f"FINAL ANSWER: {ANSWER}\nFINAL ANSWER: x^3"]:
        assert score(item_of(QUESTION), reply_of(LINES, None).replace("FINAL ANSWER: I cannot expand it.",
                                                                      no_answer)) == 0.0


def test_a_final_answer_line_in_a_new_thinking_part_after_the_last_think_end_is_never_the_answer():
    thinking = reply_of(LINES, None).removesuffix("FINAL ANSWER: I cannot expand it.")
    correct, wrong = f"FINAL ANSWER: {ANSWER}", "FINAL ANSWER: x^3"
    assert score(item_of(QUESTION), f"{thinking}{correct}\n<think>\n{wrong}") == 1.0
    assert score(item_of(QUESTION), f"{thinking}No answer.\n<think>\n{correct}") == 0.0
    assert step_trace(item_of(QUESTION), f"{thinking}No answer.\n<think>\n{correct}")[-1]["answer"] is False


STEP_TAGS = ["STEP: {}", "Step: {}", "step: {}", "Step 1: {}", "STEP 12: {}", "*   Step 1: {}", "- STEP: {}",
             "• step 3: {}", "**Step 1:** {}", "**STEP:** {}", "Step 1. {}", "Step 2) {}", "  Step 4 : {}"]
NO_STEP_TAGS = ["STEP {}", "Then STEP: {}", "STEPS: {}", "Step one: {}", "The step: {}", "Stepping: {}"]


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("pattern", STEP_TAGS + NO_STEP_TAGS)
def test_a_step_tag_is_the_word_step_at_the_start_of_a_line_with_an_optional_number(make_item, make_reply, pattern):
    lines = "\n".join(pattern.format(line) for line in LINES)
    reply = make_reply([], ANSWER).replace("I expand the product.\n", lines)
    expected = check(17, 0) if pattern in STEP_TAGS else NO_POINT
    assert check_reply(make_item(QUESTION), reply) == expected


ANSWER_TAGS = ["FINAL ANSWER: {}", "Final answer: {}", "final answer: {}", "**Final Answer:** {}",
               "**Final Answer**: {}", "- FINAL ANSWER: {}", "### Final Answer: {}", "FINAL ANSWER:\n{}",
               "Final Answer:\n\n  {}", "FINAL ANSWER: $$\n{}\n$$", "FINAL ANSWER: \\[\n{}\n\\]",
               "FINAL ANSWER: \\boxed{{\n{}\n}}"]
NO_ANSWER_TAGS = ["FINAL ANSWER {}", "The FINAL ANSWER: {}", "Final answers: {}", "FINAL ANSWER IS: {}"]


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("pattern", ANSWER_TAGS + NO_ANSWER_TAGS)
def test_an_answer_tag_is_final_answer_then_a_colon_and_the_answer_can_be_on_the_next_line(make_item, make_reply,
                                                                                          pattern):
    reply = make_reply(LINES, None).replace("FINAL ANSWER: I cannot expand it.", pattern.format(ANSWER))
    result = check_reply(make_item(QUESTION), reply)
    if pattern in ANSWER_TAGS:
        assert result == check(17, 0)
    else:
        assert result["score"] == 0.0 and not result["correct"]


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("next_line", ["STEP: {}", "Step 18: {}", "**Step 18:** {}", "\n  STEP: {}"])
def test_an_empty_answer_line_never_takes_its_answer_from_a_step_line(make_item, make_reply, next_line):
    reply = make_reply(LINES, None).replace("FINAL ANSWER: I cannot expand it.",
                                            "FINAL ANSWER:\n" + next_line.format(ANSWER))
    assert check_reply(make_item(QUESTION), reply) == check(17, 0, correct=False)
    assert step_trace(make_item(QUESTION), reply)[-1]["check"] != "answer"


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("answer_line", ["FINAL ANSWER: 0", "FINAL ANSWER: $0$", "FINAL ANSWER: 0.",
                                         "FINAL ANSWER: none", "FINAL ANSWER: see the next line",
                                         "FINAL ANSWER: \\text{none}"])
def test_an_answer_line_with_an_answer_text_never_takes_its_answer_from_the_next_line(make_item, make_reply,
                                                                                       answer_line):
    """The answer line has a text after its tag: a letter or a digit, after the removal of the LaTeX commands. Thus its
    answer is this text, also when it is not a polynomial."""
    reply = make_reply(LINES, None).replace("FINAL ANSWER: I cannot expand it.", f"{answer_line}\n{ANSWER}")
    assert check_reply(make_item(QUESTION), reply) == check(17, 0, correct=False)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("pattern", ["FINAL ANSWER: {}", "FINAL ANSWER:  {}", "**FINAL ANSWER:** {}",
                                     "- FINAL ANSWER: {}", "FINAL ANSWER: $ {}$"])
def test_a_minus_sign_after_a_tag_is_a_sign(make_item, make_reply, pattern):
    """The text after a tag has no bullet: its minus sign is a sign, also with a space after it. Thus the answer
    - 24 + 35x - 12x^2 + x^3 is correct. A bullet before the tag stays a bullet. The last step line has the same text in place of the last solver line."""
    answer = "- 24 + 35x - 12x^2 + x^3"
    reply = make_reply(LINES[:-1] + [answer], None).replace("FINAL ANSWER: I cannot expand it.", pattern.format(answer))
    assert check_reply(make_item(QUESTION), reply) == check(17, 0)
    wrong = make_reply(LINES, None).replace("FINAL ANSWER: I cannot expand it.", pattern.format("- " + ANSWER))
    assert check_reply(make_item(QUESTION), wrong) == check(17, 0, correct=False)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
def test_a_bullet_at_the_start_of_the_answer_on_the_next_line_is_a_bullet(make_item, make_reply):
    """The answer on the line after an empty answer tag: a bullet at the start of this line is a bullet, as at the start
    of each line of the parser. A minus sign with no space after it is a sign."""
    for answer, correct in ((f"- {ANSWER}", True), ("-24 + 35x - 12x^2 + x^3", True), ("- x^3 + 12x^2", False)):
        reply = make_reply(LINES, None).replace("FINAL ANSWER: I cannot expand it.", f"FINAL ANSWER:\n{answer}")
        assert check_reply(make_item(QUESTION), reply) == check(17, 0, correct=correct), answer


MARKUP_AROUND_THE_ANSWER = ["{}", "${}$", "$${}$$", "$ {} $.", "\\({}\\)", "\\[{}\\]", "\\boxed{{{}}}",
                            "$\\boxed{{{}}}$", "$\\boxed{{{}}}$.", "$$ \\boxed{{{}}} $$", "**{}**", "{}**", "*{}*",
                            "`{}`", "{}.", "**{}.**", "\\displaystyle {}", "({})", "x^3 = {}",
                            "(x - 3)(x - 1)(x - 8) = {}", "$$(x - 3)(x - 1)(x - 8) = {}$$", "\\{{x\\}} = {}"]
NOT_ONLY_MARKUP = ["|{}|", "-|{}|", "\\lvert {} \\rvert", "\\left| {} \\right|", "\\vert {} \\vert", "\\|{}\\|",
                   "‖{}‖", "\\lfloor {} \\rfloor", "⌊{}⌋", "\\lceil {} \\rceil", "\\sin({})", "sin({})", "f({})",
                   "\\exp({})", "\\det({})", "({})!", "{}!", "({})'", "{}%", "\\overline{{{}}}", "\\text{{{}}}",
                   "\\mathbb{{E}}[{}]", "\\int ({})", "~({})", "{} \\pmod 2", "{} (mod 2)", "|{}", "{}|",
                   "{} = 0", "The answer is {}", "{} (expanded)", "{}, x > 0", "\\{{{}\\}}", "$\\{{{}\\}}$",
                   "\\left\\{{ {} \\right\\}}", "\\boxed{{\\{{{}\\}}}}", "\\{{{}", "{}\\}}", "\\{{{})", "({}\\}}"]


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("place", ["FINAL ANSWER: {}", "FINAL ANSWER:\n{}"])
@pytest.mark.parametrize("pattern", MARKUP_AROUND_THE_ANSWER + NOT_ONLY_MARKUP)
def test_the_answer_is_the_expanded_polynomial_with_only_markup_around_it(make_item, make_reply, place, pattern):
    """The answer is the text after the last = of the answer text, and it must be the expanded polynomial. Only markup
    can be around it: $, \\(, \\), \\[, \\], \\boxed, `, a period at its end and the emphasis * and ** of markdown. A
    sign | or a function around the polynomial changes its value, and a word can be a function. Thus |x^3 - 12x^2 +
    35x - 24| and sin(x^3 - 12x^2 + 35x - 24) are not the expanded polynomial. \\{ and \\} are not markup: they
    write a set."""
    answer = place.format(pattern.format(ANSWER))
    reply = make_reply(LINES, None).replace("FINAL ANSWER: I cannot expand it.", answer)
    expected = check(17, 0, correct=pattern in MARKUP_AROUND_THE_ANSWER)
    assert check_reply(make_item(QUESTION), reply) == expected


def test_an_answer_of_more_than_max_tokens_tokens_or_with_no_token_is_no_answer():
    assert answer_text_tokens("x" + " + x" * 999) is not None
    assert answer_text_tokens("x" + " + x" * 1000) is None
    assert answer_text_tokens("$$ .") is None


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("answer, correct", [("x² - 1", True), ("x^2 - 1", True), ("|x² - 1|", False),
                                             ("|x^2 - 1|", False), ("{x^2 - 1}", True), ("\\{x^2 - 1\\}", False),
                                             ("\\{x² - 1\\}", False)])
def test_an_answer_in_an_absolute_value_or_in_a_set_is_not_the_expanded_polynomial(make_item, make_reply, answer,
                                                                                    correct):
    """|x² - 1| is not one polynomial, and \\{x^2 - 1\\} is a set: the reply has no answer, also in its trace. The
    braces of LaTeX with no backslash are a group: {x^2 - 1} is the polynomial."""
    lines = solver_lines("(x - 1)(x + 1)")
    result = check_reply(make_item("(x - 1)(x + 1)"), make_reply(lines, answer))
    assert result == check(len(lines) - 1, 0, correct=correct, solver=len(lines) - 1)
    trace = step_trace(make_item("(x - 1)(x + 1)"), make_reply(lines, answer))
    assert (trace[-1]["check"] == "answer") == correct


def shortest_route(question: str) -> list[str]:
    """A route of D*(question) moves: each move lowers D* by 1. It is a shortest route where D* is exact."""
    expression, route = parse(question), [question]
    while found := [e for e in sum_moves(expression) if fewest(e) == fewest(expression) - 1]:
        expression = found[0]
        route.append(text(expression))
    return route


def test_a_chain_on_one_step_line_gets_1_point_and_the_skipped_steps_of_its_moves():
    question = make_question("x", 4, 10)
    route = shortest_route(question)
    assert len(route) - 1 == fewest(parse(question)) == 17
    reply = "STEP: " + " = ".join(route) + f"\n</think>\nFINAL ANSWER: {route[-1]}"
    assert check_reply(item_of(question), reply) == check(1, 16, solver=41)
    solver_chain = "STEP: $" + " = ".join(LINES) + f"$\n</think>\nFINAL ANSWER: {ANSWER}"
    assert check_reply(item_of(QUESTION), solver_chain) == check(1, FEWEST_OF_THE_SOLVER_LINES[0] - 1)


def test_the_step_of_a_line_is_its_last_valid_candidate():
    reply = reply_of([f"{LINES[1]} = {LINES[2]}"] + LINES[3:], ANSWER)
    assert check_reply(item_of(QUESTION), reply) == check(16, 1)
    trace = step_trace(item_of(QUESTION), reply)
    assert [(r["expression"], r["moves"], r["skipped"], r["check"], r["valid"]) for r in trace[:3]] == [
        (LINES[1], 1, 0, "chain", False), (LINES[2], 2, 1, "valid", True), (LINES[3], 1, 0, "valid", True)]
    false_end = reply_of([f"{LINES[1]} = {LINES[2]} = x^3 + 1"] + LINES[3:], ANSWER)
    assert check_reply(item_of(QUESTION), false_end) == check(16, 1, failed=True)


def test_the_lines_again_give_no_more_points():
    assert check_reply(item_of(QUESTION), reply_of(LINES + LINES[1:] + LINES, ANSWER)) == check(17, 0)


def test_a_reorder_of_the_question_or_of_a_valid_step_gets_no_point():
    question = "(x + 8)(x - 5)(x - 1)(x + 7)(x + 8)"
    reorders = ["(x + 8)(x - 5)(x + 7)(x - 1)(x + 8)", "(x + 8)(x - 5)(x + 7)(x + 8)(x - 1)"]
    assert [remaining(parse(e)) for e in [question] + reorders] == [104, 101, 94]
    assert check_reply(item_of(question), reply_of(reorders, None))["valid_steps"] == 0
    lines = solver_lines(question)
    step_reorder = "8(x - 5)(x + 7)(x + 8)(x - 1) + x(x - 5)(x + 7)(x + 8)(x - 1)"
    assert check_reply(item_of(question), reply_of(lines[:2] + [step_reorder], None))["valid_steps"] == 1
    assert check_reply(item_of(question), reply_of(lines[:2] + [step_reorder] + lines[2:4], None))["valid_steps"] == 3


def test_a_wrong_step_does_not_stop_the_count_and_gets_no_point():
    wrong = LINES[:5] + ["x^3 - 8x^2 - x(x - 9) - 3(x - 1)(x - 8)", "x^3 + 7"] + LINES[5:]
    assert check_reply(item_of(QUESTION), reply_of(wrong, ANSWER)) == check(17, 0)


def test_a_reply_with_code_gets_0_and_no_error():
    code = "STEP: __import__('os').system('echo pwned')\nSTEP: exec('x = 1')\nSTEP: (lambda: x)()"
    assert score(item_of(QUESTION), f"{code}</think>FINAL ANSWER: __import__('os')") == 0.0


LONG_NUMBER = "9" * 4400
RANDOM_PIECES = [" ", "  ", "\t", "\u00a0", "\\sqrt", "\\sqrt[", "[", "]", "\\frac", "\\left", "\\right", "\\lvert",
                 "\\rvert", "\\cdot", "^", "**", "{", "}", "(", ")", "|", "√", "∛", "²", "x", "y", "z", "xy", "0", "1",
                 "2", "3", "12", "0.5", "9" * 20, "+", "-", "−", "*", "/", ".", ",", "$", LONG_NUMBER,
                 f"√{LONG_NUMBER}", f"\\sqrt{{{LONG_NUMBER}}}", f"\\sqrt[{LONG_NUMBER}]", f"^{LONG_NUMBER}",
                 f"^{{{LONG_NUMBER}}}", f"^{{1/{LONG_NUMBER}}}", f"/{LONG_NUMBER}", f"\\frac{{{LONG_NUMBER}}}{{3}}",
                 f"0.{LONG_NUMBER}", f".{LONG_NUMBER}", f"|{LONG_NUMBER}|", f"\\lvert -{LONG_NUMBER} \\rvert", "!",
                 "!=", "1000!"]
RANDOM_TAGS = ["", "", "", "STEP: ", "FINAL ANSWER: ", "</think>", "<think>"]


def random_side(rng: random.Random) -> str:
    return "".join(rng.choice(RANDOM_PIECES) for _ in range(rng.randint(1, 12)))


def random_line(rng: random.Random) -> str:
    """Random pieces, an equality of 2 sides of random pieces, or a solver line with random pieces in it, maybe after
    a tag."""
    choice = rng.random()
    if choice < 0.3:
        line = random_side(rng)
    elif choice < 0.7:
        line = f"{random_side(rng)} = {random_side(rng)}"
    else:
        characters = list(rng.choice(LINES))
        for _ in range(rng.randint(1, 3)):
            characters.insert(rng.randint(0, len(characters)), rng.choice(RANDOM_PIECES))
        line = "".join(characters)
    return rng.choice(RANDOM_TAGS) + line


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
def test_a_reply_of_random_text_gets_a_score_and_no_error(make_item, make_reply):
    """Random lines of tabs, \\sqrt, \\frac, ^, {, }, |, !, √, digits and signs, equalities of them, and solver lines
    with them, in both reply formats. Numbers of more than 4,300 digits come in each place: alone, in roots, in
    exponents, in fractions, in decimal numbers and in absolute values. The score reads any text: it never raises an
    error."""
    rng = random.Random(13)
    for _ in range(150):
        lines = [random_line(rng) for _ in range(rng.randint(1, 8))]
        result = check_reply(make_item(QUESTION), make_reply(lines, rng.choice([ANSWER, random_line(rng)])))
        assert set(result) == set(NO_STEP) and 0.0 <= result["score"] <= 1.0


def test_the_trace_gives_each_candidate_with_its_moves_and_its_check():
    trace = step_trace(item_of(QUESTION), reply_of(LINES[:3] + [LINES[1], "x + 1"], ANSWER))
    assert [(r["expression"], r["remaining"], r["moves"], r["check"], r["valid"]) for r in trace] == [
        (LINES[0], 17, 0, "same", False), (LINES[1], 16, 1, "valid", True), (LINES[2], 15, 1, "valid", True),
        (LINES[1], 16, None, "repeated", False), ("x + 1", None, None, "wrong", False),
        (ANSWER, 0, 14, "answer", False)]
    assert trace[-1]["answer"] and not trace[0]["answer"] and trace[-1]["skipped"] == 14


REPLY_CASES = {
    "solver steps": (LINES, LINES[-1]),
    "solver steps after the question": (LINES[1:], LINES[-1]),
    "steps again and back": ([LINES[i] for i in (0, 1, 0, 1, 2, 1, 2, 3, 3, 0)], LINES[-1]),
    "wrong steps": (LINES[:5] + ["x^3 - 8x^2 - x(x - 9) - 3(x - 1)(x - 8)", "x^3 + 7"] + LINES[5:], LINES[-1]),
    "larger steps": (["(x-3)(x-1)(x-8)", "(x^2 - 4x + 3)(x - 8)", "x^3 - 12x^2 + 35x - 24"], "x^3 - 12x^2 + 35x - 24"),
    "a chain": ([" = ".join(LINES)], LINES[-1]),
    "no step": ([], LINES[-1]),
    "a wrong answer": (LINES, "x^3 - 12x^2 + 35x - 25"),
    "the question as the answer": (LINES[:4], QUESTION),
    "no polynomial in the answer": (LINES, None),
    "an answer in math marks": (LINES[:4], "$x^3 - 12x^2 + 35x - 24$"),
}


@pytest.mark.parametrize("name", REPLY_CASES)
def test_a_claude_reply_gets_the_check_and_the_trace_of_the_same_lines_in_the_thinking(name):
    lines, answer = REPLY_CASES[name]
    thinking_reply, tagged_reply = reply_of(lines, answer), tagged_reply_of(lines, answer)
    assert check_reply(claude_item_of(QUESTION), tagged_reply) == check_reply(item_of(QUESTION), thinking_reply)
    assert step_trace(claude_item_of(QUESTION), tagged_reply) == step_trace(item_of(QUESTION), thinking_reply)


def test_only_the_step_lines_before_the_last_final_answer_line_give_steps():
    item = claude_item_of(QUESTION)
    untagged = "\n".join(LINES) + f"\nFINAL ANSWER: {LINES[-1]}"
    assert check_reply(item, untagged) == NO_POINT
    after = f"FINAL ANSWER: {LINES[-1]}\n" + "\n".join(f"STEP: {line}" for line in LINES)
    assert check_reply(item, after) == NO_POINT
    two_answers = tagged_reply_of(LINES[:4], "x^3") + "\n" + tagged_reply_of(LINES[4:], LINES[-1])
    assert check_reply(item, two_answers) == check(17, 0)
    wrong_last = tagged_reply_of(LINES, LINES[-1]) + "\nFINAL ANSWER: x^3"
    assert check_reply(item, wrong_last) == check(17, 0, correct=False)


def test_a_claude_reply_with_no_final_answer_line_gets_0():
    reply = "\n".join(f"STEP: {line}" for line in LINES)
    assert check_reply(claude_item_of(QUESTION), reply) == NO_STEP
    assert check_reply(claude_item_of(QUESTION), reply + "\nFINAL ANSWER:") == check(17, 0, correct=False)


def test_the_tags_can_come_after_spaces_and_the_answer_is_the_text_after_the_last_equals_sign_of_its_line():
    item = claude_item_of(QUESTION)
    indented = "\n".join(f"  STEP: {line}" for line in LINES) + f"\n\tFINAL ANSWER: {LINES[-1]}"
    assert score(item, indented) == 1.0
    for final in [f"{QUESTION} = {LINES[-1]}", f"\\boxed{{{LINES[-1]}}}"]:
        assert score(item, tagged_reply_of(LINES, final)) == 1.0
    for final in [f"{LINES[-1]} = {QUESTION}", f"${LINES[-1]}$ (expanded)"]:
        assert score(item, tagged_reply_of(LINES, final)) == 0.0


def test_the_item_selects_the_read_and_the_text_of_the_reply_never_selects_it():
    thinking_reply, tagged_reply = reply_of(LINES, LINES[-1]), tagged_reply_of(LINES, LINES[-1])
    assert score(claude_item_of(QUESTION), thinking_reply) == 1.0
    assert check_reply(item_of(QUESTION), tagged_reply) == NO_STEP
    assert check_reply(item_of(QUESTION), "</think>\n" + tagged_reply) == NO_POINT
    assert score(claude_item_of(QUESTION), "</think>\n" + tagged_reply) == 1.0
    all_in_thinking = tagged_reply + "\n</think>\nI expanded it."
    assert check_reply(item_of(QUESTION), all_in_thinking) == check(17, 0, correct=False)
    assert score(claude_item_of(QUESTION), all_in_thinking) == 1.0
    not_claude = {"source": "polynomial_expansion", "id": "own", "metadata": {"question": QUESTION, "claude": False}}
    assert score(not_claude, thinking_reply) == 1.0 and score(not_claude, tagged_reply) == 0.0


def test_the_trace_of_a_claude_reply_gives_the_candidates_of_the_step_lines_then_the_answer():
    reply = f"Product: {QUESTION}\n" + tagged_reply_of(LINES[1:3] + [LINES[1]], LINES[-1]) + "\nSTEP: x + 1"
    trace = step_trace(claude_item_of(QUESTION), reply)
    assert [(r["expression"], r["moves"], r["check"]) for r in trace] == [
        (LINES[1], 1, "valid"), (LINES[2], 1, "valid"), (LINES[1], None, "repeated"), (LINES[-1], 14, "answer")]


def long_text(make_line, characters: int = CHARACTERS_OF_32768_TOKENS) -> str:
    parts, size, index = [], 0, 0
    while size < characters:
        line = make_line(index)
        parts.append(line)
        size, index = size + len(line) + 1, index + 1
    return "\n".join(parts)


def level_5_lines() -> list[str]:
    return [line for seed in range(8) for s in SETS for line in solver_lines(make_question(s, 5, seed))]


def noise_line(index: int) -> str:
    rng = random.Random(index)
    return "".join(rng.choice(["x", "y", "+", "-", "(", ")", "2", "^", "*", " ", "=", "3x", "x^2"]) for _ in range(60))


def walk_lines(question: str, seed: int) -> list[str]:
    """The states of random routes of one move from the question, in a random order: most steps are not reached from
    the step before them, or skip moves."""
    rng, lines = random.Random(seed), []
    for _ in range(40):
        expression = parse(question)
        while (found := list(sum_moves(expression))) and rng.random() < 0.97:
            expression = rng.choice(found)
            lines.append(text(expression))
    rng.shuffle(lines)
    return lines


EDITS = [" ", "*", "(", ")", "+", "-", "2", "x", "y", "z", "^2", "^"]


def edited(line: str, rng: random.Random) -> str:
    """The line with 1 to 3 random edits: an insert of a piece, or a removal of a character."""
    characters = list(line)
    for _ in range(rng.randint(1, 3)):
        position = rng.randint(0, len(characters))
        if rng.random() < 0.5:
            characters[position:position] = list(rng.choice(EDITS))
        elif characters:
            del characters[min(position, len(characters) - 1)]
    return "".join(characters)


def edited_lines(question: str, seed: int, characters: int = CHARACTERS_OF_32768_TOKENS) -> str:
    """Every 1st, 2nd, 3rd, 5th or 10th state of random routes, a new route after each 200 lines, and random edits in
    30 % of the lines. Most edited lines are wrong: the next step is far from the last valid step, and its count
    takes the A* search. The work of the reply counts the estimates of this search."""
    rng, lines = random.Random(seed), []

    def make_line(index: int) -> str:
        if index % 200 == 0:
            expression, states = parse(question), []
            while found := list(sum_moves(expression)):
                expression = rng.choice(found)
                states.append(text(expression))
            lines[:] = states[rng.randint(1, 4) - 1::rng.choice([1, 2, 3, 5, 10])]
        line = lines[index % len(lines)]
        return edited(line, rng) if rng.random() < 0.3 else line

    return long_text(make_line, characters)


TARGET = make_question("xyz", 5, 1)
HALF = CHARACTERS_OF_32768_TOKENS // 2
THIRD = CHARACTERS_OF_32768_TOKENS // 3
FACTORIALS_OF_1000 = "\\cdot ".join(["1000!"] * 23)
LONG_STEPS = {
    "loop of the solver steps": lambda: long_text(lambda i, lines=solver_lines(TARGET): lines[i % len(lines)]),
    "distinct expanded lines": lambda: long_text(lambda i, lines=level_5_lines(): f"{lines[i % len(lines)]} ({i})"),
    "one long sum": lambda: " + ".join(["x"] * (CHARACTERS_OF_32768_TOKENS // 4 + 1)),
    "deep parentheses": lambda: "(" * HALF + "x" + ")" * HALF,
    "a chain of distinct parts": lambda: " = ".join(f"x^2 + {i}x - {i}" for i in range(HALF // 8)),
    "random math noise": lambda: long_text(noise_line),
    "every other solver step": lambda: long_text(lambda i, lines=solver_lines(TARGET)[::2]: lines[i % len(lines)]),
    "every third solver step": lambda: long_text(lambda i, lines=solver_lines(TARGET)[::3]: lines[i % len(lines)]),
    "random routes in a random order": lambda: long_text(lambda i, lines=walk_lines(TARGET, 5): lines[i % len(lines)]),
    "one long product of numbers": lambda: "*".join(["999999999999999^12"] * (HALF // 9)) + " = 1",
    "short lines of nested powers": lambda: long_text(lambda i: f"(((x+{i})^12)^12)^12"),
    "short lines of nested sums": lambda: long_text(lambda i: f"(((x+{i})^12+1)^12+1)^12"),
    "large true equalities": lambda: long_text(lambda i: f"(x+{i})^11 = (x+{i})(x+{i})^10"),
    "deep parentheses with an equality": lambda: "(" * (HALF - 4) + "x" + ")" * (HALF - 4) + " = x",
    "lines with the exponent 0": lambda: long_text(lambda i: f"(x + {i})^0 = 1"),
    "lines with fractions": lambda: long_text(lambda i: f"x/{i + 2} + x/{i + 2} = 2x/{i + 2}"),
    "lines with short fractions": lambda: long_text(
        lambda i: f"\\frac{i % 9 + 1}2x + \\frac1{{{i + 2}}}x = {i % 9 + 1}x/2 + x/{i + 2}"),
    "fractions with a divisor 0 at the point": lambda: long_text(
        lambda i: f"(x^2 - 1234567891^2)/(x - 1234567891) + {i} = x + 1234567891 + {i}"),
    "lines with 3 roots": lambda: long_text(lambda i: f"(√2 + √{i + 3})^2 = {i + 5} + 2√{2 * (i + 3)}"),
    "lines with roots of xyz": lambda: long_text(lambda i: f"√(x^2y^2 + {i})*√(x^2y^2 + {i}) = x^2y^2 + {i} + 0z"),
    "edited lines of random routes": lambda: edited_lines(TARGET, 8),
    "lines with 56 cube roots": lambda: long_text(lambda i: " + ".join(f"∛{i + k}" for k in range(2, 30)) + " = "
                                                  + " + ".join(f"∛{i + k}" for k in reversed(range(2, 30)))),
    "lines with cube roots of numbers of 800 digits": lambda: long_text(
        lambda i: f"∛({10 ** 800 + i}) + ∛2 = ∛2 + ∛({10 ** 800 + i})"),
    "lines with exponents of 4,400 digits": lambda: long_text(
        lambda i, power=f"|x|^{{{'9' * 4400}}}": f"{power} + {i} = {i} + {power}"),
    "deep parentheses with factorials": lambda: "(" * THIRD + "1 + 1" + ")!" * THIRD + " = 2",
    "lines with 46 factorials of 1000": lambda: long_text(
        lambda i: f"{FACTORIALS_OF_1000}\\cdot x + {i} = {i} + x\\cdot {FACTORIALS_OF_1000}"),
}


def clear_caches():
    from polynomial_expansion import expressions, fewest, moves, parser, reals, steps
    fewest.clear_caches()
    reals.real_points.cache_clear()
    reals.contexts.cache_clear()
    parser.cached_segments.cache_clear()
    parser.factorial.cache_clear()
    steps.cached_side_parts.cache_clear()
    moves.form_profile.cache_clear()
    moves.raw_profile.cache_clear()
    moves.divides.cache_clear()
    moves.form_polynomial.cache_clear()
    moves.form_coefficients.cache_clear()
    moves.COUNTS.clear()
    moves.SUCCESSORS.clear()
    steps.question_facts.cache_clear()
    expressions.hashed_points.cache_clear()


TIME_RUNS = 3
REFERENCE_ROUNDS = 1_500_000
REFERENCE_SECONDS = 0.105


def reference_work() -> int:
    """A fixed work of the interpreter: arithmetic on small integers, with almost no memory. It does not use the score,
    thus a change of the score does not change its time."""
    total = 0
    for number in range(REFERENCE_ROUNDS):
        total = (total * 31 + number) % 1_000_000_007
    return total


def core_slowdown() -> float:
    """The CPU time of reference_work divided by REFERENCE_SECONDS, and not less than 1. REFERENCE_SECONDS is the CPU
    time of reference_work on a free core of a machine where the score of a reply of 32,768 tokens takes at most 1 s.
    On a slower core, or on a core that 2 processes share, the slowdown is above 1."""
    start = time.process_time()
    reference_work()
    return max(1.0, (time.process_time() - start) / REFERENCE_SECONDS)


def checked_in_time(item: dict, reply: str) -> tuple[float, dict]:
    """The lowest CPU time of the score of the reply with empty caches, and its check. A run of 1 s or more gets a new
    run, up to TIME_RUNS runs (the module docstring). The check divides the time of such a run by the slowdown of the
    core directly after it. For the next runs, the slowdown is the mean of the slowdowns directly before and after. A
    run of less than 1 s keeps its CPU time."""
    best, before = None, None
    for _ in range(TIME_RUNS):
        clear_caches()
        start = time.process_time()
        result = check_reply(item, reply)
        seconds = time.process_time() - start
        if seconds >= 1.0:
            after = core_slowdown()
            seconds /= after if before is None else (before + after) / 2
            before = after
        best = seconds if best is None else min(best, seconds)
        if best < 1.0:
            break
    return best, result


def fake_cpu_time(monkeypatch, step: float):
    """A CPU time that increases by step seconds at each read: each run of the score takes step seconds, and so does
    reference_work. Thus the slowdown is step / REFERENCE_SECONDS."""
    monkeypatch.setattr(time, "process_time", functools.partial(next, itertools.count(0.0, step)))
    monkeypatch.setitem(globals(), "reference_work", lambda: 0)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
def test_the_time_check_keeps_the_cpu_time_of_a_run_of_less_than_1_second(make_item, make_reply, monkeypatch):
    fake_cpu_time(monkeypatch, 0.5)
    seconds, result = checked_in_time(make_item(QUESTION), make_reply(LINES, ANSWER))
    assert seconds == 0.5 and result == check(17, 0)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
def test_the_time_check_divides_a_run_of_1_second_or_more_by_the_slowdown(make_item, make_reply, monkeypatch):
    fake_cpu_time(monkeypatch, 1.5)
    seconds, result = checked_in_time(make_item(QUESTION), make_reply(LINES, ANSWER))
    assert seconds == pytest.approx(REFERENCE_SECONDS) and result == check(17, 0)


@functools.lru_cache(maxsize=None)
def long_step_lines(name: str) -> str:
    """The step lines of a long reply. The 2 reply formats get the same lines."""
    return "\n".join(f"STEP: {line}" for line in LONG_STEPS[name]().splitlines())


CLAUDE_LONG_STEPS = ["random routes in a random order", "lines with the exponent 0", "large true equalities",
                     "lines with fractions", "loop of the solver steps", "edited lines of random routes"]
LONG_REPLIES = [(name, False) for name in LONG_STEPS] + [(name, True) for name in CLAUDE_LONG_STEPS]


def long_reply_check(case: tuple) -> tuple:
    """The CPU time of the score of a long reply with empty caches, its characters and its check. A Claude reply
    (claude True) has the same step lines and no thinking."""
    name, claude = case
    tag = "\nFINAL ANSWER: " if claude else "\n</think>\n\nFINAL ANSWER: "
    reply = long_step_lines(name) + tag + solver_lines(TARGET)[-1]
    seconds, result = checked_in_time((claude_item_of if claude else item_of)(TARGET), reply)
    return seconds, len(reply), result


@pytest.fixture(scope="module")
def long_reply_checks() -> dict:
    """The checks of the long replies, in 4 processes. Each process reads its own CPU time. It divides a time of 1 s
    or more by the slowdown of its core (checked_in_time)."""
    with multiprocessing.get_context("fork").Pool(4) as pool:
        return dict(zip(LONG_REPLIES, pool.map(long_reply_check, LONG_REPLIES, chunksize=1)))


@pytest.mark.parametrize("name", LONG_STEPS)
def test_the_score_of_a_reply_of_32768_tokens_takes_less_than_1_second_with_empty_caches(name, long_reply_checks):
    seconds, characters, result = long_reply_checks[name, False]
    assert characters >= CHARACTERS_OF_32768_TOKENS and seconds < 1.0
    assert result["correct"]
    assert result["score"] == 1.0 or name != "loop of the solver steps"


@pytest.mark.parametrize("name", CLAUDE_LONG_STEPS)
def test_the_score_of_a_claude_reply_of_32768_tokens_takes_less_than_1_second_with_empty_caches(name,
                                                                                               long_reply_checks):
    """The 4 slowest long replies, the loop of the solver steps with the score 1, and the edited lines. A Claude reply
    has the same step lines and no thinking: the time of the read of its steps and of its answer is the same."""
    seconds, characters, result = long_reply_checks[name, True]
    assert characters >= CHARACTERS_OF_32768_TOKENS and seconds < 1.0
    assert result["correct"]
    assert result["score"] == 1.0 or name != "loop of the solver steps"
    assert result == long_reply_checks[name, False][2]


LONG_DECIMAL = "0." + "9" * 8900


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("line, failed", [(f"∛{LONG_DECIMAL} + 0 = ∛{LONG_DECIMAL}", False),
                                          (f"∛{LONG_DECIMAL} = 0", True), ("∛" + "7" * 4000 + " = 0", True)],
                         ids=short_id)
def test_the_score_of_one_line_with_a_root_of_a_number_of_8900_digits_takes_less_than_1_second(make_item, make_reply,
                                                                                              line, failed):
    """The power of decimal reads each digit of its number. Thus the check rounds the number to 10 more digits than
    the check first. The true equality gets no check: its bound needs more than 3,200 digits."""
    seconds, result = checked_in_time(make_item(QUESTION), make_reply(LINES + [line], ANSWER))
    assert seconds < 1.0
    assert result == check(17, 0, failed=failed)


@pytest.mark.parametrize("make_item, make_reply", [(item_of, reply_of), (claude_item_of, tagged_reply_of)])
@pytest.mark.parametrize("line, failed", [
    ("((((((x+1)^12)^12)^12)^12)^12)^12", False), ("(((((((x+1)^12)^12)^12)^12)^12)^12)^12", False),
    ("((((((x+1)^12)^12)^12)^12)^12)^12 = x", True), ("((((((x+1)^12)^12)^12)^12)^12)^12 = (x+1)^2985984", False),
    ("((((((x+1)^12+1)^12+1)^12+1)^12+1)^12+1)^12", False),
    ("((((((x+1)^12+1)^12+1)^12+1)^12+1)^12+1)^12 = x", True)])
def test_the_score_of_one_line_of_nested_powers_takes_less_than_1_second_with_empty_caches(make_item, make_reply, line,
                                                                                          failed):
    reply = make_reply([line], solver_lines(TARGET)[-1])
    seconds, result = checked_in_time(make_item(TARGET), reply)
    assert seconds < 1.0
    assert (result["correct"], result["valid_steps"], result["failed"]) == (True, 0, failed)
