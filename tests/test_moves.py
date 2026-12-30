"""Tests of the moves of the solver properties on any route, of the count of the moves between 2 steps, and of the
fewest moves to the expanded polynomial. A search over all moves is the independent check."""
import heapq
import random
from collections import deque

import pytest

from polynomial_expansion.expressions import Sum, Term, text
from polynomial_expansion.fewest import PROGRAM_RAW_PRODUCTS, fewest
from polynomial_expansion.moves import (COUNT_WORK, COUNTS, SEARCH_WORK, SUCCESSORS, Budget, Step,
                                        assignments, common_sums, divides, is_merged_monomial,
                                        move_count, moves_between, one_move, primitive, profiles_allow,
                                        quotient, raw_profile, reachable, search_count, short_count,
                                        step_form, successors, sum_moves, sum_partition, sums_divide,
                                        sums_product, term_form)
from polynomial_expansion.parser import parse
from polynomial_expansion.questions import LEVELS, SETS, make_question
from polynomial_expansion.solver import polynomial, remaining, size, solve

QUESTION = "(x - 3)(x - 1)(x - 8)"
REPLY_X_3_0 = ["(x + 2)(x - 3)(x + 4)", "(x(x - 3) + 2(x - 3))(x + 4)", "(x*x - 3x + 2(x - 3))(x + 4)",
               "(x^2 - 3x + 2(x - 3))(x + 4)", "(x^2 - 3x + 2x - 2*3)(x + 4)", "(x^2 - 3x + 2x - 6)(x + 4)",
               "(x^2 - x - 6)(x + 4)", "x^2(x + 4) - x(x + 4) - 6(x + 4)", "x^2*x + 4x^2 - x(x + 4) - 6(x + 4)",
               "x^3 + 4x^2 - x(x + 4) - 6(x + 4)", "x^3 + 4x^2 - x*x - 4x - 6(x + 4)",
               "x^3 + 4x^2 - x^2 - 4x - 6(x + 4)", "x^3 + 4x^2 - x^2 - 4x - 6x - 6*4",
               "x^3 + 4x^2 - x^2 - 4x - 6x - 24", "x^3 + 3x^2 - 4x - 6x - 24", "x^3 + 3x^2 - 10x - 24"]


def following(expression) -> dict:
    """The form and the expression of each result of one move."""
    return {step_form(result): result for result in sum_moves(expression)}


def solver_lines(question: str) -> list[str]:
    return [text(expression) for expression in solve(parse(question))]


def search(start, goal, cap: int) -> int | None:
    """The fewest moves from start to goal by a search over all moves, or None in cap moves or less."""
    target, frontier, seen = step_form(goal), [start], {step_form(start)}
    for depth in range(1, cap + 1):
        frontier = [result for expression in frontier for key, result in following(expression).items()
                    if key not in seen and not seen.add(key)]
        if target in seen:
            return depth
    return None


def fewest_moves(start, goal, cap: int = 200_000) -> int | None:
    """The moves from start to goal by an A* search over all moves, with the estimate D*(state) - D*(goal). Where D*
    is exact, the estimate is not above the moves left: a route from a state to the goal, then to the expanded
    polynomial, is a route from the state. Thus the count is the fewest moves. None when no moves reach the goal, or
    after cap expanded states."""
    target, end = step_form(goal), fewest(goal)
    queue, best, counter = [(max(0, fewest(start) - end), 0, 0, start)], {step_form(start): 0}, 0
    while queue and counter < cap:
        _, moves, _, expression = heapq.heappop(queue)
        key = step_form(expression)
        if best[key] < moves:
            continue
        if key == target:
            return moves
        for result in sum_moves(expression):
            found = step_form(result)
            if best.get(found, moves + 2) > moves + 1:
                best[found] = moves + 1
                counter += 1
                heapq.heappush(queue, (moves + 1 + max(0, fewest(result) - end), moves + 1, counter, result))
    return None


def move_graph(question: str) -> tuple[dict, dict]:
    """The form and the expression of each state that the moves reach from the question, and the forms of the
    results of one move from each state."""
    states, edges, todo = {}, {}, [parse(question)]
    states[step_form(todo[0])] = todo[0]
    while todo:
        expression = todo.pop()
        found = following(expression)
        edges[step_form(expression)] = set(found)
        for key, result in found.items():
            if key not in states:
                states[key] = result
                todo.append(result)
    return states, edges


def reached_states(states: dict, edges: dict) -> dict:
    """The forms of the states that one or more moves reach from each state."""
    order, seen = [], set()
    for start in states:
        if start in seen:
            continue
        seen.add(start)
        stack = [(start, iter(edges[start]))]
        while stack:
            key, children = stack[-1]
            child = next(children, None)
            if child is None:
                order.append(key)
                stack.pop()
            elif child not in seen:
                seen.add(child)
                stack.append((child, iter(edges[child])))
    reach = {}
    for key in order:
        reach[key] = set().union(set(), *({child} | reach[child] for child in edges[key]))
    return reach


def exact_fewest_of_each_state(question: str) -> dict:
    """The form of each state that the moves reach from the question, and its fewest moves to the end of the moves."""
    states, edges, queue = {}, {}, deque([parse(question)])
    states[step_form(queue[0])] = queue[0]
    while queue:
        expression = queue.popleft()
        found = following(expression)
        edges[step_form(expression)] = set(found)
        for key, result in found.items():
            if key not in states:
                states[key] = result
                queue.append(result)
    back = {key: set() for key in states}
    for key, targets in edges.items():
        for target in targets:
            back[target].add(key)
    distance = {key: 0 for key, targets in edges.items() if not targets}
    queue = deque(distance)
    while queue:
        key = queue.popleft()
        for previous in back[key] - set(distance):
            distance[previous] = distance[key] + 1
            queue.append(previous)
    return {key: (states[key], distance[key]) for key in states}


def test_each_line_of_a_model_reply_to_x_3_0_is_one_move():
    pairs = list(zip(REPLY_X_3_0, REPLY_X_3_0[1:]))
    assert [moves_between(parse(a), parse(b)) for a, b in pairs] == [1] * 15


@pytest.mark.parametrize("question_set", SETS)
@pytest.mark.parametrize("level", LEVELS)
def test_each_solver_step_is_one_move(question_set, level):
    lines = solver_lines(make_question(question_set, level, 0))
    assert all(one_move(parse(a), parse(b)) for a, b in zip(lines, lines[1:]))


def walk(question: str, rng: random.Random, length: int) -> list:
    expressions = [parse(question)]
    for _ in range(length):
        found = list(following(expressions[-1]).values())
        if not found:
            break
        expressions.append(rng.choice(found))
    return expressions


def test_the_one_move_check_agrees_with_the_moves_of_each_state_of_random_routes():
    rng, checked = random.Random(28), 0
    for question in [QUESTION, "(x + 2y)(z - y)(x - 3z)", make_question("x", 4, 1)]:
        for expression in walk(question, rng, 25)[::3]:
            once = following(expression)
            twice = {key: r for result in list(once.values())[:6] for key, r in following(result).items()}
            for key, result in once.items():
                assert one_move(expression, result) and reachable(expression, result)
                checked += 1
            for key, result in twice.items():
                assert one_move(expression, result) == (key in once)
    assert checked > 100


@pytest.mark.parametrize("first, second", [
    ("(x - 3)(x - 1)", "(x - 1)(x - 3)"), ("x*1 - 3x", "-3x + x"), ("(x)(x - 1)", "x(x - 1)"),
    ("x^2 + 0x - 49", "x^2 + 0 - 49"), ("x(x - 1) + (x - 1)", "x(x - 1) + x - 1"), ("y*9z", "9yz"),
    ("x^2 + 0(x + 1)", "x^2 + 0")])
def test_a_change_of_notation_is_no_move(first, second):
    assert step_form(parse(first)) == step_form(parse(second))
    assert moves_between(parse(first), parse(second)) == 0


@pytest.mark.parametrize("first, second, moves", [
    ("(x + 2)(x - 3)", "x^2 - x - 6", 6), ("(x - 7y)(x - 7z)", "x^2 - 7xz - 7xy + 49yz", 5),
    ("(x - 3)(x - 1)", "x^2 - 4x + 3", 5), ("(x^2 - 4x + 3)(x - 8)", "x^3 - 8x^2 - 4x^2 + 32x + 3x - 24", 7),
    ("x^3 - 8x^2 - 4x^2 + 32x + 3x - 24", "x^3 - 12x^2 + 35x - 24", 2), ("x^2 - 7x + 7x - 49", "x^2 - 49", 2),
    ("-(x - 1)(x + 2)(x + 3)", "(-x^2 - x + 2)(x + 3)", 4)])
def test_a_step_on_a_shortest_route_gets_the_exact_count_of_its_moves(first, second, moves):
    assert search(parse(first), parse(second), cap=moves) == moves
    assert moves_between(parse(first), parse(second)) == moves


@pytest.mark.parametrize("first, second, moves", [
    ("(x + 2)(x - 3)(x + 4)", "(x^2 - x - 6)(x + 4)", 6),
    ("(x - 7y)(x - 7z)(y + 3z)", "(x^2 - 7xz - 7xy + 49yz)(y + 3z)", 5),
    (QUESTION, "(x^2 - 4x + 3)(x - 8)", 5), ("x^3 + (x - 3)(x - 1)", "x^3 + x^2 - 4x + 3", 5)])
def test_the_factors_and_the_terms_that_do_not_change_add_no_move(first, second, moves):
    assert moves_between(parse(first), parse(second)) == moves


def test_a_step_off_the_shortest_routes_gets_the_exact_count_of_its_moves():
    lines = solver_lines(QUESTION)
    assert search(parse(lines[0]), parse(lines[3]), cap=3) == 3
    assert fewest(parse(lines[0])) - fewest(parse(lines[3])) == 0
    assert move_count(parse(lines[0]), parse(lines[3])) == (3, True)


@pytest.mark.parametrize("first, second, moves", [
    ("(x - 3)(x - 6)(x + 2)", "x^3 + 2x^2 - 9x^2 - 18x + 18x + 36", 13),
    ("(x + 9z)(y - 3x)(z + 8x)", "xyz + 8x*xy - 3x^2z - 3*8x^2*x + 9yz*z + 9*8xyz - 27xz*z - 27*8x*xz", 8),
    ("x^2(x - 8) - 2x(x - 8) + x - 8", "x^3 - 8x^2 - (2x^2 - 16x) + x - 8", 5),
    ("2x*3x(x + 1)(y + 2)", "6x^2(xy + 2x + y + 2)", 4), ("2*3(x + 1)(x + 2)(y - 1)", "6(x^2 + 3x + 2)(y - 1)", 5)])
def test_a_step_of_a_reply_off_the_shortest_routes_gets_the_count_of_the_search(first, second, moves):
    """Steps of model replies, and 2 groups of sums with products of atoms: the search over all moves gives the
    count."""
    assert fewest_moves(parse(first), parse(second)) == moves > fewest(parse(first)) - fewest(parse(second))
    assert move_count(parse(first), parse(second)) == (moves, True)


@pytest.mark.parametrize("question_set", SETS)
@pytest.mark.parametrize("level", [4, 5])
def test_each_step_of_2_or_3_solver_steps_at_levels_4_and_5_gets_the_count_of_its_moves(question_set, level):
    """2 or 3 solver steps are a route of 2 or 3 moves, and no route is shorter: a breadth-first search over all moves
    on the changed part finds no route of 1 or 2 moves."""
    lines = solver_lines(make_question(question_set, level, 0))
    for stride in (2, 3):
        counts = [move_count(parse(a), parse(b)) for a, b in zip(lines[::stride], lines[stride::stride])]
        assert counts == [(stride, True)] * len(counts)


def test_a_step_after_the_work_of_its_reply_gets_no_search_also_with_its_count_in_the_cache():
    """The count of this step comes from the A* search. The count with the full budget goes into moves.COUNTS. A reply
    with no work left gets no search: it gets the same result before and after it."""
    COUNTS.clear()
    first = parse("(x + 9z)(y - 3x)(z + 8x)")
    second = parse("xyz + 8x*xy - 3x^2z - 3*8x^2*x + 9yz*z + 9*8xyz - 27xz*z - 27*8x*xz")
    assert move_count(first, second, Budget(work=0)) == (2, False)
    assert move_count(first, second, Budget()) == (8, True)
    assert move_count(first, second, Budget(work=0)) == (2, False)
    assert move_count(parse(QUESTION), parse(solver_lines(QUESTION)[1]), Budget(work=0)) == (1, True)


def test_after_a_step_with_no_route_found_and_steps_that_no_moves_reach_a_count_still_has_its_searches():
    """Step 13 of a model reply to xyz/5/8, after its step 8: the count finds no route (test_steps.py). After it and
    100 steps that no moves reach, a step that needs the A* search gets its count: only the work of the reply
    stops the searches. This count takes the rest of the work. Then the searches stop, but the exact counts of a
    coarsening and of the groups continue, with the exact work. After it, only the check of one move continues."""
    COUNTS.clear()
    budget = Budget()
    first = parse("(-4x^2 - 35xy + 9y^2)(x - z)(z - x)(y - 5z)")
    second = parse("[4x^2(x^2 - 2xz + z^2) + 35xy(x^2 - 2xz + z^2) - 9y^2(x^2 - 2xz + z^2)](y - 5z)")
    assert move_count(first, second, budget) == (2, False)
    for _ in range(100):
        assert move_count(parse(QUESTION), parse("x(x - 1)(x - 9) + 2"), budget) is None
    searched = (parse("(x + 9z)(y - 3x)(z + 8x)"), parse("xyz + 8x*xy - 3x^2z - 3*8x^2*x + 9yz*z + 9*8xyz - 27xz*z"
                                                          " - 27*8x*xz"))
    assert budget.work > 0
    assert move_count(*searched, budget) == (8, True)
    assert budget.work <= 0 and budget.exact == Budget().exact
    assert move_count(*searched, budget) == (2, False)
    grouped = (parse("(x - 1)(x + 7)(x - 8)(x + 5)"), parse("(x^2 + 6x - 7)(x^2 - 3x - 40)"))
    expanded = parse(solver_lines(QUESTION)[-1])
    assert move_count(*grouped, budget) == (11, True)
    assert move_count(parse(QUESTION), expanded, budget) == (13, True)
    searched_groups = (parse("(x + 1)(x + 2)(y + 1)(y + 2)"), parse("(x*x + 2x + x + 2)(y*y + 2y + y + 2)"))
    assert move_count(*searched_groups, budget) == (2, False)
    assert move_count(*searched_groups, Budget()) == (4, True)
    assert Budget().exact > budget.exact > 0
    no_work = Budget(work=0, exact=0)
    assert move_count(*grouped, no_work) == (2, False)
    assert move_count(parse(QUESTION), parse(solver_lines(QUESTION)[1]), no_work) == (1, True)


def test_a_group_of_factors_and_the_sign_become_a_sum_of_the_next_terms_before_a_full_distribution():
    """The sign and (x + 2) go into (x - 1), and 3 more moves give -x^2 - x + 2. Then (x + 3) goes over the term. After
    the full distribution, the change takes 4 moves in each of the 2 terms. A search over all moves finds no route of
    4 moves or fewer."""
    first = parse("-(x - 1)(x + 2)(x + 3)")
    second = parse("x(-x^2 - x + 2) + 3(-x^2 - x + 2)")
    assert search(first, second, cap=4) is None
    assert move_count(first, second) == (5, True)
    changes, _ = common_sums(first.terms[0], Step(second), COUNT_WORK)
    assert [(moves, text(Sum((item,)))) for moves, item in changes] == [(4, "(x + 3)(-x^2 - x + 2)")]


SUM_OF_3 = "x^3 + 9x*x + 3x*x + 9*3x - 5x*x - 9*5x - 15x - 9*15"


def test_each_group_of_an_assignment_has_raw_products_that_its_term_allows():
    """The changed parts of the states 21 and 27 of the random route of x/5/0: x^3*x can come from the first 2 terms,
    but the first term keeps its raw products for its next step. With this check of each group, the search gives one
    assignment, and it gives 448 with no check. The route: 1 move in the first term, a full distribution and a product
    in the second one, and 3 products in the third one."""
    first = Step(parse(f"x*x({SUM_OF_3}) + x({SUM_OF_3}) - (7x^3 + 9*7x*x + 3*7x*x + 9*3*7x - 5*7x*x - 9*5*7x - 15*7x"
                       " - 9*15*7)"))
    second = Step(parse("x*x(x^3 + 9x*x + 3x*x + 9*3x - 5x^2 - 9*5x - 15x - 9*15) + x^3*x + 9x*x*x + 3x*x*x + 9*3x*x"
                        " - 5x*x^2 - 9*5x*x - 15x*x - 9*15x - (7x^3 + 9*7x*x + 3*7x*x + 7*27x - 5*7x^2 - 9*35x - 15*7x"
                        " - 9*15*7)"))
    found = list(assignments(first, second))
    for groups, _ in found:
        for form, group in zip(first.term_forms, groups):
            fixed = tuple(sorted(term_form(item) for item in group if not is_merged_monomial(item)))
            assert profiles_allow(raw_profile((form,)), raw_profile(fixed))
    assert [[len(group) for group in groups] for groups, _ in found] == [[1, 8, 1]]
    assert move_count(first, second) == (6, True)


def assignment_is_a_route(first: Step, second: Step, groups: list, total: int) -> bool:
    """The polynomial of each group is the polynomial of its term of the first part, and the parts of the merged
    monomials in the groups give the merged monomials of the second part by total sums of like monomials."""
    if any(polynomial(Sum((item,))) != polynomial(Sum(tuple(group))) for item, group in zip(first.expression.terms,
                                                                                            groups)):
        return False
    goals, parts = {}, {}
    for item in second.expression.terms:
        if is_merged_monomial(item):
            goals.setdefault(next(iter(polynomial(Sum((item,))))), []).append(next(iter(polynomial(
                Sum((item,))).values())))
    for group in groups:
        for item in group:
            if not any(item is target for target in second.expression.terms):
                (exponents, coefficient), = polynomial(Sum((item,))).items()
                parts.setdefault(exponents, []).append(coefficient)
    return set(parts) == set(goals) and all(sum_partition(parts[key], goals[key]) for key in goals) and total == sum(
        len(parts[key]) - len(goals[key]) for key in goals)


def test_a_merged_monomial_of_parts_of_one_term_keeps_each_raw_part_in_the_group_of_this_term():
    """After the full distribution of x + 8 in the question of x/4/1, -x^3 and 5x^3 of its solver line 15 both come
    from the first term: its raw products give 5x^3, 4x^3 and -5x^3, and the sum of 4x^3 and -5x^3 gives -x^3. The
    group of the first term keeps the 3 parts and not their sum 4x^3: no move turns 4x^3 into -x^3 + 5x^3. Thus each
    assignment is a route. The count from the question to its solver line 15 is 15, the solver steps, in the 2 orders
    of the factors."""
    first = Step(parse("x(x - 5)(x + 4)(x + 5) + 8(x + 5)(x - 5)(x + 4)"))
    second = Step(parse("x^4 - x^3 - 20x^2 + 5x^3 + 5*4x^2 - 5*5x(x + 4) + 8(x + 5)(x - 5)(x + 4)"))
    found = list(assignments(first, second))
    assert found and all(assignment_is_a_route(first, second, groups, total) for groups, total in found)
    states = solve(parse(make_question("x", 4, 1)))
    reverse = parse("(x + 4)(x - 5)(x + 5)(x + 8)")
    assert [move_count(start, states[15], Budget()) for start in (states[0], reverse)] == [(15, True)] * 2


def test_a_sum_that_goes_first_over_a_part_of_the_factors_gets_the_count_of_the_2_stages():
    """A part of a step of the random route of xyz/5/1: 3*5 gives 15, the sum goes over (y + 9z), and (y + 9z) goes
    over 5*2 with the sign in one term. Then the sum goes over x with the sign: its terms go into the enclosing sum.
    One full distribution of the sum with the sign cannot give -xy*y(-5*2y - 9*5*2z): the signs differ."""
    assert move_count(parse("-x*x(-5*2y*y + 3*5*2yz)(y + 9z)"),
                      parse("x(-xy*y(-5*2y - 9*5*2z) - 2*15xyz(y + 9z))")) == (4, True)


def test_the_results_of_the_moves_of_a_state_depend_only_on_its_form():
    """moves.SUCCESSORS keeps the results of the moves of a state by its form. The results come from the ordered
    expression of the state, thus a state with its factors and terms in another order gives the same results in the same
    order."""
    results = []
    for written in ("(x + 7)(x + 4)(x - 9)(x + 6) - 3x(x + 1)", "-x*3(1 + x) + (6 + x)(-9 + x)(4 + x)(7 + x)"):
        SUCCESSORS.clear()
        results.append([state.form for state in successors(Step(parse(written)))])
    assert results[0] == results[1] and len(results[0]) == 35


def test_a_merged_monomial_takes_a_part_from_each_term_that_has_monomials_of_its_exponents():
    """5x is 2x from the first term plus 3x from the second term: one sum of like monomials. x^2 comes from the first
    term, and xy from the second one."""
    first, second = Step(parse("x(x + 2) + x(3 + y)")), Step(parse("x^2 + 5x + xy"))
    groups, sums_between = next(assignments(first, second))
    assert [sorted(text(Sum((item,))) for item in group) for group in groups] == [["2x", "x^2"], ["3x", "xy"]]
    assert sums_between == 1


def test_a_coarsening_of_a_term_of_more_than_32_raw_products_gets_the_count_of_the_route_of_the_solver():
    """D* is a lower bound above 32 raw products, thus the count takes the route of the solver for such a term."""
    first = parse("(x + 1)(x + 2)(x + 3)(x + 4)(x + 5)(x + 6)")
    second = parse(solver_lines("(x + 1)(x + 2)(x + 3)(x + 4)(x + 5)(x + 6)")[-1])
    assert size(first, 100) == 64 > PROGRAM_RAW_PRODUCTS
    assert move_count(first, second) == (remaining(first), True)


@pytest.mark.parametrize("first, second", [
    ("(x + 9z)(y - 3x)(z + 8x)", "xyz + 8x*xy - 3x^2z - 3*8x^2*x + 9yz*z + 9*8xyz - 27xz*z - 27*8x*xz"),
    ("(x + 9)(x + 3)(x - 7)(x - 5)(x + 1)",
     "x^5 + x^4 - 5x^3*x - 5x^3 - 7x^2(x - 5)(x + 1) + 3x(x - 7)(x - 5)(x + 1) + 9(x + 3)(x - 7)(x - 5)(x + 1)")])
def test_a_count_from_the_cache_takes_the_same_work_of_the_reply_as_its_search(first, second):
    """The work of a count goes into moves.COUNTS with it. Thus the work that is left for the next steps of a reply,
    and their counts, do not depend on the cache."""
    COUNTS.clear()
    spent = []
    for _ in range(2):
        budget = Budget()
        found = move_count(parse(first), parse(second), budget)
        spent.append(Budget().work - budget.work)
    assert found[1] and spent[0] == spent[1] > 0


def test_a_step_that_the_split_does_not_count_gets_the_route_of_the_greedy_search():
    """The states 40 and 50 of the random route of x/4/1: a term 0 of the first state is not removed yet. The split, the
    route of the solver and the short search find no route, and the greedy search finds a route of 9 moves."""
    states = route_states(make_question("x", 4, 1), 1)
    assert move_count(states[40], states[50], Budget()) == (9, True)


def test_a_step_of_one_move_takes_one_unit_of_the_work_of_the_reply():
    """One move has the count 1 with no search and the work 1: the same as the check of one move in a count."""
    budget = Budget()
    assert move_count(parse(QUESTION), parse(solver_lines(QUESTION)[1]), budget) == (1, True)
    assert Budget().work - budget.work == 1


def route_states(question: str, seed: int) -> list:
    """The states of a random route of one move at each step, from the question to the expanded polynomial."""
    rng, expression = random.Random(seed), parse(question)
    states = [expression]
    while found := list(sum_moves(expression)):
        expression = rng.choice(found)
        states.append(expression)
    return states


def far_pairs(states: list) -> list:
    """The pairs of states 4, 10 and 20 moves apart on a route."""
    return [(gap, states[start], states[start + gap]) for gap in (4, 10, 20)
            for start in range(0, len(states) - gap, max(gap, 7))]


@pytest.mark.parametrize("question_set", SETS)
@pytest.mark.parametrize("level", [4, 5])
def test_a_step_of_many_solver_steps_at_levels_4_and_5_gets_a_route_of_the_solver_steps_or_fewer(question_set, level):
    """The solver steps are a route of gap moves. The count finds a route of gap moves or fewer, with a new Budget for
    each step."""
    states = list(solve(parse(make_question(question_set, level, 0))))
    for gap, first, second in far_pairs(states):
        found = move_count(first, second, Budget())
        assert found is not None and found[1] and 1 <= found[0] <= gap, (text(first), text(second), gap, found)


@pytest.mark.parametrize("seed, start, gap", [(0, 15, 15), (1, 0, 6)])
def test_shared_moves_before_a_distribution_keep_a_far_step_of_a_random_route_at_its_moves(seed, start, gap):
    """2 far pairs of the random routes of level 5: the count finds a route of gap moves or fewer.
    Without the shared moves before a full distribution (moves.shared_count), it found 22 moves for the first pair.
    Without a shared move that keeps the sum of the counts of the branches, it found 7 moves for the second pair."""
    states = route_states(make_question("x", 5, seed), seed)
    found = move_count(states[start], states[start + gap], Budget())
    assert found is not None and found[1] and found[0] <= gap, found


def shuffled(expression: Sum, rng: random.Random) -> Sum:
    """The expression with the terms of each sum and the factors of each term in a random order."""
    terms = [Term(item.sign, tuple(rng.sample([shuffled(f, rng) if isinstance(f, Sum) else f for f in item.factors],
                                              len(item.factors)))) for item in expression.terms]
    return Sum(tuple(rng.sample(terms, len(terms))))


@pytest.mark.parametrize("question_set", SETS)
def test_a_count_does_not_depend_on_the_order_of_the_terms_and_the_factors_of_the_2_steps(question_set):
    """The pairs of states 4 and 10 moves apart on the solver route and on a random route of level 4, in their order and
    in a random order of the terms and the factors of each state: the same count and the same work, with empty
    caches."""
    rng, question = random.Random(1), make_question(question_set, 4, 1)
    for states in (list(solve(parse(question))), route_states(question, 1)):
        for gap, first, second in far_pairs(states):
            if gap == 20:
                continue
            found = []
            for pair in ((first, second), (shuffled(first, rng), shuffled(second, rng))):
                COUNTS.clear()
                SUCCESSORS.clear()
                budget = Budget()
                found.append((move_count(*pair, budget), budget.work))
            assert found[0] == found[1], (text(first), text(second), found)


def test_the_short_search_tells_no_route_of_2_moves_from_a_stop_at_its_limit():
    """From the question to its 3rd solver step: 3 moves, and no route of 2 moves (None). Then a count of 3 needs no
    other search (moves.searched_count). After its limit of results of moves, the short search does not know it
    (False)."""
    lines = solve(parse(QUESTION))
    first, second = Step(lines[0]), Step(lines[3])
    assert moves_between(lines[0], lines[3]) == 3
    assert short_count(first, second)[0] is None and short_count(first, second, most=1)[0] is False


def test_the_estimate_of_the_a_star_search_takes_one_unit_for_each_raw_product_of_a_new_term():
    """(x + 1)(x + 2)(x + 3) has 8 raw products. With the bound 1, the search stops at its first state: its work is the
    estimate of this state."""
    first, second = Step(parse("(x + 1)(x + 2)(x + 3)")), Step(parse("x^3 + 6x^2 + 11x + 6"))
    assert search_count(first, second, bound=1) == ((1, True), 8)
    assert search_count(first, second)[0] == (12, True)


def test_the_a_star_search_stops_after_its_limit_of_work():
    """A step of a random reply of level 5. Its changed part has 16 raw products, thus the search stops after
    SEARCH_WORK units, before its SEARCH_SUCCESSORS results of moves. The work also counts the estimates. If it does
    not count them, such a search can take up to 0.3 s."""
    first = Step(parse("-(y(-3*5yz(-2x + y)(7z + x) + 5y*y(-2x + y)(7z + x)) + z(2y(3*5*9xz(7z + x) + 9xy(-5*7z - 5x))"
                       " + 5*9y*y(-3z(7z + x) + y(7z + x))))"))
    second = Step(parse("-(y(-(3*5xyz(-2x + y) + 3(-2*5*7xyz*z + 5*7y^2z*z)) + y*y(7z(-2*5x + 5y) + x(-2*5x + 5y))) + "
                        "z(2y(3xz(5*7*9z + 5*9x) + 9xy(-5*7z - 5x)) + 5*9y*y(7yz + xy + z(-3*7z - 3x))))"))
    found, work = search_count(first, second, bound=8)
    assert found == (2, False) and SEARCH_WORK < work <= SEARCH_WORK + 32


def test_the_count_from_the_solver_line_20_to_the_line_40_of_x_4_1_is_19_or_less_in_each_order():
    """A route of 19 moves goes from the solver line 20 to the line 40. Thus the count is 19 or less in each order of
    the terms and the factors. In 8(x + 5)(x - 5)(x + 4), the full distribution of x - 5 and of x + 5 both give 14
    moves with no shared move. 2 shared moves before the distribution of x + 5 give 13 (moves.distributed_count)."""
    route, rng = solve(parse(make_question("x", 4, 1))), random.Random(9)
    pairs = [(route[20], route[40])] + [(shuffled(route[20], rng), shuffled(route[40], rng)) for _ in range(4)]
    for first, second in pairs:
        COUNTS.clear()
        SUCCESSORS.clear()
        found = move_count(first, second, Budget())
        assert found[1] and found[0] <= 19, (text(first), found)


def test_the_step_from_a_level_5_question_to_its_solver_line_10_gets_10_moves():
    """The changed part is the question: its 32 raw products are above SEARCH_RAW_PRODUCTS, thus no A* search. The
    route of the solver from the order of the forms of the question does not reach line 10. The full distribution of
    the first sum and the counts of its branches (moves.distributed_count) give the count."""
    lines = solver_lines(make_question("x", 5, 0))
    assert move_count(parse(lines[0]), parse(lines[10])) == (10, True)


@pytest.mark.parametrize("question_set", SETS)
@pytest.mark.parametrize("level", [4, 5])
def test_a_step_of_many_moves_of_a_random_route_at_levels_4_and_5_gets_a_route_of_its_moves_or_fewer(question_set,
                                                                                                    level):
    """A random route of one move at each step is a route of gap moves. The count finds a route of gap moves or fewer,
    with a new Budget for each step."""
    for gap, first, second in far_pairs(route_states(make_question(question_set, level, 0), 0)):
        found = move_count(first, second, Budget())
        assert found is not None and found[1] and 1 <= found[0] <= gap, (text(first), text(second), gap, found)


@pytest.mark.parametrize("first, second, moves", [
    ("(x - 1)(x + 7)(x - 8)(x + 5)", "(x^2 + 6x - 7)(x^2 - 3x - 40)", 11),
    ("(x + 8)(x + 5)(x - 5)(x + 4)", "(x^2 + 13x + 40)(x^2 - x - 20)", 12),
    ("(x - 7)(x - 7)(x + 1)(x + 3)", "(x^2 - 14x + 49)(x^2 + 4x + 3)", 10),
    ("(x + 1)(x + 8)(x - 1)(x + 2)", "(x^2 + 3x + 2)(x^2 + 7x - 8)", 9),
    ("(x - 9)(x - 1)(x - 2)(x - 3)(x + 4)", "(x^2 - 10x + 9)(x^2 - 5x + 6)(x + 4)", 11)])
def test_the_products_of_groups_of_sums_get_the_sum_of_the_counts_of_the_groups(first, second, moves):
    """Steps of model replies. The values come from an A* search over all moves. A breadth-first search over all moves
    with no D* gives the same values (for the last step, on its changed part). D*(first) - D*(second) is lower."""
    assert fewest(parse(first)) - fewest(parse(second)) < moves
    assert move_count(parse(first), parse(second)) == (moves, True)


ZERO = ()
X_MINUS_1 = (((0, 0, 0), -1), ((1, 0, 0), 1))


def test_each_function_that_reads_the_polynomial_of_a_sum_accepts_the_polynomial_0():
    """The polynomial 0 is the empty tuple. Its primitive part is 0, no polynomial is an exact quotient by 0, and 0
    divides only 0. Thus the product of the primitive parts of the sums of x(1 - 1) is 0, and this term never comes
    from a term with simple sums: their product is not 0."""
    assert primitive(ZERO) == ZERO and primitive((((0, 0, 0), -2), ((1, 0, 0), 2))) == X_MINUS_1
    assert quotient(X_MINUS_1, ZERO) is None and quotient(ZERO, ZERO) is None and quotient(ZERO, X_MINUS_1) == ZERO
    assert not divides(ZERO, X_MINUS_1) and divides(ZERO, ZERO) and divides(X_MINUS_1, ZERO)
    question, target = parse("(x - 1)(x + 1)").terms[0], parse("x(1 - 1)").terms[0]
    assert sums_product(target) == ZERO and not sums_divide(question, target)


@pytest.mark.parametrize("start", ["x(0 + 0)(x + 2)", "x(1 - 1)(x + 1)", "(x - x)(x + 1)", "-(1 - 1)(x - 2)"])
def test_from_a_sum_of_value_0_the_check_accepts_each_step_that_moves_reach_and_the_count_finds_a_route(start):
    """A sum of value 0 can take a factor with no change of its form: (0 + 0)x has the form of 0 + 0. Thus the checks
    and the counts do not split a term with such a sum into its changed factors (moves.has_zero_sum)."""
    states, edges = move_graph(start)
    reach = reached_states(states, edges)
    refused = [(text(states[a]), text(states[b])) for a in states for b in reach[a]
               if not reachable(states[a], states[b])]
    first = step_form(parse(start))
    counts = [move_count(states[first], states[b]) for b in reach[first]]
    assert refused == [] and None not in counts and len(counts) > 5


@pytest.mark.parametrize("first, second", [
    ("(x + 2)(x - 3)(x + 4)", "x^3 + 3x^2 - 10x - 23 - 1"), ("x^2 + 3x + 2", "(x + 1)(x + 2)"),
    ("x(x + 2) + 2(x + 2)", "(x + 2)(x + 2)"), ("x^2 - x - 6", "x^2 + 2x - 3x - 6"),
    (QUESTION, "x^3 - 12x^2 + 35x - 25 + 1"), ("x(x - 1)(x - 8) - 3(x - 1)(x - 8)", QUESTION),
    ("(x^2 + 3x + 2)(x + 3)", "(x + 1)(x^2 + 5x + 6)"), ("(x + 2)(x - 3)(x + 4)", "x^3 + 3x^2 - 10x - 24 + x(0 + 0)"),
    ("(x + 2)(x - 3)(x + 4)", "x(0 + 0) + x^3 + 3x^2 - 10x - 24"),
    ("x(x - 3)(x + 4) + 2(x - 3)(x + 4)", "x^3 + 3x^2 - 10x - 24 + x(0 + 0)")])
def test_a_step_that_no_moves_reach_from_the_step_before_it(first, second):
    assert not reachable(parse(first), parse(second))
    assert moves_between(parse(first), parse(second)) is None


@pytest.mark.parametrize("first, second", [
    ("x^2 + 6x", "x^2 + 2*3x"), ("(x + 7)(x + 7)", "x^2 + 2*7x + 7*7"), ("(x - 1)(z - x)", "(1 - x)(x - z)"),
    ("(x + 2)(x + 3)", "x^2 + x + 4x + 6"), ("(x - 1)(x + 2)", "-(-x^2 - x + 2)"),
    ("x(y - 4z) + 8(y - 4z)", "(y - 4z)(x + 8)"), ("(x + 2)(x - 3)y", "(x^2 - x)y - 6y"),
    ("(x - 1)(x + 1)", "x^2 - 1 + x(1 - 1)"), ("(x - 1)(x + 1)", "x(1 - 1) + x^2 - 1"),
    ("(x - 1)(x + 1)", "x^2 - 1 + (1 - 1)x"), ("(x - 1)(x + 1)", "(1 - 1)x + x^2 - 1"),
    ("(x - 1)(x + 1)", "x^2 - 1 + 2(x - x)")])
def test_a_step_that_moves_never_reach_is_not_in_the_move_graph_and_gets_no_count(first, second):
    """A number that a step splits into a product or into 2 numbers, the signs of 2 sums at once, a sign from no
    term, a factorization, a part of a sum as a sum, and a sum of value 0 from sums that are not 0."""
    states, _ = move_graph(first)
    assert polynomial(parse(first)) == polynomial(parse(second)) and step_form(parse(second)) not in states
    assert moves_between(parse(first), parse(second)) is None


@pytest.mark.parametrize("first, second", [
    ("(x + 7)(x + 7)(x - 6)(x^2 - 64)", "(x^2 + 2*7x + 7*7)(x - 6)(x^2 - 64)"),
    ("(-4x^2 - 35xy + 9y^2)(x - z)(z - x)(y - 5z)", "(4x^2 + 35xy - 9y^2)(x - z)(x - z)(y - 5z)"),
    ("(x^2 + 3x + 2)(x^2 + 7x - 8)", "x^4 + x^3 - 2x^2 + 9x^3 + 9x^2 - 18x + 8x^2 + 8x - 16"),
    ("z(y - 4z)(x - 2y) + 8x(y - 4z)(x - 2y)", "(x - 2y)(yz - 4z^2 + 8xy - 32xz)"),
    ("(x - 6)(x + 4)(x - 2)(x + 7)", "(x^2 - 2x)(x^2 + 5x - 14) - 24(x^2 + 5x - 14)"),
    ("(x^2 - 16)(x^2 - 16)(x - 5)", "(x^2*x^2 - 2*16x^2 + 16*16)(x - 5)")])
def test_a_step_of_a_reply_that_moves_never_reach_gets_no_count(first, second):
    """Steps of model replies of the same kinds, in larger products."""
    assert polynomial(parse(first)) == polynomial(parse(second))
    assert moves_between(parse(first), parse(second)) is None


@pytest.mark.parametrize("first, second", [
    ("(x(x - 3) + 2(x - 3))(x(x - 5) + 4(x - 5))", "(x + 2)(x - 3)(x(x - 5) + 4(x - 5))"),
    ("-(x(x - 3) + 2(x - 3))(x + 4)", "-(x + 2)(x - 3)(x + 4)"), ("(2x + 2)(x + 4)", "2(x + 1)(x + 4)"),
    ("(x*x + x)(x + 1)", "x(x + 1)(x + 1)"), ("(y - 6x)(x - 9y)", "-(6x - y)(x - 9y)"),
    ("x^2(x + 1) - 3", "x*x(x + 1) - 3"), ("(x^2 - 7x)(x + 1)", "x(x - 7)(x + 1)"), ("x^2 - 49", "x^2 - 49 + 0"),
    ("(x^2 - x - 6)(x + 4)", "(x^2 + 0x - x - 6)(x + 4)")])
def test_a_step_back_is_never_reachable(first, second):
    assert polynomial(parse(first)) == polynomial(parse(second))
    assert not reachable(parse(first), parse(second))
    assert moves_between(parse(first), parse(second)) is None


@pytest.mark.parametrize("question", ["(x + 2)(x - 10)", "(x + 3y)(x - 10y)", "(x - 1)(x + 1)", "(x - 9y)(y - 6x)",
                                      "(x + 1)(x + 1)(x + 1)", "3(x + 1)(21 + 4x - x^2)"])
def test_the_fewest_moves_to_the_expanded_polynomial_are_the_search_on_each_state(question):
    states = exact_fewest_of_each_state(question)
    assert [text(e) for key, (e, exact) in states.items() if fewest(e) != exact] == []
    assert len(states) > 10


def test_the_program_of_the_fewest_moves_runs_on_each_state_of_a_question():
    question = parse(make_question("x", 5, 0))
    assert size(question, 10 ** 6) == PROGRAM_RAW_PRODUCTS == 32
    assert fewest(question) == fewest(question, no_limit=True) == 34 < remaining(question) == 94
    for question_set in SETS:
        for expression in walk(make_question(question_set, 5, 1), random.Random(5), 30)[::6]:
            assert fewest(expression) == fewest(expression, no_limit=True)
    large = parse("(x + 1)(x + 2)(x + 3)(x + 4)(x + 5)(x + 6)")
    assert size(large, 10 ** 6) == 64 and fewest(large) == 6 < remaining(large)


@pytest.mark.parametrize("expression, moves", [("(z + 5x)(z^2 + yz)(9y - 9x)", 15), ("(z + 3y)(x - 3y)(z^2 + xz)", 15),
                                               ("(8z + x)(2z^2 - 4yz)(-y^2 + xy + 6x^2)", 24)])
def test_a_full_distribution_first_can_be_on_the_shortest_routes_of_a_product_of_3_sums(expression, moves):
    """In these products, the full distribution of a sum first is on each shortest route: each grouping first takes 1
    move more. The values come from a program of the fewest moves that has no cut of the full distributions."""
    assert fewest(parse(expression)) == moves


def distances(states: dict, edges: dict, start) -> dict:
    """The fewest moves from the start to each state that moves reach (a search over the move graph)."""
    found, queue = {start: 0}, deque([start])
    while queue:
        key = queue.popleft()
        for child in edges[key]:
            if child not in found:
                found[child] = found[key] + 1
                queue.append(child)
    return found


@pytest.mark.parametrize("question", ["(x + 2)(x - 10)", "(x - 9y)(y - 6x)", "2x(x - 3)", "-(x + 2y)(y - 1)",
                                      "-(x - 1)(y + 2)", "-(2x - 3)(y - 1)"])
def test_the_count_of_the_moves_is_the_fewest_moves_of_the_move_graph_for_each_pair_of_states(question):
    states, edges = move_graph(question)
    wrong, pairs = [], 0
    for start in states:
        for key, moves in distances(states, edges, start).items():
            pairs += 1
            found = move_count(states[start], states[key])
            if found is None or found[0] > moves or (found[1] and found[0] != moves) or not found[1]:
                wrong.append((text(states[start]), text(states[key]), moves, found))
    assert wrong == [] and pairs > 30


@pytest.mark.parametrize("question", ["(x + 2)(x - 10)", "(x - 9y)(y - 6x)", "2x(x - 3)", "-(x + 2y)(y - 1)",
                                      "(x + 1)(x + 1)(x + 1)", "3(x - 2)(2x + 1)", "-(2x - 3)(y - 1)"])
def test_the_reachable_check_accepts_each_step_that_moves_reach(question):
    states, edges = move_graph(question)
    reach = reached_states(states, edges)
    refused = [(text(states[a]), text(states[b])) for a in states for b in reach[a]
               if not reachable(states[a], states[b])]
    assert refused == [] and sum(len(found) for found in reach.values()) > 20


def with_merged_numbers(expression: Sum) -> tuple:
    """The form of the expression with the numbers of each product multiplied, at any depth."""
    terms = []
    for item in expression.terms:
        number, others = 1, []
        for factor in item.factors:
            if isinstance(factor, int):
                number *= factor
            else:
                others.append(with_merged_numbers(factor) if isinstance(factor, Sum) else (factor.variable,
                                                                                            factor.exponent))
        terms.append((item.sign, number, tuple(sorted(others, key=repr))))
    return tuple(sorted(terms, key=repr))


def is_product_of_numbers(first: Sum, second: Sum) -> bool:
    """The move multiplies 2 numbers, at any depth."""
    return with_merged_numbers(first) == with_merged_numbers(second)


@pytest.mark.parametrize("question", [QUESTION, "(x + 2y)(z - y)(x - 3z)", "-(x - 1)(x + 1)(x + 1)",
                                      make_question("x", 4, 1), make_question("xyz", 4, 2)])
def test_a_step_back_of_one_move_is_never_reachable(question):
    rng, checked, numbers = random.Random(28), 0, 0
    for expression in walk(question, rng, 30):
        for result in following(expression).values():
            assert not reachable(result, expression), (text(result), text(expression))
            checked, numbers = checked + 1, numbers + is_product_of_numbers(expression, result)
    assert checked > 50 and (numbers > 0 or question == "-(x - 1)(x + 1)(x + 1)")
