"""Tests of the solver of polynomial expansion: its steps, and the step count from any expression.

sympy is the independent check: each solver step expands to the product of the factors of the question."""
import random

import pytest
import sympy

from polynomial_expansion.expressions import (Power, Sum, Term, merge_count, monomial, polynomial_value,
                                              sum_of, term, text, value)
from polynomial_expansion.parser import MAX_EXPONENT, parse
from polynomial_expansion.questions import LEVELS, SETS, make_factors, make_question
from polynomial_expansion.solver import (ExpressionTooLarge, expansion, polynomial, remaining, solve,
                                         step, sum_expansion)

SYMBOLS = dict(zip("xyz", sympy.symbols("x y z")))

SOLUTION = """(x - 3)(x - 1)(x - 8)
x(x - 1)(x - 8) - 3(x - 1)(x - 8)
x*x(x - 8) - x(x - 8) - 3(x - 1)(x - 8)
x^2(x - 8) - x(x - 8) - 3(x - 1)(x - 8)
x^2*x - 8x^2 - x(x - 8) - 3(x - 1)(x - 8)
x^3 - 8x^2 - x(x - 8) - 3(x - 1)(x - 8)
x^3 - 8x^2 - x*x + 8x - 3(x - 1)(x - 8)
x^3 - 8x^2 - x^2 + 8x - 3(x - 1)(x - 8)
x^3 - 9x^2 + 8x - 3(x - 1)(x - 8)
x^3 - 9x^2 + 8x - 3x(x - 8) + 3(x - 8)
x^3 - 9x^2 + 8x - 3x*x + 3*8x + 3(x - 8)
x^3 - 9x^2 + 8x - 3x^2 + 3*8x + 3(x - 8)
x^3 - 9x^2 + 8x - 3x^2 + 24x + 3(x - 8)
x^3 - 12x^2 + 8x + 24x + 3(x - 8)
x^3 - 12x^2 + 32x + 3(x - 8)
x^3 - 12x^2 + 32x + 3x - 3*8
x^3 - 12x^2 + 32x + 3x - 24
x^3 - 12x^2 + 35x - 24""".splitlines()


def to_sympy(expression: Sum):
    def factor(item):
        if isinstance(item, Power):
            return SYMBOLS[item.variable] ** item.exponent
        return to_sympy(item) if isinstance(item, Sum) else sympy.Integer(item)
    return sympy.Add(*[part.sign * sympy.Mul(*[factor(item) for item in part.factors]) for part in expression.terms])


def sympy_product(factors) -> sympy.Expr:
    return sympy.Mul(*[SYMBOLS[u] + c * (SYMBOLS[v] if v else 1) for u, c, v in factors])


def test_the_first_step_distributes_the_first_factor_over_the_product_of_the_others():
    assert text(step(parse("(x - 3)(x - 1)(x - 8)"))) == "x(x - 1)(x - 8) - 3(x - 1)(x - 8)"


def test_the_solution_applies_one_property_at_each_step():
    assert [text(expression) for expression in solve(parse(SOLUTION[0]))] == SOLUTION
    assert [remaining(parse(line)) for line in SOLUTION] == list(range(17, -1, -1))


def is_expanded(expression: Sum) -> bool:
    """Each term is a monomial with merged atoms and no factor 0, and no 2 terms are like terms."""
    keys = [monomial(part.sign, part.factors)[1] for part in expression.terms]
    merged = all(not merge_count(part.factors) and 0 not in part.factors for part in expression.terms)
    no_sum = not any(isinstance(factor, Sum) for part in expression.terms for factor in part.factors)
    return merged and no_sum and len(set(keys)) == len(keys)


@pytest.mark.parametrize("question_set", SETS)
@pytest.mark.parametrize("level", LEVELS)
def test_each_solver_step_is_the_product_and_needs_one_step_less_and_the_last_step_is_expanded(question_set, level):
    for seed in range(4):
        product = sympy.expand(sympy_product(make_factors(question_set, level, seed)))
        expressions = solve(parse(make_question(question_set, level, seed)))
        assert [remaining(parse(text(e))) for e in expressions] == list(range(len(expressions) - 1, -1, -1))
        assert all(sympy.expand(to_sympy(e) - product) == 0 for e in expressions)
        assert is_expanded(expressions[-1])
        assert len(expressions[-1].terms) == len(sympy.Poly(product, *SYMBOLS.values()).terms())


def test_the_order_of_the_factors_and_of_the_terms_does_not_change_the_count():
    assert remaining(parse("x*8 + x*x(x - 1)")) == remaining(parse("x(x - 1)x + 8x"))
    assert remaining(parse("x^2 + 3x + 2x")) == remaining(parse("3x + x^2 + 2x")) == 1


def test_steps_that_only_change_the_notation_are_not_counted():
    assert remaining(parse("x^2 - 9")) == remaining(parse("x^2 + (-9)")) == remaining(parse("1x^2 - 9*1")) == 0
    assert remaining(parse("x(x + 1) + (x + 1)")) == remaining(parse("x(x + 1) + x + 1"))


def test_each_kind_of_step_counts_one():
    assert remaining(parse("x*x")) == 1
    assert remaining(parse("3*8x")) == 1
    assert remaining(parse("x^2 - 8x + 3x")) == 1
    assert remaining(parse("x(x + 2)")) == 2
    assert remaining(parse("-(x - 1)")) == 1
    assert remaining(parse("x^2 + 3x - 3x")) == 2
    assert remaining(parse("x^2 + 0x")) == 1


def test_an_inner_sum_that_becomes_zero_or_one_monomial():
    for start in ["x(x + x)(x + 1)", "3(x - x)(x + 1)", "(x + x - 2x + 3)(x + 1)", "-(x - x + y)"]:
        expression = parse(start)
        for _ in range(remaining(expression)):
            following = step(expression)
            assert remaining(following) == remaining(expression) - 1
            assert polynomial(following) == polynomial(expression)
            expression = following
        assert step(expression) is None


def test_a_product_with_too_many_monomials_raises():
    with pytest.raises(ExpressionTooLarge):
        remaining(parse("(x + 1)" * 12))


def random_term(rng: random.Random, depth: int) -> Term:
    factors = [rng.choice([2, 3, 5]) if rng.random() < 0.4 else Power(rng.choice("xyz"), rng.randint(1, 2))
               for _ in range(rng.randint(0, 3))]
    factors += [0] if rng.random() < 0.04 else []
    factors += [random_sum(rng, depth - 1) for _ in range(rng.choice([0, 1, 1, 2]) if depth > 0 else 0)]
    return term(rng.choice([1, -1]), factors)


def random_sum(rng: random.Random, depth: int) -> Sum:
    parts = [random_term(rng, depth) for _ in range(rng.randint(1, 3))]
    if rng.random() < 0.3:
        parts.append(Term(-parts[0].sign, parts[0].factors))
    return sum_of(parts)


def largest_exponent(expression: Sum) -> int:
    """The largest exponent of the solver expressions: the largest exponent of the full expansion."""
    return max((e for _, exponents in sum_expansion(expression)[1] for e in exponents), default=0)


def test_from_any_expression_each_solver_step_needs_one_step_less_and_keeps_the_polynomial():
    rng, checked = random.Random(25), 0
    while checked < 200:
        expression = random_sum(rng, 2)
        try:
            current = expansion(expression)
        except ExpressionTooLarge:
            continue
        if largest_exponent(expression) > MAX_EXPONENT:
            continue
        checked += 1
        for _ in range(current[0]):
            assert expansion(parse(text(expression))) == current
            assert value(expression) == polynomial_value(current[1])
            following = step(expression)
            after = expansion(following)
            assert after == (current[0] - 1, current[1])
            expression, current = following, after
        assert step(expression) is None and current[0] == remaining(expression) == 0
