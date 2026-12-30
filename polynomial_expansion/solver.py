"""The step-by-step solver of polynomial expansion, and the count of its steps from any expression.

Each step applies one math property at one place:
- the product of 2 numbers (3*8 = 24), or of 2 powers of one variable (x^2*x = x^3)
- the sum of 2 like terms (8x + 24x = 32x), and the removal of a term with the factor 0
- distributivity: a sum in a product goes over the other factors, for example
  (x - 3)(x - 1)(x - 8) = x(x - 1)(x - 8) - 3(x - 1)(x - 8).

step() takes the first possible step of this list, in this order:
1. Remove a term with the factor 0. In a sum in parentheses, keep it while the sum has only one other term with a
   sum: when one term stays, the notation rules move its factors into the product, and the count changes by more
   than 1.
2. Merge the atoms of a term with no sum.
3. Add 2 like terms.
4. In the first term with a sum: merge its atoms, or take a step in its first sum that is not expanded, or
   distribute its smallest sum (the leftmost one of the smallest) over its other factors.
The solver does no step in a term with the factor 0, other than its removal.

remaining() gives the number of steps of the solver from an expression to its expanded polynomial, with no loop over
the steps. The tests check that each solver step decreases it by 1, from any expression.
"""
from .expressions import (Power, Sum, Term, atoms, is_zero, merge_count, monomial, monomial_term, sum_of, sums, term)

ONE = (1, (0, 0, 0))
MAX_MONOMIALS = 1024


class ExpressionTooLarge(ValueError):
    """The full expansion of the expression has more than MAX_MONOMIALS monomials."""


def times(first: tuple, second: tuple) -> tuple:
    """The product of 2 monomials."""
    return first[0] * second[0], tuple(a + b for a, b in zip(first[1], second[1]))


def pair_count(first: tuple, second: tuple) -> int:
    """The steps that merge the atoms of 2 merged monomials: 2 numbers that are not 1, and each common variable."""
    numbers = abs(first[0]) != 1 and abs(second[0]) != 1
    return numbers + sum(1 for a, b in zip(first[1], second[1]) if a and b)


def collect_count(monomials: list) -> int:
    """The steps that add the like terms: n - 1 for n like terms, and one more when their sum is 0."""
    groups = {}
    for coefficient, exponents in monomials:
        count, total = groups.get(exponents, (0, 0))
        groups[exponents] = (count + 1, total + coefficient)
    return sum(count - (total != 0) for count, total in groups.values())


def collected(monomials: list) -> list:
    """The like terms added, with no 0 coefficient, in the order of their first monomial."""
    totals = {}
    for coefficient, exponents in monomials:
        totals[exponents] = totals.get(exponents, 0) + coefficient
    return [(coefficient, exponents) for exponents, coefficient in totals.items() if coefficient]


def size(expression: Sum, limit: int) -> int:
    """The number of monomials of the full expansion with no addition of like terms. Raise above the limit."""
    total = 0
    for item in expression.terms:
        product = 1
        for inner in sums(item):
            product *= size(inner, limit)
        total += product
        if total > limit:
            raise ExpressionTooLarge(f"more than {limit} monomials")
    return total


def distribution(product: tuple, polynomials: list) -> tuple[int, list]:
    """The steps and the monomials of a monomial times expanded polynomials, which the solver distributes in order."""
    if not polynomials:
        return 0, [product]
    if product == ONE and len(polynomials) == 1:
        return 0, list(polynomials[0])
    steps, monomials = 1, []
    for part in polynomials[0]:
        inner_steps, inner_monomials = distribution(times(product, part), polynomials[1:])
        steps += pair_count(product, part) + inner_steps
        monomials.extend(inner_monomials)
    return steps, monomials


def term_expansion(item: Term) -> tuple[int, list]:
    """The steps and the monomials of the expansion of a term."""
    factors = atoms(item)
    if is_zero(item):
        return 1, []
    steps, product, polynomials = merge_count(factors), monomial(item.sign, factors), []
    for inner in sums(item):
        inner_steps, inner_monomials = sum_expansion(inner)
        steps, polynomial = steps + inner_steps, collected(inner_monomials)
        if not polynomial:
            return steps, []
        if len(polynomial) == 1:
            steps, product = steps + pair_count(product, polynomial[0]), times(product, polynomial[0])
        else:
            polynomials.append(polynomial)
    distribution_steps, monomials = distribution(product, sorted(polynomials, key=len))
    return steps + distribution_steps, monomials


def sum_expansion(expression: Sum) -> tuple[int, list]:
    """The steps and the monomials, with no addition of like terms, of the expansion of a sum."""
    steps, monomials = 0, []
    for item in expression.terms:
        item_steps, item_monomials = term_expansion(item)
        steps += item_steps
        monomials.extend(item_monomials)
    return steps + collect_count(monomials), monomials


def expansion(expression: Sum) -> tuple[int, dict]:
    """The steps of the solver and the expanded polynomial {exponents: coefficient} of an expression."""
    size(expression, MAX_MONOMIALS)
    steps, monomials = sum_expansion(expression)
    return steps, {exponents: coefficient for coefficient, exponents in collected(monomials)}


def remaining(expression: Sum) -> int:
    """The number of steps of the solver from the expression to its expanded polynomial."""
    return expansion(expression)[0]


def polynomial(expression: Sum) -> dict:
    """The expanded polynomial {exponents: coefficient} of an expression."""
    return expansion(expression)[1]


def merged_polynomial(expression: Sum) -> dict:
    """The expanded polynomial {exponents: coefficient} of an expression, as polynomial() gives it, with less work: the
    like monomials add after each product, and there is no count of the steps. Raise ExpressionTooLarge as
    polynomial()."""
    size(expression, MAX_MONOMIALS)
    return sum_polynomial(expression)


def sum_polynomial(expression: Sum) -> dict:
    """The expanded polynomial of a sum, with the like monomials added after each product (merged_polynomial)."""
    totals = {}
    for item in expression.terms:
        if is_zero(item):
            continue
        coefficient, exponents = monomial(item.sign, atoms(item))
        found = {exponents: coefficient}
        for inner in sums(item):
            following, factor = {}, sum_polynomial(inner).items()
            for (a, b, c), first in found.items():
                for (d, e, f), second in factor:
                    key = (a + d, b + e, c + f)
                    following[key] = following.get(key, 0) + first * second
            found = {key: value for key, value in following.items() if value}
        for key, value in found.items():
            totals[key] = totals.get(key, 0) + value
    return {key: value for key, value in totals.items() if value}


def is_monomial(item: Term) -> bool:
    """A term with merged atoms, no sum and no factor 0."""
    return not sums(item) and not is_zero(item) and not merge_count(item.factors)


def merged_once(item: Term) -> Term:
    """The term with its first 2 numbers multiplied, or else the first 2 powers of a variable merged."""
    factors = list(item.factors)
    numbers = [i for i, f in enumerate(factors) if isinstance(f, int)]
    powers = [[i for i, f in enumerate(factors) if isinstance(f, Power) and f.variable == v] for v in "xyz"]
    first, second = numbers[:2] if len(numbers) > 1 else next(p[:2] for p in powers if len(p) > 1)
    factor, other = factors[first], factors[second]
    factors[first] = factor * other if isinstance(factor, int) else Power(factor.variable,
                                                                          factor.exponent + other.exponent)
    del factors[second]
    return term(item.sign, factors)


def like_pair(terms: tuple) -> tuple[int, int] | None:
    """The positions of the first 2 like monomials: the first term with an earlier like term, and that term."""
    first_positions = {}
    for position, item in enumerate(terms):
        if is_monomial(item):
            exponents = monomial(item.sign, item.factors)[1]
            if exponents in first_positions:
                return first_positions[exponents], position
            first_positions[exponents] = position
    return None


def added(terms: tuple, first: int, second: int) -> Sum:
    """The sum with the 2 like terms added at the position of the first one."""
    coefficient, exponents = monomial(terms[first].sign, terms[first].factors)
    total = coefficient + monomial(terms[second].sign, terms[second].factors)[0]
    kept = list(terms)
    kept[first] = monomial_term(total, exponents) if total else Term(1, (0,) + monomial_term(1, exponents).factors)
    del kept[second]
    return Sum(tuple(kept))


def distributed(item: Term) -> list[Term]:
    """The terms of the smallest sum of a term (the leftmost one) times the other factors of the term."""
    inner = sums(item)
    chosen = min(range(len(inner)), key=lambda i: len(inner[i].terms))
    others = [s for i, s in enumerate(inner) if i != chosen]
    return [term(item.sign * part.sign, atoms(item) + list(part.factors) + others) for part in inner[chosen].terms]


def term_step(item: Term) -> list[Term]:
    """One step in a term with a sum: merge its atoms, or take a step in its first sum that is not expanded, or
    distribute it."""
    if merge_count(atoms(item)):
        return [merged_once(item)]
    for position, factor in enumerate(item.factors):
        if isinstance(factor, Sum) and (inner := step(factor, in_product=True)) is not None:
            return [term(item.sign, item.factors[:position] + (inner,) + item.factors[position + 1:])]
    return distributed(item)


def replaced(terms: tuple, position: int, new_terms: list) -> Sum:
    """The sum with the term at the position replaced by new terms."""
    return sum_of(terms[:position] + tuple(new_terms) + terms[position + 1:])


def removable_zero(terms: tuple, in_product: bool) -> int | None:
    """The position of the first term with the factor 0 that the solver can remove now, or None."""
    for position, item in enumerate(terms):
        other = terms[1 - position] if len(terms) == 2 else None
        if is_zero(item) and not (in_product and other is not None and sums(other) and not is_zero(other)):
            return position
    return None


def step(expression: Sum, in_product: bool = False) -> Sum | None:
    """The expression after one step of the solver, or None when it is an expanded polynomial. in_product: the sum
    is a factor of a product."""
    terms = expression.terms
    zero = removable_zero(terms, in_product)
    if zero is not None:
        return replaced(terms, zero, [])
    for position, item in enumerate(terms):
        if not sums(item) and not is_zero(item) and merge_count(item.factors):
            return replaced(terms, position, [merged_once(item)])
    pair = like_pair(terms)
    if pair is not None:
        return added(terms, *pair)
    for position, item in enumerate(terms):
        if sums(item) and not is_zero(item):
            return replaced(terms, position, term_step(item))
    return None


def solve(expression: Sum) -> list[Sum]:
    """The expressions of the solver, from the expression to its expanded polynomial."""
    expressions = [expression]
    while (following := step(expressions[-1])) is not None:
        expressions.append(following)
    return expressions
