"""D*: the moves from an expression to its expanded polynomial, by a dynamic program on its routes.

A move applies one math property of the solver at one place (moves.py). The weight W(t) of a term t is the fewest
moves that turn t into merged monomials of the sum that holds it, plus the number of these monomials. Moves in 2
different terms of a sum do not change each other. The like monomials of n terms of the sum then take
sum(n) - (number of monomials of the expanded polynomial) moves: n - 1 for each group of n like monomials, and one
removal more when their sum is 0. Thus the fewest moves of a sum are the sum of W(t) over its terms - the monomials of
its polynomial. D* is this value with W(t) from the program.

W(t) comes from a dynamic program over the routes of t:
- First the numbers of t are multiplied, and the powers of each variable. They are in all the monomials of t, thus a
  later product needs more moves.
- A: the full distribution of one sum of t over the other factors, with the sign. Each term of the sum then makes a
  new term of the enclosing sum.
- B: first the expanded polynomial of a group of factors of t: sums, maybe the merged atoms, maybe the sign.
- A sum of t with a polynomial of 1 monomial goes into the atoms (notation). A sum with the polynomial 0 becomes one
  zero term, then the term goes away.
The program uses the shape of the merged atoms (coefficient 1 or not, and the variables), because the count depends
only on it. A test checks the program against a search over all moves, on every state of 6 questions.

The program keeps each polynomial as a number (poly_id). The states of the program (sign, shape, polynomials) and the
products of the polynomials go into dicts. A term with 1 or 2 polynomials gets a closed form of the same options
(pair_weight). Caches also keep the expanded polynomial of each sum (expanded) and the W of each term (weight).
clear_caches() empties them. The dicts also become empty above MAX_STATES states.

The program runs on a term of PROGRAM_RAW_PRODUCTS raw products or less (solver.size). A product of 5 binomials,
the question of level 5, has 32 raw products. A move never adds a raw product, thus the program runs on each state of
a question. Each option of the program is a route, thus D* is not below the fewest moves. At levels 4 and 5, the
program misses some routes, thus D* can be above the fewest moves. For example,
(-x^2 + 9xy - 8y^2)(x - 4z)(y - 3z) gets D* = 24, and there is a route of 23 moves. With empty caches, the program
takes 0.05 s or less for a question of level 5. For a larger term, W is a lower bound (low_weight): the moves that
remove each sum (one move removes at most one sum), the products of its own atoms, and the monomials of its
polynomial.
"""
import functools

from .expressions import (Sum, Term, atoms, canonical, is_zero, merge_count, monomial, monomial_term,
                          ordered_expression, sum_of, sums, term)
from .solver import ExpressionTooLarge, merged_polynomial, pair_count, remaining, size

PROGRAM_RAW_PRODUCTS = 32
MAX_STATES = 1 << 18
ONE = (1, (0, 0, 0))
PLUS_ONE = (1, ONE)


def times(first: tuple, second: tuple) -> tuple:
    """The product of 2 monomials (coefficient, exponents)."""
    return first[0] * second[0], tuple(a + b for a, b in zip(first[1], second[1]))


@functools.lru_cache(maxsize=65536)
def product(first: tuple, second: tuple) -> tuple:
    """The expanded product of 2 polynomials, as sorted tuples of (exponents, coefficient)."""
    totals = {}
    for e1, c1 in first:
        for e2, c2 in second:
            coefficient, exponents = times((c1, e1), (c2, e2))
            totals[exponents] = totals.get(exponents, 0) + coefficient
    return tuple(sorted((e, c) for e, c in totals.items() if c))


def shape(mono: tuple) -> tuple:
    """The monomial that stands for mono: the coefficient 2 when |coefficient| is not 1, and the exponent 1 for each
    variable of mono. The moves of a term depend only on this shape of its atoms."""
    return (1 if abs(mono[0]) == 1 else 2), tuple(1 if e else 0 for e in mono[1])


POLYS: list = []
POLY_LENGTHS: list = []
POLY_IDS: dict = {}
PRODUCTS: dict = {}
SCALED: dict = {}
GROUPS: dict = {}
CHILDREN: dict = {}
PAIR_COUNTS: dict = {}
STATES: dict = {}
TABLES = (POLYS, POLY_LENGTHS, POLY_IDS, PRODUCTS, SCALED, GROUPS, CHILDREN, PAIR_COUNTS, STATES)


def clear_caches() -> None:
    """Empty the caches of the program, of the expanded polynomials and of the weights."""
    for table in TABLES:
        table.clear()
    WEIGHTS.clear()
    product.cache_clear()
    expanded.cache_clear()
    weight.cache_clear()


def poly_id(poly: tuple) -> int:
    """The number of a polynomial (a sorted tuple of (exponents, coefficient))."""
    found = POLY_IDS.get(poly)
    if found is None:
        found = POLY_IDS[poly] = len(POLYS)
        POLYS.append(poly)
        POLY_LENGTHS.append(len(poly))
    return found


def product_id(first: int, second: int) -> int:
    """The number of the expanded product of 2 polynomials."""
    key = (first, second) if first <= second else (second, first)
    found = PRODUCTS.get(key)
    if found is None:
        totals = {}
        for (a, b, c), coefficient in POLYS[first]:
            for (d, e, f), other in POLYS[second]:
                exponents = (a + d, b + e, c + f)
                totals[exponents] = totals.get(exponents, 0) + coefficient * other
        found = PRODUCTS[key] = poly_id(tuple(sorted((e, c) for e, c in totals.items() if c)))
    return found


def scaled_id(poly: int, coefficient: int, exponents: tuple) -> int:
    """The number of the polynomial times the monomial (coefficient, exponents)."""
    key = (poly, coefficient, exponents)
    found = SCALED.get(key)
    if found is None:
        if coefficient == 1 and exponents == (0, 0, 0):
            found = poly
        else:
            a, b, c = exponents
            found = poly_id(tuple(sorted(((d + a, e + b, f + c), k * coefficient) for (d, e, f), k in POLYS[poly])))
        SCALED[key] = found
    return found


def groups(polys: tuple) -> list:
    """(chosen, rest, product) for each group of the polynomials. Of identical polynomials, a group takes the first
    ones."""
    found = GROUPS.get(polys)
    if found is None:
        count, found = len(polys), []
        for mask in range(1, 1 << count):
            if any(mask >> k & 1 and not mask >> (k - 1) & 1 and polys[k] == polys[k - 1] for k in range(1, count)):
                continue
            chosen = tuple(polys[k] for k in range(count) if mask >> k & 1)
            rest = tuple(polys[k] for k in range(count) if not mask >> k & 1)
            joined = chosen[0]
            for other in chosen[1:]:
                joined = product_id(joined, other)
            found.append((chosen, rest, joined))
        GROUPS[polys] = found
    return found


def children(poly: int, sign: int, mono: tuple) -> tuple:
    """For the full distribution of the polynomial: the sum of pair_count(p, mono) over its monomials p, and the sign
    and the shape of each child sign * p * mono, with their number."""
    key = (poly, sign, mono)
    found = CHILDREN.get(key)
    if found is None:
        total, counts = 0, {}
        for exponents, coefficient in POLYS[poly]:
            total += pair_count((coefficient, exponents), mono)
            value = sign * coefficient * mono[0]
            child = ((-1 if value < 0 else 1),
                     ((1 if abs(value) == 1 else 2), tuple(1 if a + b else 0 for a, b in zip(exponents, mono[1]))))
            counts[child] = counts.get(child, 0) + 1
        found = CHILDREN[key] = (total, tuple(counts.items()))
    return found


def pair_counts(poly: int, mono: tuple) -> int:
    """The sum of pair_count(p, mono) over the monomials p of the polynomial."""
    key = (poly, mono)
    found = PAIR_COUNTS.get(key)
    if found is None:
        found = PAIR_COUNTS[key] = sum(pair_count((c, e), mono) for e, c in POLYS[poly])
    return found


def ordered(first: int, second: int) -> tuple:
    return (first, second) if first <= second else (second, first)


def child_weight(child: tuple, rest: tuple) -> int:
    """W of the term child * rest (child: a sign and a shape). With +1 and one polynomial, the terms go into the
    enclosing sum with no move (notation)."""
    if not rest:
        return 1
    sign, mono = child
    if sign == 1 and mono == ONE and len(rest) == 1:
        return POLY_LENGTHS[rest[0]]
    return state_weight(sign, mono, rest)


def state_weight(sign: int, mono: tuple, polys: tuple) -> int:
    """W of the term sign * mono * polys: mono is the shape of the merged atoms, polys a sorted tuple of numbers of
    expanded polynomials of 2 monomials or more."""
    if not polys:
        return 1
    key = (sign, mono, polys)
    found = STATES.get(key)
    if found is not None:
        return found
    if len(polys) == 1:
        found = 1 + POLY_LENGTHS[polys[0]] + (pair_counts(polys[0], mono) if sign == -1 or mono != ONE else 0)
    elif len(polys) == 2:
        found = pair_weight(sign, mono, polys[0], polys[1])
    else:
        found = general_weight(sign, mono, polys)
    STATES[key] = found
    return found


def pair_weight(sign: int, mono: tuple, first: int, second: int) -> int:
    """W of sign * mono * first * second: the options A and B of general_weight() for 2 polynomials, with the closed
    form of W for 1 polynomial."""
    lengths, states = POLY_LENGTHS, STATES
    pairs = ((first, second), (second, first)) if first != second else ((first, second),)
    best = None
    for chosen, other in pairs:
        total, kids = CHILDREN.get((chosen, sign, mono)) or children(chosen, sign, mono)
        cost = 1 + total
        for child, count in kids:
            if child == PLUS_ONE:
                cost += count * lengths[other]
            else:
                found = PAIR_COUNTS.get((other, child[1]))
                cost += count * (1 + lengths[other] + (pair_counts(other, child[1]) if found is None else found))
        if best is None or cost < best:
            best = cost
    with_mono, with_sign = mono != ONE, sign == -1
    if not with_mono and not with_sign:
        return best
    for chosen, other in pairs:
        if with_mono:
            key = (sign, ONE, ordered(other, scaled_id(chosen, mono[0], mono[1])))
            found = states.get(key)
            cost = 1 + pair_counts(chosen, mono) + (state_weight(*key) if found is None else found)
            if cost < best:
                best = cost
        if with_sign:
            key = (1, mono, ordered(other, scaled_id(chosen, -1, (0, 0, 0))))
            found = states.get(key)
            cost = 1 + (state_weight(*key) if found is None else found)
            if cost < best:
                best = cost
        if with_mono and with_sign:
            key = (1, ONE, ordered(other, scaled_id(chosen, -mono[0], mono[1])))
            found = states.get(key)
            cost = 1 + pair_counts(chosen, mono) + (state_weight(*key) if found is None else found)
            if cost < best:
                best = cost
    joined = product_id(first, second)
    best = min(best, state_weight(1, ONE, (first, second)) + 1 + pair_counts(joined, mono))
    if with_mono and with_sign:
        best = min(best, state_weight(1, mono, (first, second)) + 1,
                   state_weight(-1, ONE, (first, second)) + 1 + pair_counts(joined, mono))
    return best


def options(sign: int, mono: tuple) -> tuple:
    """The (with_mono, with_sign) options of a group of general_weight()."""
    return OPTIONS[(sign == -1, mono != ONE)]


OPTIONS = {(signed, scaled): tuple((with_mono, with_sign) for with_mono in ((False, True) if scaled else (False,))
                                   for with_sign in ((False, True) if signed else (False,)))
           for signed in (False, True) for scaled in (False, True)}


def general_weight(sign: int, mono: tuple, polys: tuple) -> int:
    """W of sign * mono * polys for 3 polynomials or more: the minimum over the options B, then over the options A.
    Each child of the option A costs at least W(+1, ONE, rest). The reason: a route for child * rest gives a route for
    rest with no more moves, with no moves on the atoms and on the sign of the child. Thus an option A with this bound
    at the minimum or above gets no computation of its children."""
    states, lengths = STATES, POLY_LENGTHS
    best = None
    scaled = mono != ONE
    for chosen, rest, joined in groups(polys):
        alone = len(chosen) == 1
        for with_mono, with_sign in options(sign, mono):
            if alone and not with_mono and not with_sign:
                continue
            if not rest and with_mono == scaled and (with_sign or sign == 1):
                continue
            group_mono, group_sign = (mono if with_mono else ONE), (sign if with_sign else 1)
            poly = scaled_id(joined, group_sign * group_mono[0], group_mono[1])
            found = states.get((group_sign, group_mono, chosen))
            cost = (state_weight(group_sign, group_mono, chosen) if found is None else found) - lengths[poly]
            key = ((1 if with_sign else sign), (ONE if with_mono else mono), tuple(sorted(rest + (poly,))))
            found = states.get(key)
            cost += state_weight(*key) if found is None else found
            if best is None or cost < best:
                best = cost
    for position, chosen in enumerate(polys):
        if position and chosen == polys[position - 1]:
            continue
        rest = polys[:position] + polys[position + 1:]
        total, kids = CHILDREN.get((chosen, sign, mono)) or children(chosen, sign, mono)
        bound = state_weight(1, ONE, rest)
        if best is not None and 1 + total + lengths[chosen] * bound >= best:
            continue
        cost = 1 + total + sum(count * child_weight(child, rest) for child, count in kids)
        if best is None or cost < best:
            best = cost
    return best


def polys_weight(sign: int, mono: tuple, polys: tuple) -> int:
    """W of sign * mono * polys (expanded polynomials, not 0) with the notation rules: a polynomial of 1 monomial goes
    into the atoms."""
    for position, poly in enumerate(polys):
        if len(poly) == 1:
            (exponents, coefficient), = poly
            part = (abs(coefficient), exponents)
            rest = polys[:position] + polys[position + 1:]
            return pair_count(mono, part) + polys_weight(sign * (1 if coefficient > 0 else -1), times(mono, part), rest)
    if len(STATES) > MAX_STATES:
        for table in TABLES:
            table.clear()
    return state_weight(sign, shape(mono), tuple(sorted(poly_id(poly) for poly in polys)))


@functools.lru_cache(maxsize=65536)
def expanded(expression: Sum) -> tuple:
    """The expanded polynomial of an expression, as a sorted tuple of (exponents, coefficient). A cache keeps it: the
    program reads the same sums again and again."""
    return tuple(sorted(merged_polynomial(expression).items()))


def expanded_sum(expression: Sum) -> Sum:
    return Sum(tuple(monomial_term(c, e) for e, c in expanded(expression)))


def is_polynomial_sum(expression: Sum) -> bool:
    """A sum of products of numbers and powers only."""
    return all(not sums(item) for item in expression.terms)


WEIGHTS: dict = {}
MAX_WEIGHTS = 65536


def cached_weight(key: tuple, item: Term) -> int:
    """W of a term by the dynamic program, kept for each canonical form."""
    if key not in WEIGHTS:
        if len(WEIGHTS) >= MAX_WEIGHTS:
            WEIGHTS.clear()
        WEIGHTS[key] = program_weight(item)
    return WEIGHTS[key]


def program_weight(item: Term) -> int:
    """W of a term, by the dynamic program."""
    if is_zero(item):
        return 1
    inner = sums(item)
    zero_sums = [s for s in inner if not expanded(s)]
    if zero_sums:
        return min(fewest(s, no_limit=True) for s in zero_sums)
    own = atoms(item)
    base, mono = merge_count(own), monomial(1, own)
    merged = list(monomial_term(*mono).factors)
    if all(is_polynomial_sum(s) for s in inner):
        cost = sum(fewest(s, no_limit=True) for s in inner)
        return base + cost + polys_weight(item.sign, mono, tuple(expanded(s) for s in inner))
    options = []
    for position, chosen in enumerate(inner):
        if is_polynomial_sum(chosen):
            continue
        rest = [s for k, s in enumerate(inner) if k != position]
        options.append(fewest(chosen, no_limit=True) + weight(term(item.sign, own + rest + [expanded_sum(chosen)]),
                                                              no_limit=True))
        children = [c for part in chosen.terms
                    for c in sum_of([term(item.sign * part.sign, list(part.factors) + merged + rest)]).terms]
        options.append(base + 1 + sum(weight(child, no_limit=True) for child in children))
    return min(options)


def sum_count(expression: Sum) -> int:
    """The number of sums in the expression, also in its sums."""
    return sum(1 + sum_count(s) for item in expression.terms for s in sums(item))


def low_weight(item: Term) -> int:
    """A lower bound of W: one move for each sum, the products of the atoms of the term, and its monomials."""
    if is_zero(item):
        return 1
    alone = Sum((item,))
    return sum_count(alone) + merge_count(atoms(item)) + len(expanded(alone))


@functools.lru_cache(maxsize=65536)
def weight(item: Term, no_limit: bool = False) -> int:
    """W of a term: the program up to PROGRAM_RAW_PRODUCTS raw products (or with no_limit=True), else the lower bound
    low_weight. The program gives the W of a route: not below W, and above W for some terms of levels 4 and 5. A cache
    keeps it for each term: thus a term that occurs again needs no canonical form (WEIGHTS)."""
    alone = Sum((item,))
    try:
        large = size(alone, PROGRAM_RAW_PRODUCTS) > PROGRAM_RAW_PRODUCTS
    except ExpressionTooLarge:
        large = True
    if large and not no_limit:
        return low_weight(item)
    return cached_weight(canonical(alone), item)


def high_weight(item: Term) -> int:
    """An upper bound of W: the program up to PROGRAM_RAW_PRODUCTS raw products, else the moves of the solver route."""
    alone = Sum((item,))
    try:
        large = size(alone, PROGRAM_RAW_PRODUCTS) > PROGRAM_RAW_PRODUCTS
    except ExpressionTooLarge:
        large = True
    return remaining(ordered_expression(alone)) + len(expanded(alone)) if large else weight(item)


def fewest(expression: Sum, no_limit: bool = False) -> int:
    """D*: the moves from the expression to its expanded polynomial, with W from weight(). It is the fewest moves
    where the program is exact. At levels 4 and 5, it can be above them. A term of more than PROGRAM_RAW_PRODUCTS raw
    products gets the lower bound low_weight, unless no_limit=True."""
    return sum(weight(item, no_limit) for item in expression.terms) - len(expanded(expression))
