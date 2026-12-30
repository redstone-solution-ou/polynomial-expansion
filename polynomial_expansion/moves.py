"""The moves of the solver properties on any route, and the count of the moves between 2 steps.

A move applies one math property of the solver (solver.py) at one place of an expression, in any order:
- the product of 2 numbers, or of 2 powers of one variable, in a product
- the sum of 2 like monomials in a sum, and the removal of a term with the factor 0
- distributivity: a sum in a product goes over a part of the other factors of the product, with the sign or not. When
  it goes over all of them and over the sign, its terms go into the enclosing sum.
The notation rules of the solver are not moves: the order of the factors and of the terms, a factor 1, a sum of one
term in parentheses (expressions.py), and also the other factors of a term with the factor 0 (0x and 0 are equal).
Each step of the solver is one move. A partial product, for example (x + 2)(x - 3)(x + 4) =
(x(x - 3) + 2(x - 3))(x + 4), or the distribution of the larger sum first, is also one move.

move_count(a, b) gives the count of the moves from a step to the next step, and a flag: True when the count found a
route of this count, False when it found no route in its limits. moves_between(a, b) gives only the count.
- 0 when b is a new notation of a, 1 when one move turns a into b (exact).
- None when no moves reach b from a (reachable). Each of these facts about moves gives a check. Thus the check has
  no false None:
  - A move never adds a raw product (an expression with no parentheses). It never adds a sum around a raw product,
    and never adds a power of a variable on it (x^2 = x*x). Thus it never splits a number (-24 = -23 - 1). It adds a
    term with the factor 0 only when 2 like monomials have the sum 0.
  - For each exponents, the raw products plus their numbers never grow. Thus a number that a step splits into a
    product (6x = 2*3x) is not reachable.
  - Only the sum of 2 like monomials changes the coefficient of a raw product, and it removes a raw product. Thus
    when the raw products of some exponents keep their number, they keep their coefficients.
  - A term that is not a merged monomial comes from one term: its raw products come from it. When the sums of that
    term are expanded polynomials, the primitive part of the product of the sums of the new term divides the product
    of the primitive parts of its sums. Thus 2 terms never give one product of sums, and a part of a sum never becomes
    a sum. The polynomial 0 divides only 0, thus a sum of value 0 never comes from such sums: x^2 - 1 + x(1 - 1) is
    not reachable from (x - 1)(x + 1).
  - The same is true for the changed factors of one changed term with no sum of value 0 (has_zero_sum), and in one
    changed sum. Thus a step back that undoes a distribution in parentheses is not reachable, for example
    (x(x - 3) + 2(x - 3))(x + 4) = (x + 2)(x - 3)(x + 4). A step that takes a sign out of a sum is also not reachable.
  - A move makes a new sum only when a sum goes over other factors. Thus a sum of the old step divides the polynomial
    of each new sum, and a factorization is not reachable.
- Else the count of the moves on the changed part (core_parts: the changed terms, or the changed factors of one changed
  term with no sum of value 0, again and again). part_count gives it:
  - When b has only merged monomials, and the expanded terms of a give them by sums of like monomials
    (is_coarsening): the route of the program of fewest.py for each term to its monomials (above
    fewest.PROGRAM_RAW_PRODUCTS raw products, the route of the solver), then these sums (coarsening_count). Where D* is
    exact, it is the fewest moves: the difference of the fewest moves of a and of b is a lower bound.
  - When a is one term with expanded sums of 2 monomials or more, and b is one term (group_count): such a term stays
    one term on each route, and its sums never lose their parentheses. Thus each sum of b comes from one group of
    factors of a, the groups share no factor, and the sign of a goes into one group or stays. The count is the
    minimum over the groups of the counts of the groups (part_count again) and of the products of the atoms. Thus the
    signs of 2 sums never change at once.
  - When a has 2 terms or more (split_count): moves in 2 terms of a sum do not change each other. Thus each term of b
    comes from one term of a, but a merged monomial can take parts from several terms (assignments). The count is the
    sum of the counts of the terms (part_count again) and of the sums of like monomials between them. The assignments
    with no other leftover parts than those of the merged monomials go first. A term 0 of b is a sum of like monomials
    with the sum 0 that is not removed.
  - When a is one term and b has 2 terms or more (distributed_count): the full distribution of one sum of a, and the
    count of each branch to its terms of b (an assignment again). Before it, some moves can change a: a group of
    factors can become a sum of b (common_sums), the atoms can merge (merged_atoms), like monomials of the distributed
    sum can add (collected_sums), and the other factors can change (shared_count): one move before the distribution
    is one move in place of one move in each branch. Each option of the lowest count with no shared move gets the
    search of the shared moves. With no such route, the sum goes first over a part of the other factors, then over the
    rest and the sign (staged_count).
  - The route of the solver from a in the order of its forms (solver_count), for a step or when the split finds no
    route: when it reaches b, its count is the count of a route. k is the lowest count, and the next searches look
    only for a shorter route. k = 2 is the fewest moves, because one move does not reach b.
  - A short search (short_count) for a route of 2 moves, when k is 3 or more or no route is found: each result of one
    move from a gets the check of one move to b. It uses no D*, thus its count is the fewest moves. When it finds no
    route, a count k = 3 is the fewest moves too: then the count is 3, with no other search. For a step, it starts only
    when D*(a) - D*(b) is 2 or less. A search of 3 moves took the work of the other searches, and it found no lower
    count (SHORT_MOVES).
  - For a step (not a count inside a count), an A* search over the moves (search_count), on a changed part of
    SEARCH_RAW_PRODUCTS raw products or less. Its estimate is D*(state) - D*(b), and it expands only the states that
    reachable() keeps. Its count is the count of a route, and a search with no route left shows that no moves reach b.
    Where D* is exact, the estimate is a lower bound, thus the count is the fewest moves. It stops with k when no
    route shorter than k is left.
  - For a step, with no route found, a greedy search (greedy_count).
- Each count is the count of a route. At levels 4 and 5, D* can be above the fewest moves (fewest.py). Also the routes
  of the split, of the solver and of the greedy search need not be the shortest. Then a count can be above the fewest
  moves.
- The limits keep the time of the score of one reply, and they do not depend on the cache:
  - The work: one unit for each result of a move, REACHABLE_WORK for each check of routes (reachable), SOLVER_WORK
    for each state of the route of the solver, and ESTIMATE_WORK for each raw product of a new term that the estimate
    of the A* search reads: the program of D* takes the most time of this search.
  - Each count has its own limits: STEP_SUCCESSORS results of moves for its short search, SEARCH_STATES expanded
    states, SEARCH_SUCCESSORS results of moves and SEARCH_WORK work for its A* search, and COUNT_WORK work for its
    split and its greedy search. A count inside a count (in the split, in the groups) has half the limit
    (child_limit), and no A* search and no greedy search.
    Thus a count depends only on the 2 parts and on its limit, and COUNTS keeps it with its work. The searches take
    the terms and the factors of the 2 parts in their order, thus each count takes the 2 parts in the order of their
    forms (ordered_step, expressions.ordered_expression), and the results of the moves of a state come from its
    ordered expression. Thus a count depends only on the forms of the 2 parts, not on the order of their terms and
    factors, and the key of COUNTS has the 2 forms.
  - The counts of one reply share a Budget: REPLY_WORK work for the counts with their searches, then EXACT_WORK work
    for the counts with no search (the limit 0): only the exact counts of one move, of a coarsening and of the groups.
    Each count takes its work from it, also a count from COUNTS. Only this work stops the searches: a step with no
    route found or with no point does not stop the searches of the next steps. After the 2 works, only one_move()
    continues. Before them, the flag False shows that the count found no route in its own limits.
"""
import functools
import heapq
import itertools
import math
from collections import Counter

from .expressions import (INDEX, VARIABLES, ZERO_FORM, Power, Sum, Term, atoms, is_zero, merge_count, monomial,
                          monomial_term, ordered_expression, sum_of, sums, term)
from .fewest import high_weight, product, weight
from .solver import MAX_MONOMIALS, ExpressionTooLarge, is_monomial, size
from .solver import step as solver_step

PACKED_BITS = 16
PACKED = {variable: 1 << (PACKED_BITS * position) for position, variable in enumerate(VARIABLES)}
PACKED_MASK = (1 << PACKED_BITS) - 1
NUMBER_UNIT = 1 << (PACKED_BITS * len(VARIABLES))
SEARCH_STATES = 200
SEARCH_RAW_PRODUCTS = 16
SEARCH_SUCCESSORS = 200
SEARCH_WORK = 2000
ESTIMATE_WORK = 1
SHORT_MOVES = 2
STEP_SUCCESSORS = 500
REACHABLE_WORK = 8
SOLVER_WORK = 4
COUNT_WORK = 4000
MIN_COUNT_WORK = 250
REPLY_WORK = 6000
EXACT_WORK = 1000
SOLVER_MOVES = 200
GREEDY_SHARE = 4
SPLIT_ASSIGNMENTS = 20
COMMON_SUMS = 3
ASSIGNMENT_TRIES = 2000
SPLIT_VALUES = 12
SPLIT_CHOICES = 8
MAX_DIVISION_STEPS = 4096


class Budget:
    """The limits of the counts of one reply: the work that the counts with their searches may still do (REPLY_WORK:
    one unit for each result of a move, and REACHABLE_WORK for each check of routes), then the work of the counts with
    no search (EXACT_WORK). Each count takes its work from it, also a count from COUNTS: COUNTS keeps the work of each
    count with it. Thus the work that is left, and the counts of the next steps, do not depend on the cache. When no
    work is left, a count has the limit 0 (part_count): no search. When no exact work is left too, only the check of
    one move continues."""

    __slots__ = ("work", "exact")

    def __init__(self, work: int = REPLY_WORK, exact: int = EXACT_WORK):
        self.work, self.exact = work, exact


def step_form(expression: Sum, known: dict | None = None) -> tuple:
    """The canonical form (expressions.canonical) with one form for each term with the factor 0. known: the forms of
    some sums and terms by their id (form_map), for objects that stay alive."""
    if known is not None:
        found = known.get(id(expression))
        if found is not None:
            return found
    return tuple(sorted([term_form(item, known) for item in expression.terms]))


class Step:
    """An expression with the form of each term, its form, its raw profile and the polynomials of its sums, each
    computed once."""

    __slots__ = ("expression", "term_forms", "form", "_profile", "_sum_polynomials")

    def __init__(self, expression: Sum, known: dict | None = None):
        self.expression = expression
        self.term_forms = [term_form(item, known) for item in expression.terms]
        self.form = tuple(sorted(self.term_forms))
        self._profile = None
        self._sum_polynomials = None

    @property
    def profile(self) -> tuple:
        if self._profile is None:
            self._profile = raw_profile(self.form)
        return self._profile

    @property
    def sum_polynomials(self) -> dict:
        if self._sum_polynomials is None:
            self._sum_polynomials = form_sum_polynomials(self.form)
        return self._sum_polynomials


def ordered_step(step: Step) -> Step:
    """The step with the terms of each sum and the factors of each term in the order of their forms
    (expressions.ordered_expression). The counts take the terms and the factors in their order, thus a count on the
    ordered steps depends only on the forms of the 2 steps."""
    expression = ordered_expression(step.expression)
    return step if expression == step.expression else Step(expression)


def as_step(expression) -> Step:
    return expression if isinstance(expression, Step) else Step(expression)


def term_form(item: Term, known: dict | None = None) -> tuple:
    """The sign and the sorted forms of the factors (factor_form), or ZERO_FORM for a term with the factor 0. known:
    as in step_form()."""
    if known is not None:
        found = known.get(id(item))
        if found is not None:
            return found
    factors = item.factors
    if 0 in factors:
        return ZERO_FORM
    forms = []
    for factor in factors:
        kind = type(factor)
        if kind is int:
            forms.append((0, factor))
        elif kind is Power:
            forms.append((1, factor.variable, factor.exponent))
        else:
            forms.append((2, step_form(factor, known)))
    forms.sort()
    return item.sign, tuple(forms)


def form_map(expression: Sum, known: dict) -> tuple:
    """The form of the expression. known gets the form of each term and of each sum in it, by their id."""
    forms = []
    for item in expression.terms:
        if 0 in item.factors:
            found = ZERO_FORM
        else:
            factors = []
            for factor in item.factors:
                kind = type(factor)
                if kind is int:
                    factors.append((0, factor))
                elif kind is Power:
                    factors.append((1, factor.variable, factor.exponent))
                else:
                    factors.append((2, form_map(factor, known)))
            factors.sort()
            found = item.sign, tuple(factors)
        known[id(item)] = found
        forms.append(found)
    form = tuple(sorted(forms))
    known[id(expression)] = form
    return form


def factor_form(factor) -> tuple:
    if isinstance(factor, Sum):
        return 2, step_form(factor)
    return (1, factor.variable, factor.exponent) if isinstance(factor, Power) else (0, factor)


def distributions(item: Term):
    """Each result of one distribution in the term: a list of terms of the enclosing sum. 2 groups of factors with the
    same forms give the same result, thus only the first one gives it."""
    factors, seen = list(item.factors), set()
    forms = [factor_form(factor) for factor in factors]
    for position, chosen in enumerate(factors):
        if not isinstance(chosen, Sum):
            continue
        others = [k for k in range(len(factors)) if k != position]
        for count in range(len(others) + 1):
            for group in itertools.combinations(others, count):
                for with_sign in ([False, True] if item.sign == -1 else [False]):
                    key = forms[position], tuple(sorted(forms[k] for k in group)), with_sign
                    if (not group and not with_sign) or key in seen:
                        continue
                    seen.add(key)
                    moved = [factors[k] for k in group]
                    rest = [factors[k] for k in others if k not in group]
                    inner = [term((item.sign if with_sign else 1) * part.sign, list(part.factors) + moved)
                             for part in chosen.terms]
                    outer = 1 if with_sign else item.sign
                    result = inner if not rest and outer == 1 else [term(outer, rest + [sum_of(inner)])]
                    yield list(sum_of(result).terms)


def merges(item: Term):
    """Each result of the product of 2 numbers or of 2 powers of one variable in the term."""
    factors = list(item.factors)
    numbers = [k for k, f in enumerate(factors) if isinstance(f, int)]
    pairs = [(a, b, factors[a] * factors[b]) for a, b in itertools.combinations(numbers, 2)]
    for variable in "xyz":
        powers = [k for k, f in enumerate(factors) if isinstance(f, Power) and f.variable == variable]
        pairs += [(a, b, Power(variable, factors[a].exponent + factors[b].exponent))
                  for a, b in itertools.combinations(powers, 2)]
    for first, second, merged in pairs:
        yield [term(item.sign, [f for k, f in enumerate(factors) if k not in (first, second)] + [merged])]


def term_moves(item: Term):
    """Each result of one move in the term: a list of terms of the enclosing sum. A term with the factor 0 has no
    move, only its removal from the sum."""
    if is_zero(item):
        return
    yield from merges(item)
    yield from distributions(item)
    for position, factor in enumerate(item.factors):
        if isinstance(factor, Sum):
            for result in sum_moves(factor):
                yield [term(item.sign, item.factors[:position] + (result,) + item.factors[position + 1:])]


def collections(terms: list):
    """Each result of the sum of 2 like monomials of the terms, or of the removal of a term with the factor 0."""
    for position, item in enumerate(terms):
        if is_zero(item):
            yield terms[:position] + terms[position + 1:]
    found = [(k, monomial(item.sign, item.factors)) for k, item in enumerate(terms) if is_monomial(item)]
    for (first, (c1, e1)), (second, (c2, e2)) in itertools.combinations(found, 2):
        if e1 == e2:
            kept = list(terms)
            kept[first] = monomial_term(c1 + c2, e1) if c1 + c2 else Term(1, (0,))
            del kept[second]
            yield kept


def sum_moves(expression: Sum):
    """Each result of one move in the sum: a Sum."""
    terms = list(expression.terms)
    for kept in collections(terms):
        yield sum_of(kept)
    for position, item in enumerate(terms):
        for replacement in term_moves(item):
            yield sum_of(terms[:position] + replacement + terms[position + 1:])


def difference(first: list, second: list, form) -> tuple[list, list]:
    """The items of first that are not in second, and the items of second that are not in first, by their form."""
    left, right = Counter(form(item) for item in second), Counter(form(item) for item in first)
    only_first, only_second = [], []
    for item in first:
        if left[form(item)]:
            left[form(item)] -= 1
        else:
            only_first.append(item)
    for item in second:
        if right[form(item)]:
            right[form(item)] -= 1
        else:
            only_second.append(item)
    return only_first, only_second


def same_terms(first: list, second: list) -> bool:
    return len(first) == len(second) and Counter(map(term_form, first)) == Counter(map(term_form, second))


def without(factors: list, factor) -> list:
    """The factors with one occurrence of this factor object less."""
    position = next(k for k, f in enumerate(factors) if f is factor)
    return factors[:position] + factors[position + 1:]


def full_distributions(item: Term, most: int | None = None):
    """Each result of the distribution of one sum of the term over all its other factors and its sign, for the sums of
    most terms or less (all sums for None). Each term of the sum gives one term or more of the result."""
    for chosen in sums(item):
        if most is not None and len(chosen.terms) > most:
            continue
        rest = without(list(item.factors), chosen)
        yield list(sum_of([term(item.sign * part.sign, list(part.factors) + rest) for part in chosen.terms]).terms)


def absorbed(chosen: Sum, group: list, sign: int) -> Sum:
    """The sum after it goes over the group of factors, with the sign."""
    return sum_of([term(sign * part.sign, list(part.factors) + group) for part in chosen.terms])


def term_difference(first: Step, second: Step) -> tuple[list, list]:
    """The terms of first that are not in second, and the terms of second that are not in first, by their form."""
    left, right = Counter(second.term_forms), Counter(first.term_forms)
    only_first, only_second = [], []
    for item, form in zip(first.expression.terms, first.term_forms):
        if left[form]:
            left[form] -= 1
        else:
            only_first.append(item)
    for item, form in zip(second.expression.terms, second.term_forms):
        if right[form]:
            right[form] -= 1
        else:
            only_second.append(item)
    return only_first, only_second


def one_move(first, second) -> bool:
    """True when one move turns the first expression into the second one (2 Sums or 2 Steps)."""
    only_first, only_second = term_difference(as_step(first), as_step(second))
    if len(only_first) == 2:
        return any(same_terms(kept, only_second) for kept in collections(only_first))
    if len(only_first) != 1:
        return False
    item = only_first[0]
    if is_zero(item):
        return not only_second
    if len(only_second) != 1:
        return any(same_terms(result, only_second) for result in full_distributions(item, len(only_second)))
    return term_move(item, only_second[0])


def term_move(item: Term, target: Term) -> bool:
    """True when one move turns the term into the target term: a product of 2 atoms, a distribution over a part of the
    factors, or a move in one sum."""
    only_item, only_target = difference(list(item.factors), list(target.factors), factor_form)
    if item.sign == target.sign and len(only_item) == 2 and len(only_target) == 1:
        if any(same_terms(result, [target]) for result in merges(item)):
            return True
    changed = [f for f in only_item if isinstance(f, Sum)]
    if len(only_target) == 1 and isinstance(only_target[0], Sum):
        goal = step_form(only_target[0])
        for chosen in changed:
            group = without(only_item, chosen)
            for with_sign in ([False, True] if item.sign == -1 else [False]):
                if (1 if with_sign else item.sign) == target.sign and (group or with_sign) and step_form(
                        absorbed(chosen, group, item.sign if with_sign else 1)) == goal:
                    return True
        if len(only_item) == 1 and changed and item.sign == target.sign and one_move(changed[0], only_target[0]):
            return True
    if len(only_item) != 1 or not changed or len(changed[0].terms) != 2:
        return False
    rest = without(list(item.factors), changed[0])
    return any(same_terms([term(item.sign, rest + [sum_of(kept)])], [target])
               for kept in collections(list(changed[0].terms)))


@functools.lru_cache(maxsize=65536)
def form_profile(form: tuple) -> tuple:
    """The raw products of the sum of this form. For the raw products with no factor 0: ((their exponents, the sums
    around them, their numbers of powers of x, y and z and of numbers), number) pairs. The exponents and the atoms are
    one integer each, with PACKED_BITS bits for each variable, and the numbers above them (NUMBER_UNIT). Then the
    number of raw products with the factor 0: a term with the factor 0 counts once for each raw product of the other
    sums of its products."""
    profile, zeros = {}, 0
    for item in form:
        if item == ZERO_FORM:
            zeros += 1
            continue
        exponents = powers = 0
        inner = []
        for factor in item[1]:
            if factor[0] == 1:
                unit = PACKED[factor[1]]
                exponents += unit * factor[2]
                powers += unit
            elif factor[0] == 2:
                inner.append(factor[1])
            else:
                powers += NUMBER_UNIT
        part, part_zeros = {(exponents, 0, powers): 1}, 0
        for sub in inner:
            sub_items, sub_zeros = form_profile(sub)
            if part_zeros or sub_zeros:
                part_zeros = part_zeros * (sum(n for _, n in sub_items) + sub_zeros) + sum(part.values()) * sub_zeros
            following = {}
            for (first, depth, first_powers), count in part.items():
                for (second, sub_depth, sub_powers), sub_count in sub_items:
                    key = (first + second, depth + sub_depth + 1, first_powers + sub_powers)
                    following[key] = following.get(key, 0) + count * sub_count
            part = following
        for key, count in part.items():
            profile[key] = profile.get(key, 0) + count
        zeros += part_zeros
    return tuple(profile.items()), zeros


@functools.lru_cache(maxsize=65536)
def raw_profile(form: tuple) -> tuple:
    """The raw products of form_profile() by their exponents, as (sums around them, products of powers to do, numbers,
    number of raw products) tuples. Then the number of raw products with no factor 0, and the number with the factor
    0."""
    items, zeros = form_profile(form)
    grouped, total = {}, 0
    for (exponents, depth, powers), count in items:
        merges = sum(max(0, (powers >> (PACKED_BITS * k) & PACKED_MASK) - 1) for k in range(len(VARIABLES)))
        grouped.setdefault(exponents, []).append((depth, merges, powers // NUMBER_UNIT, count))
        total += count
    return grouped, total, zeros


@functools.lru_cache(maxsize=65536)
def form_coefficients(form: tuple) -> tuple:
    """The signed coefficient of each raw product with no factor 0 of the sum of this form, by its exponents (packed
    as in form_profile): ((exponents, sorted coefficients), ...)."""
    found = {}
    for item in form:
        if item == ZERO_FORM:
            continue
        exponents, coefficient, inner = 0, item[0], []
        for factor in item[1]:
            if factor[0] == 0:
                coefficient *= factor[1]
            elif factor[0] == 1:
                exponents += PACKED[factor[1]] * factor[2]
            else:
                inner.append(factor[1])
        part = [(exponents, coefficient)]
        for sub in inner:
            part = [(e + sub_exponents, c * sub_coefficient) for e, c in part
                    for sub_exponents, coefficients in form_coefficients(sub) for sub_coefficient in coefficients]
        for e, c in part:
            found.setdefault(e, []).append(c)
    return tuple((e, tuple(sorted(coefficients))) for e, coefficients in found.items())


@functools.lru_cache(maxsize=65536)
def form_polynomial(form: tuple) -> tuple:
    """The expanded polynomial of the sum of this form, as a sorted tuple of (exponents, coefficient)."""
    totals = {}
    for item in form:
        if item == ZERO_FORM:
            continue
        coefficient, exponents, inner = item[0], [0, 0, 0], []
        for factor in item[1]:
            if factor[0] == 0:
                coefficient *= factor[1]
            elif factor[0] == 1:
                exponents[INDEX[factor[1]]] += factor[2]
            else:
                inner.append(factor[1])
        poly = (((tuple(exponents)), coefficient),)
        for sub in inner:
            poly = product(poly, form_polynomial(sub))
        for key, part in poly:
            totals[key] = totals.get(key, 0) + part
    return tuple(sorted((key, part) for key, part in totals.items() if part))


def reachable(first, second) -> bool:
    """False when no moves reach the second expression from the first one (2 Sums or 2 Steps): profiles_allow(),
    coefficients_allow() or terms_reachable() of the 2 expressions or of their changed factors (parts_reachable) is
    False, or a new sum has no divisor (new_sums_divide)."""
    first, second = as_step(first), as_step(second)
    return (profiles_allow(first.profile, second.profile) and coefficients_allow(first, second)
            and new_sums_divide(first, second) and terms_reachable(first, second) and parts_reachable(first, second))


def profiles_allow(first: tuple, second: tuple) -> bool:
    """False when the raw products of the second profile cannot come from those of the first one (raw_profile). A
    move never adds a raw product of some exponents, and never adds a sum around one or a power of a variable on one.
    Thus each set of raw products with d sums or more around them and k products of powers or more to do must not grow.
    For each exponents, the raw products plus their numbers must not grow: a product of 2 numbers removes a number, and
    the sum of 2 like monomials removes a raw product and adds at most one number. A term with the factor 0 comes only
    from 2 like monomials with the sum 0."""
    (before, first_total, first_zeros), (after, second_total, second_zeros) = first, second
    for exponents, later in after.items():
        earlier = before.get(exponents)
        if earlier is None:
            return False
        if sum(n * (1 + q) for _, _, q, n in later) > sum(n * (1 + q) for _, _, q, n in earlier):
            return False
        for depth, merges, _, _ in later:
            if (sum(n for d, m, _, n in later if d >= depth and m >= merges)
                    > sum(n for d, m, _, n in earlier if d >= depth and m >= merges)):
                return False
    return second_zeros <= first_zeros + (first_total - second_total) // 2


def coefficients_allow(first: Step, second: Step) -> bool:
    """False when the raw products of some exponents keep their number but not their signed coefficients
    (form_coefficients). Only the sum of 2 like monomials removes a raw product or changes a coefficient."""
    before = dict(form_coefficients(first.form))
    for exponents, coefficients in form_coefficients(second.form):
        earlier = before.get(exponents, ())
        if len(earlier) == len(coefficients) and earlier != coefficients:
            return False
    return True


def terms_reachable(first: Step, second: Step) -> bool:
    """False when a changed term of the second expression that is not a merged monomial (and not 0) has no possible
    source among the changed terms of the first one. The reason: such a term comes from one term, because the sum of 2
    like monomials gives a merged monomial. A possible source has raw products that allow it (profiles_allow). When
    the sums of the source are simple (is_simple), the primitive part of the product of the sums of the term must
    divide the product of the primitive parts of the sums of the source (sums_divide)."""
    only_first, only_second = term_difference(first, second)
    profiles = None
    for target in only_second:
        if is_zero(target) or is_monomial(target):
            continue
        if profiles is None:
            profiles = [raw_profile((term_form(item),)) for item in only_first]
        own = raw_profile((term_form(target),))
        if not any(profiles_allow(profile, own) and (not is_simple(item) or sums_divide(item, target))
                   for item, profile in zip(only_first, profiles)):
            return False
    return True


def primitive(poly: tuple) -> tuple:
    """The polynomial divided by the greatest common divisor of its monomials (integer and powers), with a positive
    leading coefficient. The primitive part of the polynomial 0 (the empty tuple) is 0."""
    if not poly:
        return poly
    common = functools.reduce(math.gcd, (coefficient for _, coefficient in poly))
    lowest = tuple(min(exponents[k] for exponents, _ in poly) for k in range(len(VARIABLES)))
    if poly[-1][1] < 0:
        common = -common
    return tuple((tuple(a - b for a, b in zip(exponents, lowest)), coefficient // common)
                 for exponents, coefficient in poly)


def sums_product(item: Term) -> tuple:
    """The product of the primitive parts of the polynomials of the sums of a term: 0 when a sum has the value 0."""
    found = PLUS_ONE
    for inner in sums(item):
        found = product(found, primitive(form_polynomial(step_form(inner))))
    return found


def sums_divide(item: Term, target: Term) -> bool:
    """For a term with simple sums: True when the primitive part of the product of the sums of the target divides the
    product of the primitive parts of the sums of the term. Each sum of a term that comes from it is one of its sums,
    or a new sum from one, times other sums of it and monomials. The sums of the target take each sum of the term at
    most once. The sums of the term are not 0, thus a target with a sum of value 0 gives False: the polynomial 0
    divides only 0 (quotient)."""
    return quotient(sums_product(item), primitive(sums_product(target))) is not None


def parts_reachable(first: Step, second: Step) -> bool:
    """False when one changed term has changed factors whose products (factor_parts) fail profiles_allow(),
    coefficients_allow() or terms_reachable(), also in one changed sum of them."""
    parts = factor_parts(first, second)
    if parts is None:
        return True
    part_first, part_second = Step(parts[0]), Step(parts[1])
    if part_first.form == first.form and part_second.form == second.form:
        return True
    return (profiles_allow(part_first.profile, part_second.profile) and coefficients_allow(part_first, part_second)
            and terms_reachable(part_first, part_second) and parts_reachable(part_first, part_second))


def factor_parts(first: Step, second: Step) -> tuple[Sum, Sum] | None:
    """For one changed term with a sum that stays one term: its changed factors and the changed factors of the new
    term, each as a product with the sign of its term. Else None, also for a term with a sum of value 0 (has_zero_sum).
    When the 2 terms have the sign -, the 2 products get the sign +, if no sum of the old term has a polynomial of one
    monomial. The reason: the sign then never leaves the term."""
    only_first, only_second = term_difference(first, second)
    if len(only_first) != 1 or len(only_second) != 1:
        return None
    item, target = only_first[0], only_second[0]
    if not sums(item) or is_zero(item) or is_zero(target) or has_zero_sum(item):
        return None
    changed, changed_target = difference(list(item.factors), list(target.factors), factor_form)
    signs = (item.sign, target.sign)
    if signs == (-1, -1) and all(len(form_polynomial(step_form(inner))) > 1 for inner in sums(item)):
        signs = (1, 1)
    return sum_of([term(signs[0], changed)]), sum_of([term(signs[1], changed_target)])


def has_zero_sum(item: Term) -> bool:
    """A sum of the term has the value 0, for example (1 - 1) or (0 + 0). The changed factors of such a term and of the
    new term can have different values, and a factor can go into such a sum with no change of its form: (0 + 0)x has
    the form of 0 + 0. Thus the checks and the counts do not split such a term into its changed factors (factor_parts,
    core_parts)."""
    return any(not form_polynomial(step_form(inner)) for inner in sums(item))


def form_sum_polynomials(form: tuple) -> dict:
    """The expanded polynomial of each sum in parentheses of the sum of this form, at any depth, by the form of the
    sum."""
    found = {}

    def visit(outer: tuple) -> None:
        for item in outer:
            if item == ZERO_FORM:
                continue
            for factor in item[1]:
                if factor[0] == 2 and factor[1] not in found:
                    found[factor[1]] = form_polynomial(factor[1])
                    visit(factor[1])

    visit(form)
    return found


def new_sums_divide(first: Step, second: Step) -> bool:
    """False when a sum of the second expression that the first one does not hold has a polynomial (not 0) that no
    sum of the first one divides. A move makes a new sum only when a sum goes over other factors: the new polynomial is
    the old one times their product."""
    old = first.sum_polynomials
    for form, poly in second.sum_polynomials.items():
        if form not in old and poly and not any(divides(divisor, poly) for divisor in old.values() if divisor):
            return False
    return True


@functools.lru_cache(maxsize=65536)
def divides(divisor: tuple, dividend: tuple) -> bool:
    """True when the polynomial divisor divides the polynomial dividend with integer coefficients (polynomials as
    sorted tuples of (exponents, coefficient)): the division of the leading terms in the order of the exponents. True
    also after MAX_DIVISION_STEPS steps, thus the check never refuses a step by error. The divisor 0 (the empty tuple)
    divides only 0."""
    if not divisor:
        return not dividend
    lead, lead_coefficient = divisor[-1]
    rest = dict(dividend)
    for _ in range(MAX_DIVISION_STEPS):
        if not rest:
            return True
        top = max(rest)
        coefficient = rest[top]
        if any(t < l for t, l in zip(top, lead)) or coefficient % lead_coefficient:
            return False
        shift, quotient = tuple(t - l for t, l in zip(top, lead)), coefficient // lead_coefficient
        for exponents, part in divisor:
            key = tuple(a + b for a, b in zip(exponents, shift))
            value = rest.get(key, 0) - quotient * part
            if value:
                rest[key] = value
            else:
                del rest[key]
    return True


def core_parts(first: Step, second: Step) -> tuple[Step, Step]:
    """The changed parts of 2 expressions: the changed terms, and for one changed term that stays one term, its
    changed factors as 2 products with the signs of the 2 terms, if no sum of the term has the value 0 (has_zero_sum).
    Then the changed parts of these parts, and so on."""
    while True:
        only_first, only_second = term_difference(first, second)
        if len(only_first) == 1 and len(only_second) == 1:
            item, target = only_first[0], only_second[0]
            if sums(item) and not is_zero(item) and not is_zero(target) and not has_zero_sum(item):
                changed, changed_target = difference(list(item.factors), list(target.factors), factor_form)
                part_first = Step(sum_of([term(item.sign, changed)]))
                part_second = Step(sum_of([term(target.sign, changed_target)]))
                if part_first.form != first.form or part_second.form != second.form:
                    first, second = part_first, part_second
                    continue
        if len(only_first) == len(first.expression.terms) and len(only_second) == len(second.expression.terms):
            return first, second
        first, second = Step(Sum(tuple(only_first))), Step(Sum(tuple(only_second)))


def lower_bound(first: Step, second: Step) -> int:
    """D*(first) - D*(second) from the weights of their terms (fewest.weight, fewest.high_weight). Where D* is exact
    on the terms of the first expression, it is a lower bound of the moves from the first expression to the second
    one. At levels 4 and 5, D* can be above the fewest moves, and then this value can be above the moves."""
    return sum(weight(item) for item in first.expression.terms) - sum(high_weight(item)
                                                                       for item in second.expression.terms)


def is_expanded(expression: Sum) -> bool:
    """A sum of merged monomials with different exponents: no move is left."""
    seen = set()
    for item in expression.terms:
        if not is_monomial(item):
            return False
        exponents = monomial(item.sign, item.factors)[1]
        if exponents in seen:
            return False
        seen.add(exponents)
    return True


def sum_partition(values: list, goals: list) -> bool:
    """True when the values split into one group for each goal, with the sum of the group equal to its goal, and one
    more group (maybe empty) with the sum 0."""
    if len(values) == len(goals):
        return sorted(values) == sorted(goals)
    if not goals:
        return sum(values) == 0
    goal, rest = goals[0], goals[1:]
    for count in range(1, len(values) - len(rest) + 1):
        for chosen in set(itertools.combinations(sorted(values), count)):
            if sum(chosen) == goal:
                kept = list(values)
                for value in chosen:
                    kept.remove(value)
                if sum_partition(kept, rest):
                    return True
    return False


def is_coarsening(first: Sum, second: Sum) -> bool:
    """The second sum has only merged monomials, and the expanded polynomials of the terms of the first sum give them
    by sums of like monomials (sum_partition). Then a route of D*(first) - D*(second) moves reaches the second sum:
    the route of the program of fewest.py for each term to its monomials, then these sums."""
    goals = {}
    for item in second.terms:
        if not is_monomial(item):
            return False
        coefficient, exponents = monomial(item.sign, item.factors)
        goals.setdefault(exponents, []).append(coefficient)
    values = {}
    for item in first.terms:
        for exponents, coefficient in form_polynomial((term_form(item),)):
            values.setdefault(exponents, []).append(coefficient)
    if any(exponents not in values for exponents in goals):
        return False
    return all(sum_partition(found, goals.get(exponents, [])) for exponents, found in values.items())


def is_searchable(expression: Sum) -> bool:
    """The expression has SEARCH_RAW_PRODUCTS raw products or less (solver.size): the search of its routes is
    short."""
    try:
        return size(expression, SEARCH_RAW_PRODUCTS) <= SEARCH_RAW_PRODUCTS
    except ExpressionTooLarge:
        return False


def is_simple(item: Term) -> bool:
    """A term with sums, and each sum is an expanded polynomial of 2 monomials or more (is_expanded)."""
    inner = sums(item)
    return bool(inner) and not is_zero(item) and all(len(s.terms) > 1 and is_expanded(s) for s in inner)


COUNTS: dict = {}
MAX_COUNTS = 65536
MISSING = object()


def move_count(first, second, budget: Budget | None = None) -> tuple[int, bool] | None:
    """The count of the moves from the first expression to the second one (2 Sums or 2 Steps), and a flag. None when
    no moves reach the second one. The flag is True when the count found a route: then the count is the count of this
    route, and it is the fewest moves where the count is exact (see the module docstring). The flag is False when the
    count found no route in its limits: then the count is 2. One move gets the count 1 with the work 1, as in
    part_count. Else the count is part_count on the changed parts (core_parts). budget: the limits of the counts of one
    reply (a new Budget when None). With no work left, the count has the limit 0, and it takes the exact work. With no
    exact work left too, the count is 1 for one move, else 2 with the flag False."""
    first, second = as_step(first), as_step(second)
    if first.form == second.form:
        return 0, True
    budget = Budget() if budget is None else budget
    if budget.work <= 0 and budget.exact <= 0:
        return (1, True) if one_move(first, second) else (2, False)
    if one_move(first, second):
        budget.work -= 1
        return 1, True
    if budget.work > 0:
        found, work = part_count(*core_parts(first, second))
        budget.work -= work
    else:
        found, work = part_count(*core_parts(first, second), 0)
        budget.exact -= work
    return found


def moves_between(first, second, budget: Budget | None = None) -> int | None:
    """The count of the moves from the first expression to the second one (2 Sums or 2 Steps), or None when no moves
    reach it (move_count)."""
    found = move_count(first, second, budget)
    return None if found is None else found[0]


def part_count(first: Step, second: Step, limit: int = COUNT_WORK) -> tuple:
    """A pair: the count of the moves between 2 changed parts with the flag of move_count (or None), and the work.
    The count takes the 2 parts in the order of their forms (ordered_step). Thus the result depends only on the forms
    of the 2 parts and on the limit, and COUNTS keeps it, with its work:
    - one_move(), then reachable() (None when no moves reach the second part)
    - a second part of merged monomials that the expanded terms of the first part give by sums (is_coarsening):
      coarsening_count()
    - else searched_count(): the groups of factors, the split, the route of the solver, the short search, the A* search
      and the greedy search, with limit as the work of the split and of the greedy search."""
    key = (first.form, second.form, limit)
    found = COUNTS.get(key, MISSING)
    if found is not MISSING:
        return found
    first, second = ordered_step(first), ordered_step(second)
    if first.form == second.form:
        found = (0, True), 0
    elif one_move(first, second):
        found = (1, True), 1
    elif not reachable(first, second):
        found = None, 1 + REACHABLE_WORK
    elif is_coarsening(first.expression, second.expression):
        found = (coarsening_count(first, second), True), 1 + REACHABLE_WORK
    else:
        result, work = searched_count(first, second, limit)
        found = result, work + 1 + REACHABLE_WORK
    if len(COUNTS) >= MAX_COUNTS:
        COUNTS.clear()
    COUNTS[key] = found
    return found


def coarsening_count(first: Step, second: Step) -> int:
    """The moves of a route to a second part of merged monomials (is_coarsening): for each term of the first part, the
    route of the program of fewest.py to its monomials, or the route of the solver above fewest.PROGRAM_RAW_PRODUCTS
    raw products (fewest.high_weight), then the sums of the like monomials. For terms of fewest.PROGRAM_RAW_PRODUCTS
    raw products or less, it is lower_bound(): where D* is exact, it is the fewest moves."""
    return max(2, sum(high_weight(item) for item in first.expression.terms)
               - sum(high_weight(item) for item in second.expression.terms))


def child_limit(limit: int) -> int:
    """The limit of the work of the routes of a count inside a count: half the limit, and MIN_COUNT_WORK or more. The
    limit 0 (no search) stays 0."""
    return 0 if limit <= 0 else max(MIN_COUNT_WORK, limit // 2)


def searched_count(first: Step, second: Step, limit: int) -> tuple:
    """A pair: the count and the flag (or None), and the work, for 2 changed parts that are not one move and not a
    coarsening. The searches go in this order, and each count is the count of a route:
    - one term with simple sums (is_simple) and one target term: group_count(), exact
    - with the limit 0 (no search): 2 with the flag False
    - split_count(): for a first part of 2 terms or more, its count is the result, because moves in 2 terms do not
      change each other. For one term, its count is k.
    - the route of the solver (solver_count), for the limit COUNT_WORK or when the split found no route. A lower
      count is the new k. k = 2 is the fewest moves, because one_move() found no move.
    - short_count() to the depth 2 (SHORT_MOVES), or k - 1, with at most STEP_SUCCESSORS * limit / COUNT_WORK results
      of moves. For the limit COUNT_WORK, only when lower_bound() allows it. When it shows that no route of k - 1
      moves or fewer exists, k is the fewest moves: no other search.
    - for the limit COUNT_WORK (the count of a step, not a count inside a count), search_count() on a first part of
      SEARCH_RAW_PRODUCTS raw products or less (is_searchable), with the bound k: None when its search shows that no
      moves reach the second part
    - for the limit COUNT_WORK, with no route found, greedy_count() with limit / GREEDY_SHARE work. Inside a count,
      the greedy search takes work from the other options of the split.
    - else k, or 2 with the flag False."""
    terms, targets = first.expression.terms, second.expression.terms
    if len(terms) == 1 and len(targets) == 1 and is_simple(terms[0]):
        return group_count(terms[0], targets[0], limit)
    if limit <= 0:
        return (2, False), 0
    count, work = split_count(first, second, limit)
    if count is not None and len(terms) >= 2:
        return (count, True), work
    if count is None or limit >= COUNT_WORK:
        solver, used = solver_count(first, second)
        work += used
        if solver is not None and (count is None or solver < count):
            count = solver
    deepest = SHORT_MOVES if count is None else min(SHORT_MOVES, count - 1)
    if deepest >= 2 and (limit < COUNT_WORK or lower_bound(first, second) <= deepest):
        short, used = short_count(first, second, max(1, STEP_SUCCESSORS * limit // COUNT_WORK), deepest)
        work += used
        if short:
            return (short, True), work
        if short is None and count == deepest + 1:
            return (count, True), work
    if count is not None and count <= SHORT_MOVES:
        return (count, True), work
    if limit >= COUNT_WORK and is_searchable(first.expression):
        found, used = search_count(first, second, bound=count)
        work += used
        if found is None or found[1]:
            return found, work
    if count is None and limit >= COUNT_WORK:
        count, used = greedy_count(first, second, limit // GREEDY_SHARE)
        work += used
    return ((2, False) if count is None else (count, True)), work


def factor_polynomial(factor) -> tuple:
    """The expanded polynomial of a factor: a number, a power or a sum."""
    if isinstance(factor, Sum):
        return form_polynomial(step_form(factor))
    if isinstance(factor, Power):
        exponents = [0, 0, 0]
        exponents[INDEX[factor.variable]] = factor.exponent
        return ((tuple(exponents), 1),)
    return (((0, 0, 0), factor),)


PLUS_ONE = (((0, 0, 0), 1),)
MINUS_ONE = (((0, 0, 0), -1),)


def quotient(dividend: tuple, divisor: tuple) -> tuple | None:
    """The exact quotient of 2 polynomials with integer coefficients (sorted tuples of (exponents, coefficient)), or
    None: the division of the leading terms in the order of the exponents. None also after MAX_DIVISION_STEPS steps,
    and for the divisor 0 (the empty tuple)."""
    if not divisor:
        return None
    lead, lead_coefficient = divisor[-1]
    rest, result = dict(dividend), {}
    for _ in range(MAX_DIVISION_STEPS):
        if not rest:
            return tuple(sorted(result.items()))
        top = max(rest)
        coefficient = rest[top]
        if any(t < l for t, l in zip(top, lead)) or coefficient % lead_coefficient:
            return None
        shift, part = tuple(t - l for t, l in zip(top, lead)), coefficient // lead_coefficient
        result[shift] = part
        for exponents, other in divisor:
            key = tuple(a + b for a, b in zip(exponents, shift))
            value = rest.get(key, 0) - part * other
            if value:
                rest[key] = value
            else:
                del rest[key]
    return None


def factor_groups(factors: list, goals: list):
    """Each assignment of groups of the factors to the goal polynomials: for each goal, (positions, sign), where the
    product of the factors at the positions is sign * the goal, and the group has a sum. The groups share no
    factor."""
    polys = [factor_polynomial(factor) for factor in factors]
    forms = [factor_form(factor) for factor in factors]

    def subsets(goal: tuple, free: list):
        def walk(start: int, remainder: tuple, chosen: list, has_sum: bool):
            if remainder in (PLUS_ONE, MINUS_ONE):
                if has_sum:
                    yield tuple(chosen), remainder[0][1]
                return
            for index in range(start, len(free)):
                position = free[index]
                if index > start and forms[free[index - 1]] == forms[position]:
                    continue
                rest = quotient(remainder, polys[position])
                if rest is not None:
                    yield from walk(index + 1, rest, chosen + [position], has_sum or isinstance(factors[position],
                                                                                                 Sum))
        yield from walk(0, goal, [], False)

    def assign(index: int, free: list):
        if index == len(goals):
            yield []
            return
        for positions, sign in subsets(goals[index], free):
            kept = [position for position in free if position not in positions]
            for rest in assign(index + 1, kept):
                yield [(positions, sign)] + rest

    yield from assign(0, sorted(range(len(factors)), key=lambda position: (forms[position], position)))


def partition_exists(values: list, goals: list, combine) -> bool:
    """True when the values split into one group for each goal, and the values of each group combine into its goal."""
    if not goals:
        return not values
    goal, rest = goals[0], goals[1:]
    for count in range(1, len(values) - len(rest) + 1):
        for chosen in set(itertools.combinations(sorted(values), count)):
            if functools.reduce(combine, chosen) == goal:
                kept = list(values)
                for value in chosen:
                    kept.remove(value)
                if partition_exists(kept, rest, combine):
                    return True
    return False


def atom_merges(pool: list, goals: list) -> int | None:
    """The products of 2 atoms that turn the atoms of the pool into the goal atoms, or None: each goal number is the
    product of numbers of the pool, and each goal power the product of powers of its variable."""
    numbers = ([f for f in pool if isinstance(f, int)], [f for f in goals if isinstance(f, int)])
    if not partition_exists(*numbers, lambda a, b: a * b):
        return None
    for variable in VARIABLES:
        exponents = [[f.exponent for f in group if isinstance(f, Power) and f.variable == variable]
                     for group in (pool, goals)]
        if not partition_exists(*exponents, lambda a, b: a + b):
            return None
    return len(pool) - len(goals)


def group_count(item: Term, target: Term, limit: int = COUNT_WORK) -> tuple:
    """A pair: the count of the moves from a term with sums to the target term and the flag of move_count (or None),
    and the work.
    For a term with simple sums (is_simple), such a term stays one term on each route, and its sums never lose their
    parentheses. Thus each sum of the target comes from one group of factors of the term (a sum, and the factors that
    go over it), and the groups share no factor (factor_groups). The other atoms give the atoms of the target by
    products (atom_merges). The sign of the term goes into one group when the term has the sign - and the target the
    sign +, else it stays. The count is the minimum over the groups of the sum of their counts (part_count of the group
    as a product and of its sum) and of the products of the atoms, and None shows that no moves reach the target. For
    another term (split_count), each count is the count of a route, and None shows only that no group gives a route.
    The groups with a count of the flag False give no count. After limit work (MIN_COUNT_WORK or more), a result with
    no count is 2 with the flag False. The counts of the groups have the limit child_limit(limit)."""
    signs = 1 if item.sign == -1 and target.sign == 1 else 0
    factors, goals = list(item.factors), sums(target)
    best, work, partial = None, 0, False
    for groups in factor_groups(factors, [factor_polynomial(goal) for goal in goals]):
        work += 1
        if work > max(limit, MIN_COUNT_WORK):
            partial = True
            break
        if sum(sign == -1 for _, sign in groups) != signs:
            continue
        used = {position for positions, _ in groups for position in positions}
        pool = [factor for position, factor in enumerate(factors) if position not in used]
        if any(isinstance(factor, Sum) for factor in pool):
            continue
        merges = atom_merges(pool, [factor for factor in target.factors if not isinstance(factor, Sum)])
        if merges is None:
            continue
        total, complete = merges, True
        for (positions, sign), goal in zip(groups, goals):
            found, spent = part_count(Step(sum_of([term(sign, [factors[position] for position in positions])])),
                                      Step(goal), child_limit(limit))
            work += spent
            if found is None:
                break
            total, complete = total + found[0], complete and found[1]
        else:
            if not complete:
                partial = True
            elif best is None or total < best:
                best = total
    if best is not None:
        return (best, True), work
    return ((2, False) if partial else None), work


def shared_terms(step: Step, goal: Counter) -> int:
    """The number of terms of the step that are in the goal (a Counter of term forms), with their multiplicity."""
    used, shared = {}, 0
    for form in step.term_forms:
        count = used.get(form, 0)
        if count < goal[form]:
            used[form], shared = count + 1, shared + 1
    return shared


def may_be_one_move(step: Step, goal: Counter, size: int) -> bool:
    """The numbers of terms allow one move from the step to the goal (a Counter of the term forms of size terms): one
    move changes one term, or adds 2 like monomials into one term."""
    shared = shared_terms(step, goal)
    return len(step.term_forms) - shared == 1 or (len(step.term_forms) - shared == 2 and size - shared == 1)


SUCCESSORS: dict = {}
MAX_SUCCESSORS = 128


def successors(state: Step):
    """The results of one move from the state (sum_moves) as Steps, each form once. The moves come from the ordered
    expression of the state (expressions.ordered_expression), thus the results and their order depend only on the form
    of the state. SUCCESSORS keeps the full lists of the last MAX_SUCCESSORS states by their form: when a step of a
    reply has no route found, the next steps start from the same step."""
    found = SUCCESSORS.get(state.form)
    if found is not None:
        yield from found
        return
    known, seen, found = {}, set(), []
    expression = ordered_expression(state.expression)
    form_map(expression, known)
    for result in sum_moves(expression):
        step = Step(result, known)
        if step.form not in seen:
            seen.add(step.form)
            found.append(step)
            yield step
    if len(SUCCESSORS) >= MAX_SUCCESSORS:
        SUCCESSORS.clear()
    SUCCESSORS[state.form] = found


def short_count(first: Step, second: Step, most: int = STEP_SUCCESSORS, deepest: int = SHORT_MOVES) -> tuple:
    """A pair: the fewest moves from the first part to the second one when they are 2 or 3, and deepest or less, and
    the work. Each result of one move from the first part gets the check of one move to the second part (one_move): 2
    moves. With deepest 3, the results of 2 moves get it: 3 moves. The results of one move that reachable() keeps go
    first when they share more terms with the second part. The search uses no D*, thus its count is the fewest moves.
    None: no route of deepest moves or fewer. False: the search stopped after most results of moves."""
    seen, level, goal, left, work = {first.form}, [], Counter(second.term_forms), most, 0
    for depth in range(2, deepest + 1):
        states = [first] if depth == 2 else sorted(level, key=lambda state: -shared_terms(state, goal))
        for state in states:
            if depth == 3:
                work += REACHABLE_WORK
                if not reachable(state, second):
                    continue
            for step in successors(state):
                if left <= 0:
                    return False, work
                left, work = left - 1, work + 1
                if step.form in seen:
                    continue
                seen.add(step.form)
                if may_be_one_move(step, goal, len(second.term_forms)) and one_move(step, second):
                    return depth, work
                if depth == 2:
                    level.append(step)
    return None, work


def search_count(first: Step, second: Step, most: int = SEARCH_SUCCESSORS, bound: int | None = None) -> tuple:
    """A pair: the count of the moves from the first part to the second one by an A* search over the moves and the flag
    of move_count (or None), and the work. The search expands only the states that reachable() keeps (it checks a state
    when it takes it from the queue), and its estimate of the moves left is lower_bound(). The count is the count of a
    route, and None shows that no moves reach the second part. Where D* is exact, the estimate is a lower bound, thus
    the count is the fewest moves. The work: one unit for each result of a move, REACHABLE_WORK for each check of
    routes, and the raw products of each new term that the estimate reads (ESTIMATE_WORK each): the program of D*
    takes the most time. After SEARCH_STATES expanded states, most results of moves or SEARCH_WORK work: the lowest
    estimate of a route that is left, with the flag False. bound: the count of a known route (solver_count). The search
    stops with it, and the flag True, when the lowest estimate of a route that is left is bound or more: where D* is
    exact, no route is shorter."""
    goal_weight = sum(high_weight(item) for item in second.expression.terms)
    weights, work = {}, 0

    def estimate(step: Step) -> int:
        nonlocal work
        total = 0
        for item, form in zip(step.expression.terms, step.term_forms):
            found = weights.get(form)
            if found is None:
                found = weights[form] = weight(item)
                work += ESTIMATE_WORK * size(Sum((item,)), MAX_MONOMIALS)
            total += found
        return max(0, total - goal_weight)

    best, queue, counter, expanded = {first.form: 0}, [(estimate(first), 0, 0, first)], 0, 0
    left = most
    while queue:
        total, minus_moves, _, state = heapq.heappop(queue)
        moves = -minus_moves
        if best[state.form] < moves:
            continue
        if state.form == second.form:
            return (moves, True), work
        if bound is not None and total >= bound:
            return (bound, True), work
        if moves:
            work += REACHABLE_WORK
            if not reachable(state, second):
                continue
        expanded += 1
        if expanded > SEARCH_STATES:
            return (max(2, total), False), work
        known, expression = {}, ordered_expression(state.expression)
        form_map(expression, known)
        for result in sum_moves(expression):
            if left <= 0 or work > SEARCH_WORK:
                return (max(2, total), False), work
            left, work = left - 1, work + 1
            step = Step(result, known)
            if best.get(step.form, moves + 2) <= moves + 1:
                continue
            best[step.form] = moves + 1
            counter += 1
            heapq.heappush(queue, (moves + 1 + estimate(step), -(moves + 1), counter, step))
    return None, work


def solver_count(first: Step, second: Step) -> tuple:
    """A pair: the moves of the route of the solver (solver.step) from the first part to the second part (or None
    when this route does not reach it in SOLVER_MOVES moves), and the work: SOLVER_WORK for each state."""
    state, work = first.expression, 0
    for count in range(1, SOLVER_MOVES + 1):
        state = solver_step(state)
        if state is None:
            break
        work += SOLVER_WORK
        if step_form(state) == second.form:
            return count, work
    return None, work


def common_sums(item: Term, second: Step, limit: int) -> tuple:
    """The changes of a term before a full distribution, and the work: (the moves, the term after them) for each sum of
    the terms of the second part that a group of factors of the term can become (factor_groups), at most COMMON_SUMS
    of them. A candidate is a sum that the term does not hold. The candidates that more terms of the second part hold
    go first. Before a full distribution, a group changes one time. After it, it changes in each term. The sign of the
    term goes into the group when the product of the group is - the sum, as in group_count()."""
    holders = Counter(form for target in second.expression.terms
                      for form in {factor_form(factor) for factor in target.factors if isinstance(factor, Sum)})
    own = {factor_form(factor) for factor in item.factors}
    goals = {}
    for target in second.expression.terms:
        for factor in target.factors:
            if isinstance(factor, Sum) and factor_form(factor) not in own:
                goals.setdefault(factor_form(factor), factor)
    factors, found, work = list(item.factors), [], 0
    for form, goal in sorted(goals.items(), key=lambda pair: -holders[pair[0]]):
        if len(found) >= COMMON_SUMS:
            break
        for (positions, sign), in itertools.islice(factor_groups(factors, [factor_polynomial(goal)]), COMMON_SUMS):
            work += 1
            if sign == -1 and item.sign == 1:
                continue
            count, used = part_count(Step(sum_of([term(sign, [factors[p] for p in positions])])), Step(goal), limit)
            work += used
            if count is not None and count[1]:
                rest = [factor for position, factor in enumerate(factors) if position not in positions]
                found.append((count[0], term(item.sign * sign, rest + [goal])))
                break
    return found, work


def term_work(item: Term) -> int:
    """The sums of a term at all depths, and the products of its atoms to do (expressions.merge_count): a part of the
    lower bound of fewest.low_weight, with no expansion."""
    if is_zero(item):
        return 0
    return merge_count(atoms(item)) + sum(1 + sum(term_work(part) for part in inner.terms) for inner in sums(item))


def merged_atoms(item: Term) -> tuple[int, Term]:
    """The products of 2 atoms that merge the numbers and the powers of each variable of a term (merge_count), and the
    term after them."""
    own = atoms(item)
    coefficient, exponents = monomial(1, own)
    return merge_count(own), term(item.sign, list(monomial_term(coefficient, exponents).factors) + sums(item))


def split_count(first: Step, second: Step, limit: int) -> tuple:
    """A pair: the count of a route that splits the pair into pairs of fewer raw products (or None), and the work.
    Moves in 2 terms of a sum do not change each other:
    - A first part of 2 terms or more: each term of the second part comes from one term of the first part
      (assignments). The count is the sum of the counts of the terms (part_count), and of the sums of the like
      monomials between them.
    - A first part of one term and a second part of 2 terms or more: distributed_count().
    - One term to one term: group_count().
    Each count is the count of a route. The search stops after limit work, and the counts inside it have the limit
    child_limit(limit)."""
    terms, inner, work = first.expression.terms, child_limit(limit), 0
    if len(terms) >= 2:
        for tried, (groups, total) in enumerate(assignments(first, second)):
            if tried >= SPLIT_ASSIGNMENTS or work > limit:
                break
            work += 1
            for item, group in zip(terms, groups):
                found, used = part_count(Step(Sum((item,))), Step(Sum(tuple(group))), inner) if group else (None, 0)
                work += used
                if found is None or not found[1]:
                    break
                total += found[0]
            else:
                return total, work
        return None, work
    if len(second.expression.terms) >= 2:
        return distributed_count(terms[0], second, limit)
    found, used = group_count(terms[0], second.expression.terms[0], inner)
    return (found[0] if found is not None and found[1] else None), work + used


def rest_moves(item: Term):
    """The results of term_moves() of the term, with the moves in its sums first."""
    if is_zero(item):
        return
    for position, factor in enumerate(item.factors):
        if isinstance(factor, Sum):
            for result in sum_moves(factor):
                yield [term(item.sign, item.factors[:position] + (result,) + item.factors[position + 1:])]
    yield from merges(item)
    yield from distributions(item)


def branch_total(start: Term, parts: list, goals: list, limit: int) -> tuple:
    """A pair: the sum of the counts of the branches (or None), and the work. A branch is a part (a term of the
    distributed sum) times the factors and the sign of start: the result of the full distribution for this part. Each
    branch gets part_count() to its goal, with the limit. None when a branch has no route found."""
    total, work = 0, 0
    for part, goal in zip(parts, goals):
        branch = sum_of([term(start.sign * part.sign, list(part.factors) + list(start.factors))])
        found, used = part_count(*core_parts(Step(branch), goal), limit)
        work += used
        if found is None or not found[1]:
            return None, work
        total += found[0]
    return total, work


def distributed_count(item: Term, second: Step, limit: int) -> tuple:
    """A pair: the count of a route from one term to a second part of 2 terms or more (or None), and the work. The term
    becomes terms by the full distribution of one of its sums. Before it, some moves can change the term:
    - a group of factors can become a sum of the second part (common_sums), and the atoms can merge (merged_atoms).
      Each term with merged atoms goes before the term with no merge: the solver also merges the atoms first.
    - sums of like monomials in the distributed sum (collected_sums): each one makes one branch less
    - moves on the other factors (shared_count): one move before the distribution, in place of one move in each branch.
      Each option of the lowest count with no shared move gets this search, while work is left: 2 such options can
      give different counts after their shared moves.
    The terms of the second part go to the branches (assignments), thus each branch gets its own count (branch_total).
    With no such route, staged_count(). The counts inside have the limit child_limit(limit)."""
    inner, best = child_limit(limit), None
    changes, work = common_sums(item, second, inner)
    options = []
    for moves, option in changes + [(0, item)]:
        if not is_zero(option) and merge_count(atoms(option)):
            merges, merged = merged_atoms(option)
            options.append((moves + merges, merged))
        options.append((moves, option))
    starts = []
    for moves, option in options:
        seen = set()
        for chosen in sums(option):
            form = factor_form(chosen)
            if form in seen or work > limit:
                continue
            seen.add(form)
            rest = without(list(option.factors), chosen)
            for collected, variant in collected_sums(chosen):
                if work > limit:
                    break
                changed = term(option.sign, rest + [variant]) if collected else option
                if not any(factor is variant for factor in changed.factors):
                    continue
                found, used = branches_start(changed, variant, second, inner)
                work += used
                if found is not None:
                    starts.append((moves + collected + found[0], moves + collected, found))
    if not starts:
        for moves, option in options:
            for chosen in sums(option):
                if work > limit:
                    break
                found, used = staged_count(option, chosen, second, inner)
                work += used
                if found is not None and (best is None or moves + found < best):
                    best = moves + found
        return best, work
    starts.sort(key=lambda entry: entry[0])
    best = starts[0][0]
    for total, moves, (_, state, parts, goals, collected, value) in starts:
        if work > limit or total > starts[0][0]:
            break
        found, used = shared_count(state, parts, goals, value, limit - work)
        work += used
        best = min(best, moves + 1 + collected + found)
    return best, work


def collected_sums(chosen: Sum, most: int = 6) -> list:
    """The sum and the sums after sums of its like monomials, as (moves, sum) pairs with the fewest moves first: at most
    most pairs. Only sums of 2 terms or more stay sums."""
    found, level, seen = [(0, chosen)], [chosen], {step_form(chosen)}
    moves = 0
    while level and len(found) < most:
        moves += 1
        following = []
        for state in level:
            for kept in collections(list(state.terms)):
                result = sum_of(kept)
                form = step_form(result)
                if form not in seen and len(result.terms) >= 2:
                    seen.add(form)
                    following.append(result)
                    found.append((moves, result))
        level = following
    return found[:most]


def branches_start(item: Term, chosen: Sum, second: Step, limit: int) -> tuple:
    """A pair: the full distribution of the chosen sum of the term with no shared moves (or None), and the work. The
    first is a tuple: the count, the term of the other factors and the sign, the terms of the sum, the goals of the
    branches, the sums of like monomials between the branches, and the sum of the counts of the branches. The goals
    come from the first assignment of the second part (assignments) with a route found for each branch."""
    work = 0
    rest = without(list(item.factors), chosen)
    parts = list(chosen.terms)
    branches = [list(sum_of([term(item.sign * part.sign, list(part.factors) + rest)]).terms) for part in parts]
    owners = [j for j, branch in enumerate(branches) for _ in branch]
    first = Step(Sum(tuple(found for branch in branches for found in branch)))
    for tried, (groups, collected) in enumerate(assignments(first, second)):
        if tried >= SPLIT_ASSIGNMENTS or work > limit:
            break
        work += 1
        targets = [[] for _ in parts]
        for owner, group in zip(owners, groups):
            targets[owner].extend(group)
        if not all(targets):
            continue
        goals = [Step(Sum(tuple(target))) for target in targets]
        state = term(item.sign, rest)
        value, used = branch_total(state, parts, goals, limit)
        work += used
        if value is None:
            continue
        return (1 + collected + value, state, parts, goals, collected, value), work
    return None, work


def shared_count(state: Term, parts: list, goals: list, value: int, limit: int) -> tuple:
    """A pair: the lowest count of the shared moves and of the branches after them, and the work. A shared move is a
    move on the term of the other factors (state) before the full distribution: one move in place of one move in each
    branch. The search takes the first move that each goal allows (reachable) and that lowers the sum of the counts of
    the branches (branch_total with the limit MIN_COUNT_WORK). With no such move, it takes the first move that keeps
    this sum, at most 3 times in a row. value: the sum of the counts with no shared move. The search stops after limit
    work."""
    work, shared, best, level = 0, 0, value, 0
    while work <= limit and level < 3:
        neutral = None
        for result in rest_moves(state):
            following = result[0] if len(result) == 1 else term(1, [sum_of(result)])
            allowed = True
            for part, goal in zip(parts, goals):
                work += REACHABLE_WORK
                branch = sum_of([term(following.sign * part.sign, list(part.factors) + list(following.factors))])
                if not reachable(Step(branch), goal):
                    allowed = False
                    break
            if not allowed:
                continue
            found, used = branch_total(following, parts, goals, MIN_COUNT_WORK)
            work += used
            if found is not None and 1 + found < value:
                neutral = None
                state, shared, value, level = following, shared + 1, found, 0
                break
            if found is not None and 1 + found == value and neutral is None:
                neutral = (following, found)
            if work > limit:
                break
        else:
            if neutral is None:
                break
            state, value = neutral
            shared, level = shared + 1, level + 1
        best = min(best, shared + value)
    return best, work


def removed_factors(item: Term, factors: list) -> list | None:
    """The factors of the term without one factor of each form of the given factors (factor_form), or None when the
    term does not hold them."""
    kept = list(item.factors)
    for factor in factors:
        form = factor_form(factor)
        position = next((k for k, f in enumerate(kept) if factor_form(f) == form), None)
        if position is None:
            return None
        del kept[position]
    return kept


def staged_count(item: Term, chosen: Sum, second: Step, limit: int) -> tuple:
    """A pair: the count of a route of 2 stages (or None), and the work. First the chosen sum goes over the factors that
    some terms of the second part do not hold (part_count to the middle term). Then it goes over the factors that each
    term holds and over the sign: its terms go into the enclosing sum (one move). Thus the moves in the sum before
    the second stage see the sign of the term. The result of the second stage must have the form of the second
    part."""
    rest = without(list(item.factors), chosen)
    targets = second.expression.terms
    common = []
    for factor in rest:
        trial = common + [factor]
        if all(removed_factors(target, trial) is not None for target in targets):
            common = trial
    if len(common) == len(rest):
        return None, 0
    if item.sign == 1 and not common:
        return None, 0
    inner_sum = sum_of([term(item.sign * target.sign, removed_factors(target, common)) for target in targets])
    final = sum_of([term(item.sign * part.sign, list(part.factors) + common) for part in inner_sum.terms])
    if len(inner_sum.terms) < 2 or step_form(final) != second.form:
        return None, 0
    middle = term(item.sign, [inner_sum] + common)
    found, work = part_count(*core_parts(Step(Sum((item,))), Step(Sum((middle,)))), limit)
    if found is None or not found[1]:
        return None, work
    return found[0] + 1, work


def unpacked(packed: int) -> tuple:
    """The exponents of x, y and z of a packed integer of exponents (form_profile)."""
    return tuple(packed >> (PACKED_BITS * position) & PACKED_MASK for position in range(len(VARIABLES)))


def is_merged_monomial(item: Term) -> bool:
    """A monomial with at most one number and one power of each variable: a sum of like monomials can give it."""
    if not is_monomial(item):
        return False
    kinds = [factor.variable if isinstance(factor, Power) else "number" for factor in item.factors]
    return len(kinds) == len(set(kinds))


def assignments(first: Step, second: Step):
    """Each assignment of the terms of the second part to the terms of the first part, as (the terms of the second
    part for each term of the first part, the sums of like monomials between them). A term that is not a merged
    monomial comes from one term, with raw products that allow it (profiles_allow, and sums_divide for simple sums).
    A merged monomial takes one part from each term of the first part with monomials of its exponents that are left.
    A sum_partition() of these parts gives the merged monomials of these exponents. The polynomials of the terms of the
    first part and of their terms of the second part are equal. The search:
    - The terms of the second part that a term of the first part gets must have raw products that this term allows,
      also all together (profiles_allow).
    - A monomial goes first to a term of the first part with a raw product of the same coefficient and exponents
      (form_coefficients): a monomial that is not merged often comes from one raw product.
    - First the assignments with no other leftover parts than those of the merged monomials (strict), then the
      assignments where leftover parts add to 0 and go away. A term of the first part can give several parts of one
      exponents: each part is a group of its raw coefficients (raw_options), and its group of the second part keeps
      each part.
    - A term 0 of the second part is a sum of like monomials with the sum 0: a merged monomial 0 of the exponents of 2
      leftover parts or more.
    At most ASSIGNMENT_TRIES tries."""
    zeros = sum(form == ZERO_FORM for form in second.term_forms)
    sources = [raw_profile((form,)) for form in first.term_forms]
    residual = [dict(form_polynomial((form,))) for form in first.term_forms]
    available = [Counter((exponents, coefficient) for exponents, coefficients in form_coefficients((form,))
                         for coefficient in coefficients) for form in first.term_forms]
    fixed, merged = [], {}
    for item, form in zip(second.expression.terms, second.term_forms):
        if form == ZERO_FORM:
            continue
        if is_merged_monomial(item):
            coefficient, exponents = monomial(item.sign, item.factors)
            merged.setdefault(exponents, []).append(coefficient)
            continue
        own, key = raw_profile((form,)), None
        if not sums(item) and not is_zero(item):
            coefficient, exponents = monomial(item.sign, item.factors)
            key = sum(PACKED[variable] * exponent for variable, exponent in zip(VARIABLES, exponents)), coefficient
        found = [k for k, profile in enumerate(sources) if profiles_allow(profile, own) and (
            not is_simple(first.expression.terms[k]) or sums_divide(first.expression.terms[k], item))]
        if not found:
            return
        fixed.append((item, dict(form_polynomial((form,))), found, key, form))
    fixed.sort(key=lambda entry: len(entry[2]))
    chosen, tries, held = [None] * len(fixed), [0], [[] for _ in sources]
    used = [Counter() for _ in sources]
    raw_values = [{} for _ in sources]
    for source, counter in enumerate(available):
        for (packed, coefficient), number in counter.items():
            raw_values[source].setdefault(unpacked(packed), []).extend([coefficient] * number)

    @functools.lru_cache(maxsize=None)
    def raw_options(source: int, key: tuple, value: int) -> tuple:
        values, found = sorted(raw_values[source].get(key, []))[:SPLIT_VALUES], [(value,)]
        for number in range(2, len(values) + 1):
            for chosen_values in sorted(set(itertools.combinations(values, number))):
                if sum(chosen_values) == value:
                    found.append(chosen_values)
                    if len(found) >= SPLIT_CHOICES:
                        return tuple(found)
        return tuple(found)

    def add(poly: dict, other: dict, sign: int) -> None:
        for key, part in other.items():
            total = poly.get(key, 0) + sign * part
            if total:
                poly[key] = total
            else:
                poly.pop(key, None)

    def collections(parts: dict, strict: bool) -> tuple | None:
        keys = set(parts) | set(merged)
        if not zeros:
            return keys_collections(keys, parts, (), strict)
        options = [key for key in keys if max(map(len, parts.get(key, [()]))) >= 2]
        for chosen_keys in itertools.combinations(sorted(options), zeros):
            found = keys_collections(keys, parts, chosen_keys, strict)
            if found is not None:
                return found
        return None

    def keys_collections(keys: set, parts: dict, zero_keys: tuple, strict: bool) -> tuple | None:
        count, chosen_parts = 0, {}
        for key in keys:
            goals = merged.get(key, []) + [0] * zero_keys.count(key)
            for values in parts.get(key, [()]):
                if strict and values and not goals:
                    continue
                if len(values) >= len(goals) and sum_partition(list(values), goals):
                    count += len(values) - len(goals)
                    chosen_parts[key] = values
                    break
            else:
                return None
        return count, chosen_parts

    def leaf(strict: bool) -> tuple | None:
        collected = {}
        for source, poly in enumerate(residual):
            for key, part in poly.items():
                collected.setdefault(key, []).append((source, part))
        parts = {key: [tuple(part for _, part in pairs)] for key, pairs in collected.items()}
        found = collections(parts, strict)
        if found is not None:
            return found[0], [[monomial_term(c, e) for e, c in sorted(poly.items())] for poly in residual]
        choices = {key: {sum(choice, ()): choice for choice in itertools.islice(itertools.product(
            *[raw_options(source, key, part) for source, part in pairs]), SPLIT_CHOICES)}
            for key, pairs in collected.items()}
        found = collections({key: list(options) for key, options in choices.items()}, strict)
        if found is None:
            return None
        left = [[] for _ in residual]
        for key, pairs in collected.items():
            for (source, _), option in zip(pairs, choices[key][found[1][key]]):
                left[source].extend(monomial_term(value, key) for value in option)
        return found[0], left

    def walk(position: int, strict: bool):
        tries[0] += 1
        if tries[0] > ASSIGNMENT_TRIES:
            return
        if position == len(fixed):
            found = leaf(strict)
            if found is not None and (strict or leaf(True) is None):
                groups = [[] for _ in residual]
                for (item, _, _, _, _), source in zip(fixed, chosen):
                    groups[source].append(item)
                for source, monomials in enumerate(found[1]):
                    groups[source].extend(monomials)
                yield groups, found[0]
            return
        item, own, found, key, form = fixed[position]
        if key is not None:
            found = sorted(found, key=lambda source: used[source][key] >= available[source][key])
        for source in found:
            held[source].append(form)
            if key is not None:
                used[source][key] += 1
            if profiles_allow(sources[source], raw_profile(tuple(sorted(held[source])))):
                add(residual[source], own, -1)
                chosen[position] = source
                yield from walk(position + 1, strict)
                add(residual[source], own, 1)
            if key is not None:
                used[source][key] -= 1
            held[source].pop()

    yield from walk(0, True)
    yield from walk(0, False)


def greedy_count(first: Step, second: Step, limit: int) -> tuple:
    """A pair: the moves of a route of a greedy search (or None), and the work. The search takes the result of a move
    that reachable() keeps, in the order of the terms that it shares with the second part (more first), then of the work
    left in its terms (fewer sums and products of atoms to do first, term_work). After a dead end, it goes back. It
    works on the changed parts (core_parts) of each state. It stops after limit work."""
    works, work, seen = {}, 0, {first.form}

    def weight_of(step: Step) -> int:
        total = 0
        for item, form in zip(step.expression.terms, step.term_forms):
            found = works.get(form)
            if found is None:
                found = works[form] = term_work(item)
            total += found
        return total

    path = [(first, second, None)]
    while path:
        state, target, options = path[-1]
        if options is None:
            state, target = core_parts(state, target)
            if state.form == target.form:
                return len(path) - 1, work
            work += 1
            if one_move(state, target):
                return len(path), work
            goal, found = Counter(target.term_forms), []
            for index, step in enumerate(successors(state)):
                work += 1
                if step.form == target.form:
                    return len(path), work
                if step.form not in seen:
                    seen.add(step.form)
                    found.append(((-shared_terms(step, goal), weight_of(step), index), step))
            found.sort(key=lambda option: option[0])
            options = [step for _, step in reversed(found)]
            path[-1] = (state, target, options)
        if work > limit or len(path) > SOLVER_MOVES:
            return None, work
        while options:
            step = options.pop()
            work += REACHABLE_WORK
            if reachable(step, target):
                path.append((step, target, None))
                break
        else:
            path.pop()
    return None, work
