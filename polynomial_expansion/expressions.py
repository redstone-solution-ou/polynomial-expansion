"""The expressions of polynomial expansion: sums of signed products, their monomials and their text.

A Sum holds Terms. A Term is a sign and a product of factors: numbers (int), powers of a variable (Power) and sums
in parentheses (Sum). The atoms of a term are its numbers and its powers. The functions term() and sum_of() apply the
rules that are only notation:
- A factor 1 goes away. A sum of one term in a product gives its sign and its factors to the product.
- A term +(sum) in a sum gives its terms to the sum.
The order of the factors of a product and the order of the terms of a sum are also notation. Thus x*1, (x), x*3 and
+(x - 1) are equal to x, x, 3x and x - 1, with no step.

A monomial is a pair (coefficient, exponents), with the exponents of x, y and z.

value() gives the value of an expression at the point POINT, modulo the prime PRIME, or at a different point modulo a
different number. Two equal polynomials have the same value. Thus a different value shows a different polynomial, with
no expansion. The parser writes a power of a sum as the same sum object one time for each unit of the exponent. Thus
value() calculates the value of each sum object one time.

hashed_points(text) gives a prime of HASH_BITS bits and HASH_POINTS points below it, from a hash of the text. The fail
check of a reply (steps.false_equality) uses them above its exact limit: a crafted equality cannot know them.
"""
import dataclasses
import functools
import hashlib

VARIABLES = ("x", "y", "z")
INDEX = {variable: position for position, variable in enumerate(VARIABLES)}
PRIME = 2 ** 61 - 1
POINT = {"x": 1_234_567_891, "y": 987_654_323, "z": 555_555_557}
HASH_BITS = 128
HASH_POINTS = 2
PRIME_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71)
ZERO_FORM = (1, ((0, 0),))


@dataclasses.dataclass(frozen=True, slots=True)
class Power:
    """A variable to a positive integer power, for example x^2."""

    variable: str
    exponent: int


@dataclasses.dataclass(frozen=True, slots=True)
class Term:
    """A sign (1 or -1) and a product of factors: numbers, powers and sums."""

    sign: int
    factors: tuple


@dataclasses.dataclass(frozen=True, slots=True)
class Sum:
    """A sum of terms. A sum with no term is 0."""

    terms: tuple


def term(sign: int, factors) -> Term:
    """A term with the notation rules: no factor 1, and a sum of one term gives its factors to the product."""
    flat = []
    for factor in factors:
        if isinstance(factor, Sum) and len(factor.terms) <= 1:
            inner = factor.terms[0] if factor.terms else Term(1, (0,))
            sign *= inner.sign
            flat.extend(inner.factors)
        elif not (isinstance(factor, int) and factor == 1):
            flat.append(factor)
    return Term(sign, tuple(flat))


def sum_of(terms) -> Sum:
    """A sum with the notation rule: a term +(sum) gives its terms to the sum."""
    flat = []
    for item in terms:
        if item.sign == 1 and len(item.factors) == 1 and isinstance(item.factors[0], Sum):
            flat.extend(item.factors[0].terms)
        else:
            flat.append(item)
    return Sum(tuple(flat))


def atoms(item: Term) -> list:
    """The numbers and the powers of a term."""
    return [factor for factor in item.factors if not isinstance(factor, Sum)]


def sums(item: Term) -> list:
    """The sums in parentheses of a term."""
    return [factor for factor in item.factors if isinstance(factor, Sum)]


def is_zero(item: Term) -> bool:
    """A term with the factor 0. A Power or a Sum is never equal to 0."""
    return 0 in item.factors


def merge_count(factors) -> int:
    """The steps that merge the atoms of a product: one for each product of 2 numbers or of 2 powers of a variable."""
    counts = {}
    for factor in factors:
        if not isinstance(factor, Sum):
            kind = factor.variable if isinstance(factor, Power) else "number"
            counts[kind] = counts.get(kind, 0) + 1
    return sum(count - 1 for count in counts.values())


def monomial(sign: int, factors) -> tuple[int, tuple[int, int, int]]:
    """The monomial of the atoms of a product: (coefficient, exponents of x, y and z)."""
    coefficient, exponents = sign, [0, 0, 0]
    for factor in factors:
        if isinstance(factor, Power):
            exponents[INDEX[factor.variable]] += factor.exponent
        elif not isinstance(factor, Sum):
            coefficient *= factor
    return coefficient, tuple(exponents)


def monomial_term(coefficient: int, exponents) -> Term:
    """The term of a monomial. Its sign carries the sign of the coefficient, and a coefficient 1 is not a factor."""
    powers = tuple(Power(variable, exponent) for variable, exponent in zip(VARIABLES, exponents) if exponent)
    number = () if abs(coefficient) == 1 else (abs(coefficient),)
    return Term(-1 if coefficient < 0 else 1, number + powers)


def atoms_text(factors) -> str:
    """The atoms of a product: the numbers first, then the powers of x, y and z. A * separates 2 numbers and 2
    powers of one variable, for example 3*8x and 3x*x."""
    numbers = "*".join(str(f) for f in factors if isinstance(f, int))
    powers = "".join("*".join(f"{v}^{f.exponent}" if f.exponent > 1 else v for f in factors
                              if isinstance(f, Power) and f.variable == v) for v in VARIABLES)
    return numbers + powers


def term_text(item: Term) -> str:
    """The text of a term with no sign: its atoms, then its sums in parentheses, or 1 for no factor."""
    inner = "".join(f"({text(factor)})" for factor in sums(item))
    return atoms_text(atoms(item)) + inner or "1"


def text(expression: Sum) -> str:
    """The text of a sum, for example x^2(x - 8) - 3x*x + 3*8x. A sum with no term is 0."""
    parts = []
    for position, item in enumerate(expression.terms):
        sign = ("-" if item.sign < 0 else "") if position == 0 else (" - " if item.sign < 0 else " + ")
        parts.append(sign + term_text(item))
    return "".join(parts) or "0"


def polynomial_text(polynomial: dict) -> str:
    """The text of a polynomial {exponents: coefficient}: the terms by decreasing degree, then by x, y and z."""
    ordered = sorted(polynomial.items(), key=lambda pair: (-sum(pair[0]), tuple(-e for e in pair[0])))
    return text(Sum(tuple(monomial_term(coefficient, exponents) for exponents, coefficient in ordered)))


def canonical(expression: Sum) -> tuple:
    """The expression with the terms of each sum and the factors of each product in a sorted order. Two expressions
    with the same canonical form differ only by the order of their terms and factors."""
    terms = ((item.sign, tuple(sorted(canonical_factor(f) for f in item.factors))) for item in expression.terms)
    return tuple(sorted(terms))


def canonical_factor(factor) -> tuple:
    """The sort key of a factor: numbers, then powers, then sums in their canonical form."""
    if isinstance(factor, Sum):
        return 2, canonical(factor)
    return (1, factor.variable, factor.exponent) if isinstance(factor, Power) else (0, factor)


def ordered_expression(expression: Sum, known: dict | None = None) -> Sum:
    """The expression with the terms of each sum and the factors of each term in the order of their forms (the form
    of moves.step_form: ZERO_FORM for each term with the factor 0). Two expressions with the same form give the same
    ordered expression, thus a search or a count on it is the same. A sum object that occurs many times gives one
    ordered object. known: the ordered sums and their forms by the id of the sum."""
    return ordered_form(expression, {} if known is None else known)[0]


def ordered_form(expression: Sum, known: dict) -> tuple:
    """The ordered expression (ordered_expression()) and its form."""
    found = known.get(id(expression))
    if found is not None:
        return found
    pairs = []
    for item in expression.terms:
        if 0 in item.factors:
            pairs.append((ZERO_FORM, item))
            continue
        factors = []
        for factor in item.factors:
            kind = type(factor)
            if kind is int:
                factors.append(((0, factor), factor))
            elif kind is Power:
                factors.append(((1, factor.variable, factor.exponent), factor))
            else:
                inner, form = ordered_form(factor, known)
                factors.append(((2, form), inner))
        factors.sort(key=lambda pair: pair[0])
        pairs.append(((item.sign, tuple(form for form, _ in factors)), Term(item.sign, tuple(f for _, f in factors))))
    pairs.sort(key=lambda pair: pair[0])
    found = known[id(expression)] = Sum(tuple(item for _, item in pairs)), tuple(form for form, _ in pairs)
    return found


def value(expression: Sum, point: dict = POINT, prime: int = PRIME) -> int:
    """The value of an expression at a point, modulo a prime: POINT and PRIME when they are not given."""
    return sum_value(expression, {}, point, prime)


def sum_value(expression: Sum, known: dict, point: dict = POINT, prime: int = PRIME) -> int:
    """The value of a sum at a point, modulo a prime. known holds the value of each sum object by its id: a sum object
    that occurs many times gets its value one time."""
    total = 0
    for item in expression.terms:
        product = item.sign
        for factor in item.factors:
            if isinstance(factor, Power):
                product = product * pow(point[factor.variable], factor.exponent, prime) % prime
            elif isinstance(factor, Sum):
                if id(factor) not in known:
                    known[id(factor)] = sum_value(factor, known, point, prime)
                product = product * known[id(factor)] % prime
            else:
                product = product * factor % prime
        total += product
    return total % prime


def is_prime(number: int) -> bool:
    """The Miller-Rabin test with the bases PRIME_BASES. With these bases, the test is exact below 3.3 * 10^24."""
    if number < 2:
        return False
    for base in PRIME_BASES:
        if number % base == 0:
            return number == base
    odd, twos = number - 1, 0
    while odd % 2 == 0:
        odd, twos = odd // 2, twos + 1
    for base in PRIME_BASES:
        found = pow(base, odd, number)
        if found in (1, number - 1):
            continue
        for _ in range(twos - 1):
            found = found * found % number
            if found == number - 1:
                break
        else:
            return False
    return True


@functools.lru_cache(maxsize=8)
def hashed_points(text: str) -> tuple[int, tuple]:
    """A prime of HASH_BITS bits and HASH_POINTS points below it (dicts of x, y and z), from the SHAKE-256 hash of the
    text: the first prime above a number of the hash."""
    size = HASH_BITS // 8
    digest = hashlib.shake_256(text.encode()).digest(size * (1 + len(VARIABLES) * HASH_POINTS))
    numbers = [int.from_bytes(digest[start:start + size], "big") for start in range(0, len(digest), size)]
    prime = numbers[0] >> 2 | 1 << (HASH_BITS - 1) | 1
    while not is_prime(prime):
        prime += 2
    points = tuple(dict(zip(VARIABLES, (number % prime for number in numbers[start:start + len(VARIABLES)])))
                   for start in range(1, len(numbers), len(VARIABLES)))
    return prime, points


def polynomial_value(polynomial: dict) -> int:
    """The value of a polynomial {exponents: coefficient} at POINT, modulo PRIME."""
    total = 0
    for exponents, coefficient in polynomial.items():
        for variable, exponent in zip(VARIABLES, exponents):
            coefficient = coefficient * pow(POINT[variable], exponent, PRIME) % PRIME
        total += coefficient
    return total % PRIME
