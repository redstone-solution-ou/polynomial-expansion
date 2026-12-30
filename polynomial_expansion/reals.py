"""The exact check of an equality between 2 parts with roots or absolute values, for the fail check of a reply
(steps.false_equality).

A part with a root (√, ∛, ∜, \\sqrt, \\sqrt[k]), with a rational exponent (x^(1/2), x^{-2/3}, x^0.5, x^-1) or with
an absolute value (|x|, \\lvert x \\rvert, \\left| x \\right|) has no value modulo a prime. Thus the check takes the
values of the 2 parts at real points, as intervals of decimal numbers with outward rounding (decimal.Decimal). Each
variable of the 2 parts has 3 values from the hash of the steps: one from 1 to 2, one from 100 to 1000 and one from
0.01 to 0.1, each one with the 2 signs. A point is one choice for each variable. At a point:
- When the interval of the difference of the 2 parts does not hold 0, the 2 parts are not equal.
- When this interval holds 0 and is narrower than the separation bound, the difference is 0. A difference that is
  not 0 is at least the bound 1 / (u^(D - 1) * l) (Burnikel, Fleischer, Mehlhorn and Schirra, 2000). u and l come
  from the numbers and the operations of the 2 parts, and D is the product of the indices of their different roots.
- An even root of a negative number, or a divisor 0, gives no check at the point. A value above the range of the
  decimal numbers (an Overflow, for example 2^(10^5000)) gives no check, and a value below it is in an interval from 0.
- Else the check takes more digits: REAL_DIGITS, then 4 times more, up to MAX_REAL_DIGITS. After that, the point gives
  no check.
The equality is false when one point shows it. Thus a true equality never fails, and a false equality passes only when
its 2 parts are equal at each point with a check. For example, √(x^2) = x is false, because √(x^2) = |x|: the point
with x < 0 shows it, and |x| = x is false for the same reason. ||x| - 1| = |x| - 1 is true for |x| of 1 or more: the
points with |x| < 1 show that it is false. A false equality with a small difference, for example
√(x^2 + 1/10^100) = x, gets more digits. The numbers can have any number of digits: the decimal numbers come from the
ints with no text (number_value).

The read has the grammar of parser.part_value, with 3 more rules. A root applies to the factor after it (a number, a
variable or a group), with no exponent: thus a root of a factor with an exponent (√x^2, √(x)^2) is not read, because
it has 2 readings. The braces of \\sqrt{a} and \\sqrt[k]{a} hold the number a of the root, as in LaTeX: thus an
exponent after them applies to the root, and \\sqrt{4}^2 is (√4)^2 = 4. An exponent is a number, a minus sign and a
number after ^ (x^-1 is x^{-1}), a group that holds a fraction of 2 numbers with a sign, or a decimal number. After **,
a minus sign is not an exponent: ** is also the bold mark of markdown, in **x^2 - 5x** - 36.

An absolute value is the value or its negation, by its sign at the point: it keeps the u and the l of the value.
\\lvert, \\left| and \\bigl| open an absolute value, and \\rvert, \\right| and \\bigr| close it. A sign | (also \\vert
and \\big|) can open or close it. Such a sign that opens a product after such a sign that closed an absolute value
shows 2 readings (real_value): the part is not read. The work of the real check of one reply has the limit
REAL_WORK: after it, a part with a root or an absolute value gets no check. Thus the time of the score of a reply
stays below 1 s.
"""
import decimal
import functools
import hashlib
import itertools
import math
from fractions import Fraction

from .parser import (ABS, CLOSE, DECIMAL, DIVIDE, MINUS, NUMBER, OPEN, PLUS, POWER, ROOT, ROOT_GROUP, SUPERSCRIPT,
                     TIMES, VARIABLE, ParseError, exponent_at, fraction_tokens)

REAL_DIGITS = 50
MAX_REAL_DIGITS = 3200
REAL_WORK = 50_000
ROOT_WORK = 60
LOG2_10 = math.log2(10)
SMALL_DIGITS, LARGE_DIGITS, TINY_DIGITS = 6, 3, 7
NO_VALUE = -math.inf
START, FACTOR, RAISE, AFTER = "start", "factor", "raise", "after"
FACTOR_KINDS = (VARIABLE, OPEN, NUMBER, DECIMAL, ROOT, ABS)


class Undefined(ValueError):
    """The part has no real value at the point: an even root of a negative number, a divisor 0, or a value too
    large for the decimal numbers."""


class Unsure(ValueError):
    """The digits do not show the sign of a value, or whether it is 0. digits: the digits that the check needs, or
    math.inf when no digits are enough."""

    def __init__(self, message: str, digits: int):
        super().__init__(message)
        self.digits = digits


class Budget:
    """The work that the real check of one reply may still do (REAL_WORK): for each read of the 2 parts at a point,
    their tokens and ROOT_WORK for each root of an index other than 2 (slow_roots), times (digits / REAL_DIGITS)^2.
    known keeps the result of each pair: a line that occurs again takes no work."""

    __slots__ = ("work", "known")

    def __init__(self, work: int = REAL_WORK):
        self.work, self.known = work, {}


def log_sum(first: float, second: float) -> float:
    """An upper bound of log2(2^first + 2^second)."""
    if first == NO_VALUE or second == NO_VALUE:
        return max(first, second)
    high, low = max(first, second), min(first, second)
    return high + math.log2(1 + 2 ** (low - high)) + 1e-9


def scaled(bits: float, exponent: int) -> float:
    """The log2 bound of a power: the bound of the value times the exponent. A bound too large for a float is
    infinite, and the bound of 0 (NO_VALUE) and a bound 0 stay."""
    if bits == NO_VALUE or bits == 0.0:
        return bits
    return bits * exponent if exponent.bit_length() < 1000 else math.inf


def exact(text: str, bits: float, scale_bits: float) -> tuple:
    """The interval of an exact decimal number, with log2 of its u and l."""
    value = decimal.Decimal(text)
    return value, value, bits, scale_bits


ONE = exact("1", 0.0, 0.0)
ZERO = exact("0", NO_VALUE, 0.0)
EXACT = decimal.Context(prec=decimal.MAX_PREC, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN)


@functools.lru_cache(maxsize=64)
def contexts(digits: int) -> tuple:
    """The decimal contexts of a precision: rounding down, rounding up, and rounding to the nearest with 10 more digits.
    A value too large, or an invalid operation, raises an error."""
    options = {"prec": digits, "Emax": decimal.MAX_EMAX, "Emin": decimal.MIN_EMIN,
               "traps": [decimal.Overflow, decimal.InvalidOperation, decimal.DivisionByZero]}
    return (decimal.Context(rounding=decimal.ROUND_FLOOR, **options),
            decimal.Context(rounding=decimal.ROUND_CEILING, **options),
            decimal.Context(rounding=decimal.ROUND_HALF_EVEN, **{**options, "prec": digits + 10}))


class Reader:
    """The interval arithmetic of the real check at one precision. A value is (low, high, log2 u, log2 l). roots keeps
    the different roots of the 2 parts (index and tokens), and degree the product of their indices (D)."""

    def __init__(self, digits: int):
        self.floor, self.ceiling, self.near = contexts(digits)
        self.digits, self.roots, self.degree = digits, set(), 1

    def add(self, first: tuple, second: tuple) -> tuple:
        return (self.floor.add(first[0], second[0]), self.ceiling.add(first[1], second[1]),
                log_sum(first[2] + second[3], second[2] + first[3]), first[3] + second[3])

    def negate(self, value: tuple) -> tuple:
        return self.floor.minus(value[1]), self.ceiling.minus(value[0]), value[2], value[3]

    def bounds(self, first: tuple, second: tuple) -> tuple:
        """The bounds of the product of 2 intervals: the signs of their bounds select the 2 products of bounds, else the
        lowest and the highest of the 4 products."""
        (a, b), (c, d) = first[:2], second[:2]
        floor, ceiling = self.floor.multiply, self.ceiling.multiply
        if a >= 0 and c >= 0:
            return floor(a, c), ceiling(b, d)
        if b <= 0 and d <= 0:
            return floor(b, d), ceiling(a, c)
        if a >= 0 and d <= 0:
            return floor(b, c), ceiling(a, d)
        if b <= 0 and c >= 0:
            return floor(a, d), ceiling(b, c)
        pairs = ((a, c), (a, d), (b, c), (b, d))
        return min(floor(*pair) for pair in pairs), max(ceiling(*pair) for pair in pairs)

    def multiply(self, first: tuple, second: tuple) -> tuple:
        """The product of 2 intervals (bounds)."""
        if first is ONE:
            return second
        return self.bounds(first, second) + (first[2] + second[2], first[3] + second[3])

    def is_zero(self, value: tuple) -> bool:
        """True when the value is 0: its interval holds 0 and is narrower than the separation bound. Raise Unsure when
        the interval holds 0 and is not narrower, with the digits that make it narrower. With a bound of 10^15 bits or
        more, or a bound that is not a number (NaN, for example from 2 infinite bounds), no digits show that the value
        is 0: the digits are math.inf."""
        if value[0] > 0 or value[1] < 0:
            return False
        width = self.ceiling.subtract(value[1], value[0])
        bits = max(value[2], 0.0) * (self.degree - 1) + value[3] + 1
        if width == 0 or (width.adjusted() + 1) * LOG2_10 < -bits:
            return True
        raise Unsure("the digits do not show whether the value is 0",
                     self.digits + width.adjusted() + 1 + math.ceil(bits / LOG2_10) + 10 if bits < 1e15 else math.inf)

    def absolute(self, value: tuple) -> tuple:
        """The absolute value: the value or its negation, by its sign. It has the u and the l of the value. When the
        interval holds 0, the value is 0, or the digits do not show its sign (is_zero raises Unsure)."""
        if value[0] >= 0:
            return value
        if value[1] <= 0:
            return self.negate(value)
        self.is_zero(value)
        return ZERO[0], ZERO[1], NO_VALUE, value[3]

    def inverse(self, value: tuple) -> tuple:
        if self.is_zero(value):
            raise Undefined("a divisor 0")
        return self.floor.divide(1, value[1]), self.ceiling.divide(1, value[0]), value[3], value[2]

    def power(self, value: tuple, exponent: int) -> tuple:
        """The value to a power of 0 or more, by products of intervals: the squares of the value, and the product of
        the squares of the bits 1 of the exponent. A square that is equal to the square before it stops the squares:
        the next squares are equal to it, and the next products stop when they change nothing. Thus an exponent of
        5,000 digits takes few products: after about 60 squares, a value of 2 or more is too large for the decimal
        numbers (an Overflow), and the squares of a value below 1 stop at 0. Its log2 u and l are the exponent times
        those of the value (scaled)."""
        if exponent == 0:
            return ONE
        found, square, left = None, value[:2], exponent
        while True:
            if left & 1:
                found = square if found is None else self.bounds(found, square)
            left >>= 1
            if not left:
                break
            squared = self.bounds(square, square)
            if squared == square:
                for _ in range(bin(left).count("1")):
                    product = square if found is None else self.bounds(found, square)
                    if product == found:
                        break
                    found = product
                break
            square = squared
        return found + (scaled(value[2], exponent), scaled(value[3], exponent))

    def root_bounds(self, number: decimal.Decimal, index: int) -> tuple:
        """An interval of the root of a number of 0 or more: a value near it with 10 more digits, and the bounds 1 unit
        of the last digit below and above it. The square root of decimal is correctly rounded. For an other root, a
        check of the 2 bounds by powers of intervals. The value near the root comes from the number with 10 more digits
        than the check: the power of decimal takes 1.4 s for a number of 8,900 digits. This rounding changes the root by
        far less than 1 unit of the last digit."""
        if number == 0:
            return number, number
        rounded = self.near.plus(number)
        near = self.near.sqrt(rounded) if index == 2 else self.near.power(rounded, self.near.divide(1, index))
        step = decimal.Decimal(1).scaleb(2 - self.digits)
        low = self.floor.multiply(near, self.floor.subtract(1, step))
        high = self.ceiling.multiply(near, self.ceiling.add(1, step))
        if index > 2 and (self.power((low, low, 0.0, 0.0), index)[1] > number
                          or self.power((high, high, 0.0, 0.0), index)[0] < number):
            raise Unsure("the digits do not show the root", 2 * self.digits)
        return low, high

    def root(self, value: tuple, index: int, key: tuple) -> tuple:
        """The root of the index of a value. An even root of a negative value raises Undefined."""
        if index < 1:
            raise ParseError("a root of the index 0")
        if (index, key) not in self.roots:
            self.roots.add((index, key))
            self.degree *= index
        if index == 1:
            return value
        bits = (value[2] + (index - 1) * value[3]) / index, value[3]
        if index % 2 == 0 and value[1] < 0:
            raise Undefined("an even root of a negative number")
        if index % 2 == 0 and value[0] < 0:
            if self.is_zero(value):
                return ZERO[0], ZERO[1], NO_VALUE, value[3]
            raise Unsure("the digits do not show the sign of the number of a root", 2 * self.digits)
        if value[0] >= 0 and value[0] == value[1]:
            low, high = self.root_bounds(value[0], index)
        elif value[0] >= 0:
            low, high = self.root_bounds(value[0], index)[0], self.root_bounds(value[1], index)[1]
        else:
            low = self.floor.minus(self.root_bounds(self.ceiling.minus(value[0]), index)[1])
            high = (self.root_bounds(value[1], index)[1] if value[1] >= 0
                    else self.ceiling.minus(self.root_bounds(self.floor.minus(value[1]), index)[0]))
        return (low, high) + bits

    def rational_power(self, value: tuple, exponent: int | Fraction, key: tuple) -> tuple:
        """The value to a rational exponent p / q: the root q, then the power |p|, then the inverse when p < 0."""
        if exponent == 1:
            return value
        found = self.root(value, exponent.denominator, key) if exponent.denominator > 1 else value
        found = self.power(found, abs(exponent.numerator))
        return self.inverse(found) if exponent < 0 else found

    def compare(self, first: tuple, second: tuple) -> bool:
        """True when the 2 values are not equal, False when they are equal. Raise Unsure when the digits do not show
        it."""
        difference = self.add(first, self.negate(second))
        return not self.is_zero(difference)


def number_value(number: int) -> tuple:
    """The exact interval of an integer. The decimal number comes from the int with no text: Python refuses a
    conversion between int and str of more than 4,300 digits."""
    value = decimal.Decimal(number)
    return value, value, float(abs(number).bit_length()) if number else NO_VALUE, 0.0


def decimal_value(digits: int, scale: int) -> tuple:
    """The exact interval of the digits divided by 10^scale, with no text (number_value). EXACT keeps each digit."""
    value = decimal.Decimal(digits).scaleb(-scale, EXACT)
    return value, value, float(digits.bit_length()) if digits else NO_VALUE, scale * LOG2_10 + 1e-9


def group_end(kinds: list, position: int) -> int:
    """The position after the group that opens at the position."""
    depth = 0
    while True:
        if kinds[position] == OPEN:
            depth += 1
        elif kinds[position] == CLOSE:
            depth -= 1
            if depth == 0:
                return position + 1
        elif kinds[position] is None:
            raise ParseError("a parenthesis is not closed")
        position += 1


def number_of(token: tuple) -> Fraction:
    if token[0] == NUMBER:
        return Fraction(token[1])
    if token[0] == DECIMAL:
        return Fraction(token[1][0], 10 ** token[1][1])
    raise ParseError("the exponent is not a number")


def real_exponent(tokens, kinds: list, position: int) -> tuple[int | Fraction, int]:
    """The exponent of a factor at the position (1 when there is none) and the position after it: a superscript, a
    number, a decimal number, a minus sign and a number after ^ (x^-1 is x^{-1}), or a group that holds a number or a
    fraction of 2 numbers, with signs. ** and a minus sign are not an exponent: ** is also the bold mark of markdown, in
    **x^2 - 5x** - 36. Raise ParseError for an other exponent and for a power of a power."""
    if kinds[position] != POWER or kinds[position + 1] not in (OPEN, DECIMAL, MINUS) or (
            kinds[position + 1] == MINUS and tokens[position][1] != "^"):
        return exponent_at(tokens, kinds, position)
    if kinds[position + 1] == DECIMAL:
        exponent, position = number_of(tokens[position + 1]), position + 2
    elif kinds[position + 1] == MINUS:
        if kinds[position + 2] != NUMBER:
            raise ParseError("the exponent is not a number")
        exponent, position = -tokens[position + 2][1], position + 3
    else:
        end = group_end(kinds, position + 1)
        inner = [token for token in tokens[position + 1:end] if token[0] not in (OPEN, CLOSE)]
        sign = 1
        while inner and inner[0][0] in (PLUS, MINUS):
            sign = -sign if inner[0][0] == MINUS else sign
            inner = inner[1:]
        if len(inner) == 1:
            exponent = sign * number_of(inner[0])
        elif len(inner) == 3 and inner[1][0] == DIVIDE and number_of(inner[2]) != 0:
            exponent = sign * number_of(inner[0]) / number_of(inner[2])
        else:
            raise ParseError("the exponent is not a number")
        position = end
    if kinds[position] in (POWER, SUPERSCRIPT):
        raise ParseError("a power of a power")
    return exponent, position


def real_value(tokens, point: dict, reader: Reader) -> tuple:
    """The interval of the value of the part at the point, by the grammar of parser.part_value, with roots, rational
    exponents and absolute values. The states: START reads the signs of a product, FACTOR its next factor and the roots
    before it, RAISE the exponent or the roots of a factor (a factor with a root has no exponent: the exponent stays,
    and the read stops with an error), AFTER the token after a factor. The group of a root in braces (parser.ROOT_GROUP,
    \\sqrt{a}) holds the number of the root: RAISE takes this root, then the exponent of the root. A stack keeps the
    sum, the product, the division, the roots, the start of the factor and the kind of the group (OPEN or ABS) around
    each open parenthesis and each open sign |. A sign | with the side OPEN (\\lvert, \\left|) always opens an absolute
    value, and one with the side CLOSE (\\rvert, \\right|) always closes the absolute value of the group that is open. A
    sign | with no side (|, \\vert, \\big|) opens an absolute value where a factor can start. After a factor, it closes
    the absolute value of the group that is open, else it opens a new one (a product). A sign | with no side that opens
    a product after a sign | with no side that closed an absolute value shows 2 readings, for example 2|x| + 3|y| =
    2|x*|+3|*y|: ParseError. A sign with a side has one reading: a second reading needs 2 signs | with no side that it
    reads in the other way."""
    kinds = [kind for kind, _ in tokens] + [None]
    position, stack, state, total, product, base = 0, [], START, ZERO, ONE, ONE
    dividing = divided = closed = False
    roots, begin = [], 0
    while True:
        if state is START:
            product, divided = ONE, False
            while kinds[position] == PLUS or kinds[position] == MINUS:
                product = reader.negate(product) if kinds[position] == MINUS else product
                position += 1
            state = FACTOR
        elif state is FACTOR:
            kind = kinds[position]
            if kind == ROOT:
                roots.append((tokens[position][1], position + 1))
                position += 1
                continue
            begin = position
            if kind == NUMBER:
                base, position, state = number_value(tokens[position][1]), position + 1, RAISE
            elif kind == VARIABLE:
                base, position, state = point[tokens[position][1]], position + 1, RAISE
            elif kind == DECIMAL:
                base, position, state = decimal_value(*tokens[position][1]), position + 1, RAISE
            elif kind == OPEN or (kind == ABS and tokens[position][1] != CLOSE):
                stack.append((total, product, dividing, roots, begin, kind))
                total, position, state, dividing, roots = ZERO, position + 1, START, False, []
            else:
                raise ParseError(f"no factor at {kind}")
        elif state is RAISE:
            if roots and tokens[begin] == ROOT_GROUP:
                index, start = roots.pop()
                base = reader.root(base, index, tuple(tokens[start:position]))
                begin -= 1
            if roots:
                for index, start in reversed(roots):
                    base = reader.root(base, index, tuple(tokens[start:position]))
                roots = []
            else:
                end = position
                exponent, position = real_exponent(tokens, kinds, position)
                base = reader.rational_power(base, exponent, tuple(tokens[begin:end]))
            factor = reader.inverse(base) if dividing else base
            product, divided, dividing, state = reader.multiply(product, factor), dividing, False, AFTER
        else:
            kind = kinds[position]
            side = tokens[position][1] if kind == ABS else None
            closes = kind == CLOSE or side == CLOSE or (kind == ABS and side is None and bool(stack)
                                                        and stack[-1][5] == ABS)
            if kind == TIMES or kind == DIVIDE:
                position += 1
                while kinds[position] == PLUS or kinds[position] == MINUS:
                    product = reader.negate(product) if kinds[position] == MINUS else product
                    position += 1
                dividing, state = kind == DIVIDE, FACTOR
            elif kind in FACTOR_KINDS and not closes:
                if (kind == NUMBER or kind == DECIMAL) and kinds[position - 1] != CLOSE:
                    raise ParseError("a number after a factor that is not in parentheses, with no product sign")
                if divided:
                    raise ParseError("a factor after a divisor with no product sign has 2 readings")
                if kind == ABS and side is None and closed:
                    raise ParseError("the signs | have 2 readings")
                state = FACTOR
            else:
                total = reader.add(total, product)
                if kind == PLUS or kind == MINUS:
                    state = START
                elif not stack:
                    if position != len(tokens):
                        raise ParseError("tokens after the expression")
                    return total
                elif not closes or (kind == CLOSE) != (stack[-1][5] == OPEN):
                    raise ParseError("a parenthesis is not closed")
                else:
                    base, closed = (reader.absolute(total), closed or side is None) if kind == ABS else (total, closed)
                    total, product, dividing, roots, begin, _ = stack.pop()
                    position, state = position + 1, RAISE


@functools.lru_cache(maxsize=8)
def real_points(steps: str, variables: tuple) -> tuple:
    """The points of the real check for the variables. From the SHAKE-256 hash of the steps, each variable gets a small
    value from 1 to 2 (SMALL_DIGITS decimal digits), a large value from 100 to 1000 (LARGE_DIGITS decimal digits) and a
    tiny value from 0.01 to 0.1 (TINY_DIGITS decimal digits). The points: the small values, then the large values, then
    the tiny values, each time with each choice of the signs of the variables. The tiny values show the equalities that
    are true only for |x| of 1 or more, for example ||x| - 1| = |x| - 1. They come from the bytes after those of the 2
    other values: the hash of a longer length starts with the bytes of a shorter one."""
    if not variables:
        return ({},)
    count = len(variables)
    digest = hashlib.shake_256(("real points\n" + steps).encode()).digest(24 * count)
    numbers = [int.from_bytes(digest[start:start + 8], "big") for start in range(0, len(digest), 8)]
    sizes = [(10 ** SMALL_DIGITS + numbers[2 * k] % 10 ** SMALL_DIGITS,
              10 ** (LARGE_DIGITS + 2) + numbers[2 * k + 1] % (9 * 10 ** (LARGE_DIGITS + 2)),
              10 ** (TINY_DIGITS - 2) + numbers[2 * count + k] % (9 * 10 ** (TINY_DIGITS - 2)))
             for k in range(count)]
    points = []
    for choice, digits in enumerate((SMALL_DIGITS, LARGE_DIGITS, TINY_DIGITS)):
        for signs in itertools.product(("", "-"), repeat=len(variables)):
            points.append({variable: exact(f"{sign}{size[choice]}E-{digits}", float(size[choice].bit_length()),
                                           digits * LOG2_10 + 1e-9)
                           for variable, sign, size in zip(variables, signs, sizes)})
    return tuple(points)


def real_differs(pair: tuple, steps: str, budget: Budget) -> bool:
    """True when the 2 parts of the pair are not equal at a real point (the module docstring). Raise ParseError when
    the grammar does not read a part. With no work left in the budget, False."""
    if pair not in budget.known:
        budget.known[pair] = pair_differs(tuple(fraction_tokens(part) for part in pair), steps, budget)
    return budget.known[pair]


def slow_roots(tokens) -> int:
    """The roots of an index other than 2 in the tokens of a part: the ROOT tokens and the exponents with a denominator
    above 2. The power of decimal gives them (Reader.root_bounds): one takes about 30 times the time of a token at 50
    digits, and 0.55 s at 3,210 digits. A square root takes the time of a token."""
    kinds = [kind for kind, _ in tokens] + [None]
    found = 0
    for position, (kind, value) in enumerate(tokens):
        if kind == ROOT and value != 2:
            found += 1
        elif kind == POWER:
            try:
                exponent = real_exponent(tokens, kinds, position)[0]
            except ParseError:
                continue
            found += isinstance(exponent, Fraction) and exponent.denominator > 2
    return found


def pair_differs(pair: tuple, steps: str, budget: Budget) -> bool:
    """real_differs() with no cache. The work of a read is the tokens of the 2 parts and ROOT_WORK for each root of an
    index other than 2 (slow_roots), times (digits / REAL_DIGITS)^2: thus such a root at 1,600 digits takes more than
    REAL_WORK, and gets no check."""
    variables = tuple(sorted({value for part in pair for kind, value in part if kind == VARIABLE}))
    size = len(pair[0]) + len(pair[1]) + ROOT_WORK * (slow_roots(pair[0]) + slow_roots(pair[1]))
    for point in real_points(steps, variables):
        digits = REAL_DIGITS
        while True:
            budget.work -= size * (digits * digits) // (REAL_DIGITS * REAL_DIGITS)
            if budget.work < 0:
                return False
            reader = Reader(digits)
            try:
                if reader.compare(real_value(pair[0], point, reader), real_value(pair[1], point, reader)):
                    return True
                break
            except Unsure as error:
                if digits >= MAX_REAL_DIGITS or error.digits > MAX_REAL_DIGITS:
                    break
                digits = min(MAX_REAL_DIGITS, max(error.digits, 2 * digits))
            except (Undefined, ArithmeticError):
                break
    return False
