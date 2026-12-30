"""Tests of the exact check of an equality with roots or absolute values (reals.py): the intervals with outward
rounding, the separation bound, the points with each sign of the variables, and the work limit of one reply."""
import decimal

import pytest

from polynomial_expansion import reals
from polynomial_expansion.parser import ParseError
from polynomial_expansion.steps import compared_pair


def pair_of(line: str) -> tuple:
    """The 2 parts that the "=" of the line compares, as in the fail check (steps.compared_pair)."""
    return compared_pair(*line.split("="))


def differs(line: str, budget: reals.Budget | None = None) -> bool:
    return reals.real_differs(pair_of(line), line, reals.Budget() if budget is None else budget)


@pytest.mark.parametrize("line, different", [
    ("√(x^2 + 1/10^100) = x", True), ("√(x^2 + 1/10^100) = √(x^2 + 1/10^100)", False),
    ("√(10^60 + 1) - 10^30 = 1/(√(10^60 + 1) + 10^30)", False), ("√(10^60 + 1) - 10^30 = 0", True),
    ("√(10^1000 + 1) = 10^500", True), ("(√2 + √3)^2 = 5 + 2√6", False), ("(√2 + √3)^2 = 5 + 2√6 + 1/10^200", True)])
def test_the_separation_bound_decides_a_difference_below_the_first_digits(line, different):
    """The 2 parts of each line are equal in their first 50 digits. More digits show a difference, or the separation
    bound shows that the difference is 0."""
    assert differs(line) == different


@pytest.mark.parametrize("line, different", [
    ("√(x^2) = x", True), ("√(x^2) = -x", True), ("√(x^2)*√(x^2) = x^2", False), ("√(x^2y^2) = xy", True),
    ("√(x^2z^2) = xz", True), ("√(x^2y^2z^2) = xyz", True), ("∛(x^3y^3) = xy", False), ("√(-x^2 - 1) = 2", False),
    ("x^(1/2)*x^(1/2) = x", False), ("x^(1/2)*x^(1/2) = -x", True)])
def test_each_variable_has_values_with_the_2_signs(line, different):
    """√(x^2) = |x|: the points with x < 0 show that √(x^2) = x is false. An even root of a negative number gives no
    check at its point: x^(1/2) has values only at the points with x > 0."""
    assert differs(line) == different


@pytest.mark.parametrize("line, different", [
    ("|x| = -1", True), ("|x| = x", True), ("|x| = -x", True), ("|x| = √(x^2)", False), ("|x|^2 = x^2", False),
    ("|x - 3| = |3 - x|", False), ("|x - 3| = 3 - x", True), ("|2x| = 2|x|", False), ("|-x| = |x|", False),
    ("||x| - 1| = 1 - |x|", True), ("\\lvert x \\rvert = \\left| x \\right|", False), ("|xy| = |x|*|y|", False),
    ("|xy| = xy", True), ("|√2 - 2| = 2 - √2", False), ("|√2 - 2| = √2 - 2", True), ("|x - x| = 0", False),
    ("√|x| * √|x| = |x|", False), ("|x|/|y| = |x/y|", False), ("\\big| x \\big| = x", True),
    ("\\lvert x \\rvert + 2\\lvert y \\rvert = -1", True), ("\\left| x \\right| + 2\\left| y \\right| = -1", True),
    ("\\bigl| x \\bigr| + 2\\bigl| y \\bigr| = -1", True), ("|x| + 2\\lvert y \\rvert = -1", True),
    ("\\lvert x \\rvert + 2|y| = -1", True), ("\\lvert x \\rvert + 2\\lvert y \\rvert = |x| + |2y|", False),
    ("\\lvert x \\rvert\\lvert y \\rvert = |xy|", False), ("\\lvert x - \\lvert y \\rvert \\rvert = |x - |y||", False),
    ("|x\\rvert = \\lvert x|", False)])
def test_an_absolute_value_is_the_value_or_its_negation_by_its_sign(line, different):
    """The sign of the value in the signs | decides, at each point. A value in the interval of 0 that is narrower than
    the separation bound is 0. Thus |x| = x is false: the points with x < 0 show it, as for √(x^2) = x. \\lvert and
    \\left| open an absolute value, and \\rvert and \\right| close it: they have one reading."""
    assert differs(line) == different


@pytest.mark.parametrize("line, different", [
    ("||x| - 1| = |x| - 1", True), ("|x^2 - 1| = x^2 - 1", True), ("|x^2 - x| = x^2 - x", True),
    ("||x| - 1/2| = |x| - 1/2", True), ("||x| - 1| = ||x| - 1|", False), ("|x^2 - 1| = |1 - x^2|", False),
    ("√((x^2 - 1)^2) = x^2 - 1", True), ("√((x^2 - 1)^2) = |x^2 - 1|", False)])
def test_the_points_have_values_below_1_from_1_to_2_and_from_100_to_1000(line, different):
    """||x| - 1| = |x| - 1 is true when |x| is 1 or more: only the points with |x| < 1 show that it is false."""
    assert differs(line) == different


def test_each_variable_has_3_values_of_different_sizes_with_the_2_signs():
    points = reals.real_points("steps", ("x", "y"))
    assert len(points) == 3 * 4
    for band, (low, high) in enumerate([(1, 2), (100, 1000), (decimal.Decimal("0.01"), decimal.Decimal("0.1"))]):
        values = [(point["x"][0], point["y"][0]) for point in points[4 * band:4 * band + 4]]
        assert all(low <= abs(value) < high for pair in values for value in pair)
        assert {(value[0] > 0, value[1] > 0) for value in values} == {(True, True), (True, False), (False, True),
                                                                       (False, False)}
    assert points == reals.real_points("steps", ("x", "y")) != reals.real_points("other steps", ("x", "y"))


BIG = "7" * 5000


@pytest.mark.parametrize("line, different", [
    (f"√{BIG} = 0", True), (f"\\sqrt{{{BIG}}} = 0", True), (f"√{BIG} = -√{BIG}", True), (f"√{BIG} = √{BIG}", False),
    (f"√2/{BIG} = 0", True), (f"\\frac{{√2}}{{{BIG}}} = 0", True), (f"0.{BIG}√2 = 0", True), (f".{BIG}√2 = 0", True),
    (f"|-{BIG}| = {BIG}", False), (f"|{BIG}| = -{BIG}", True), (f"|x|^{{{BIG}}} + 1 = 0", True),
    (f"√(x^2)*{BIG} = |x|*{BIG}", False), (f"√(x^2)*{BIG} = x*{BIG}", True),
    (f"0.{'1234567890' * 4}1 + √2 = {'1234567890' * 4}1/10^41 + √2", False),
    (f"0.{'1234567890' * 4}1 + √2 = {'1234567890' * 4}2/10^41 + √2", True)], ids=lambda value: str(value)[:30])
def test_a_number_of_more_than_4300_digits_gets_the_check_in_each_place(line, different):
    """Python refuses a conversion between int and str of more than 4,300 digits. The check takes the decimal number
    of an int with no text, and it keeps each digit of a decimal number. Thus √N = 0, with a number N of 5,000 digits,
    does not stop the score with a ValueError."""
    assert differs(line) == different


@pytest.mark.parametrize("line", [f"|x/3|^{{{BIG}}} = 0", f"|0.5|^{{{BIG}}} + |0.5|^{{{BIG}}} = 0",
                                  f"(√2)^{{{BIG}}} = 1", f"|x|^{{{BIG}}} - |x|^{{{BIG}}} = 0",
                                  f"|x|^{{{BIG}}} = |x|^{{{BIG}}}",
                                  f"\\sqrt[{BIG}]{{2}} = 0", f"x^{{1/{BIG}}} + |x| = 0", f"√(x^{{{BIG}}}) = 0",
                                  f"|x|^{{-{BIG}}} = 0", f"|0|^{{{BIG}}} = 0"], ids=lambda value: str(value)[:30])
def test_a_value_too_large_or_too_small_for_the_decimal_numbers_gives_no_check_and_no_error(line):
    """An exponent of 5,000 digits gives a value above or below the range of the decimal numbers, except for 0 and 1.
    Then the interval holds 0, or the read stops: the point gives no check. Thus |x/3|^N = 0, with an exponent N of
    5,000 digits, does not stop the score with a ValueError."""
    assert differs(line) is False


@pytest.mark.parametrize("value, exponent, expected", [
    (reals.number_value(1), 10 ** 5000 - 1, (1, 1)), (reals.number_value(-1), 10 ** 5000 - 1, (-1, -1)),
    (reals.number_value(-1), 10 ** 5000, (1, 1)), (reals.number_value(0), 10 ** 5000, (0, 0)),
    (reals.decimal_value(5, 2), 10 ** 5000, (0, None)), (reals.number_value(3), 5, (243, 243)),
    (reals.decimal_value(5, 1), 3, (decimal.Decimal("0.125"), decimal.Decimal("0.125")))],
    ids=["1", "-1 odd", "-1 even", "0", "0.05", "3^5", "0.5^3"])
def test_a_power_with_an_exponent_of_5000_digits_takes_few_products(value, exponent, expected, monkeypatch):
    """A square that is equal to the square before it stops the squares: the squares of 1, -1 and 0 stop at once, and
    the squares of 0.05 stop at 0 after about 60 products. (0, None): 0 and a tiny upper bound."""
    products = []
    bounds = reals.Reader.bounds
    monkeypatch.setattr(reals.Reader, "bounds", lambda self, *pair: products.append(pair) or bounds(self, *pair))
    low, high, _, _ = reals.Reader(reals.REAL_DIGITS).power(value, exponent)
    assert low == expected[0]
    assert high == expected[1] if expected[1] is not None else 0 < high < decimal.Decimal("1e-1000")
    assert len(products) <= 2 * 70


def test_a_power_of_a_value_of_2_or_more_with_an_exponent_of_5000_digits_is_too_large():
    with pytest.raises(ArithmeticError):
        reals.Reader(reals.REAL_DIGITS).power(reals.number_value(2), 10 ** 5000)


def test_a_true_equality_of_many_different_roots_gets_no_check_and_a_large_difference_fails():
    """20 different square roots: D = 2^20, and the separation bound needs more than MAX_REAL_DIGITS digits. Thus a
    difference in the interval of 0 gives no check. A difference of 1 does not hold 0."""
    roots = [f"√{n}" for n in range(2, 22)]
    assert not differs(" + ".join(roots) + " = " + " + ".join(reversed(roots)))
    assert differs(" + ".join(roots) + " = 1 + " + " + ".join(reversed(roots)))


def test_after_the_work_of_a_reply_a_root_gets_no_check():
    budget = reals.Budget()
    assert differs("√4 = 3", budget)
    assert not differs("√9 = 4", reals.Budget(0))
    used = reals.REAL_WORK - budget.work
    assert 0 < used <= len(pair_of("√4 = 3")[0]) + len(pair_of("√4 = 3")[1])


def test_a_root_of_an_index_other_than_2_takes_the_work_of_60_tokens():
    """The power of decimal gives a root of an index other than 2: it takes about 30 times the time of a token at 50
    digits, and 0.55 s at 3,210 digits. A square root takes the time of a token."""
    part = pair_of("∛2 + √3 + \\sqrt[3]{4} + x^(1/3) + x^(1/2) + x^0.25 + ∜5 + x^2 + x^(2/3) + \\sqrt[2]{7} = 0")[0]
    assert reals.slow_roots(part) == 6
    budget = reals.Budget()
    assert differs("∛8 = 3", budget)
    assert reals.REAL_WORK - budget.work == len(pair_of("∛8 = 3")[0]) + 1 + 60


@pytest.mark.parametrize("line, different", [
    ("\\sqrt{4}^2 = 5", True), ("\\sqrt{4}^2 = 4", False), ("\\sqrt{4}^{2} = 5", True), ("\\sqrt {4}^2 = 5", True),
    ("\\sqrt\t{4}^2 = 5", True), ("\\sqrt{4}² = 5", True), ("\\sqrt[3]{8}^2 = 4", False), ("\\sqrt[3]{8}^2 = 5", True),
    ("\\sqrt[ 3 ] {8}^2 = 5", True), ("\\sqrt{x}^2 = x", False), ("\\sqrt{x}^2 = -x", True),
    ("\\sqrt{2}^3 = 2\\sqrt{2}", False), ("\\sqrt{2}^{1/2} = \\sqrt[4]{2}", False), ("\\sqrt{4}^0 = 1", False),
    ("\\sqrt{\\sqrt{16}}^2 = 4", False), ("\\sqrt{4}^2\\sqrt{4} = 8", False), ("x\\sqrt{4}^2 = 4x", False),
    ("\\sqrt{4}^2 + \\sqrt{9}^2 = 13", False), ("\\sqrt{x^2}^2 = x^2", False), ("√\\sqrt{16} = 2", False),
    ("\\frac{\\sqrt{4}^2}{2} = 2", False), ("\\frac{\\sqrt{4}^2}{2} = 4", True)])
def test_the_braces_of_a_sqrt_hold_its_number_thus_an_exponent_after_them_is_an_exponent_of_the_root(line, different):
    """In LaTeX, the braces of \\sqrt{a} hold the number a of the root. Thus \\sqrt{4}^2 is (√4)^2 = 4, with one
    reading. √(4)^2 has 2 readings: √((4)^2) or (√(4))^2."""
    assert differs(line) == different


@pytest.mark.parametrize("line, degree", [("\\sqrt{2}^{1/2} = 1", 4), ("√√2 = 1", 4), ("\\sqrt{2}^2 = 1", 2),
                                          ("\\sqrt[3]{2}^{1/2} = 1", 6)])
def test_the_root_of_a_power_of_a_root_in_braces_is_a_new_root_of_the_separation_bound(line, degree):
    """(\\sqrt{2})^(1/2) is the square root of √2, a number other than √2: D is the product of the 2 indices."""
    reader = reals.Reader(reals.REAL_DIGITS)
    reals.real_value(pair_of(line)[0], reals.real_points(line, ())[0], reader)
    assert reader.degree == degree


@pytest.mark.parametrize("line, different", [
    ("x^-1 = x", True), ("2^-1 = 2", True), ("x^-1 = 1/x", False), ("2^-1 = 0.5", False), ("x^-2 = x^{-2}", False),
    ("x^- 1 = x^(-1)", False), ("x^-1y = y/x", False), ("x^-1y = xy", True),
    ("x^-12 = x^{-12}", False), ("0^-1 = 1", False)])
def test_a_minus_sign_and_a_number_directly_after_the_power_sign_are_a_negative_exponent(line, different):
    """x^-1 is x^{-1}, and the exponent is only the number: x^-1y is y/x. 0^-1 has a divisor 0: no check."""
    assert differs(line) == different


@pytest.mark.parametrize("line", ["√x^2 = x", "√(x)^2 = x", "√x² = x", "1/2√3 = 7", "x^(y) = 2", "x^(1+1) = x^2",
                                  "\\sqrt[0]{x} = 1", "x^(1/2)^2 = x", "√ = 2", "|x||y| = 7", "|x| |y| = 7",
                                  "2|x| + 3|y| = 7", "|x|y|z| = 1", "|x = 1", "(|x)| = 1", "|| = 1",
                                  "\\lvert x | + 2 | y \\rvert = 7", "\\rvert x \\lvert = 1", "\\lvert x \\lvert = 1",
                                  "|x| \\rvert = 1", "(\\lvert x) \\rvert = 1", "\\rvert x \\rvert = 1",
                                  "\\right| x \\right| = 1", "x \\rvert y | = 1", "√(4)^2 = 4", "√\\sqrt{4}^2 = 2",
                                  "\\sqrt\\sqrt{4}^2 = 2", "∛\\sqrt{x}^2 = x", "√4 + 2\\frac12 = 4.5",
                                  "2 \\frac{1}{2}|x| = 1", "x^-y = 2", "x^-1^2 = 2", "x^-0.5 = 2",
                                  "x**-1 = 2"])
def test_a_part_with_2_readings_or_an_exponent_that_is_not_a_number_is_not_read(line):
    """2|x| + 3|y| has a second reading: 2|x*|+3|*y| = 2|3xy|. A sign | after a factor that opens an absolute value (a
    product) after a sign | that closed one shows 2 readings. Thus the check does not read it. \\rvert cannot open an
    absolute value, and \\lvert cannot close it. 2\\frac12 is the mixed number 2.5 or the product 1. After ^, a minus
    sign and a variable or a decimal number are not a negative exponent. After **, a minus sign is not an exponent: **
    is also the bold mark of markdown."""
    with pytest.raises(ParseError):
        differs(line)
