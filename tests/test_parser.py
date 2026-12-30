"""Tests of the parser of polynomial expansion: the forms of model replies, the parts of a line, and text that is not
math. The parser never runs eval, sympify or parse_expr."""
import builtins
import functools
import math

import pytest
import sympy
from sympy.parsing import sympy_parser

from polynomial_expansion.expressions import POINT, PRIME, text, value
from polynomial_expansion.parser import (ABS, BAD, BREAK, CLOSE, DECIMAL, DIVIDE, MINUS, NUMBER, OPEN,
                                         POWER, ROOT, SUPERSCRIPT, VARIABLE, ParseError, ZeroDivisor,
                                         line_expressions, parse, part_values, tokenize)


def texts(line: str) -> list[str]:
    return [text(expression) for expression in line_expressions(line)]


@pytest.mark.parametrize("written", ["x^2 - 9", "x**2 - 9", "x^{2} - 9", "x^(2) - 9", "x² - 9", "x²−9",
                                     "x^2 – 9"])
def test_the_forms_of_a_power_and_of_the_minus_sign(written):
    assert text(parse(written)) == "x^2 - 9"


@pytest.mark.parametrize("written", ["x³ + x", "x^3 + x", "x**3 + x", "x^{3} + x"])
def test_the_forms_of_a_cube(written):
    assert text(parse(written)) == "x^3 + x"


@pytest.mark.parametrize("written", ["3*8x", "3·8x", "3 \\cdot 8x", "3×8x", "3 \\times 8 x", "3⋅8x", "3•8x",
                                     "3 * 8 * x"])
def test_the_forms_of_a_product(written):
    assert text(parse(written)) == "3*8x"


@pytest.mark.parametrize("written", ["$x^2 - 9$", "\\(x^2 - 9\\)", "\\[x^2 - 9\\]", "$$x^{2} - 9$$",
                                     "\\( x^2 \\, - \\; 9 \\)"])
def test_the_math_delimiters_and_the_spaces_of_latex(written):
    assert texts(written) == ["x^2 - 9"]


def test_the_sized_parentheses_of_latex():
    assert text(parse("\\left(x - 1\\right)\\left(x + 2\\right)")) == "(x - 1)(x + 2)"
    assert text(parse("\\left[x(x - 1) - 3\\right]\\bigl(x + 2\\bigr)")) == "(x(x - 1) - 3)(x + 2)"
    assert text(parse("\\{x - 1\\}(x + 2)")) == "(x - 1)(x + 2)"


def test_implicit_products():
    assert text(parse("3x")) == "3x"
    assert text(parse("2(x-1)")) == "2(x - 1)"
    assert text(parse("(x-1)(x+2)")) == "(x - 1)(x + 2)"
    assert text(parse("xy - 3xz")) == "xy - 3xz"
    assert text(parse("x^2(x - 8)")) == "x^2(x - 8)"
    assert text(parse("(x - 1)x")) == "x(x - 1)"
    assert text(parse("x(-3)")) == "-3x"


def test_signs_and_parentheses_that_are_only_notation():
    assert text(parse("x + -3")) == "x - 3"
    assert text(parse("x - (-3)")) == "x + 3"
    assert text(parse("+(x - 1) + 2")) == "x - 1 + 2"
    assert text(parse("-(x - 1)")) == "-(x - 1)"
    assert text(parse("1x^2 - 1y")) == "x^2 - y"
    assert text(parse("(x - 3)^2")) == "(x - 3)(x - 3)"
    assert text(parse("(2x)^2")) == "2*2x*x"


@pytest.mark.parametrize("bullet", ["- ", "* ", "• ", "1. ", "12) ", "  - ", "- 1. "])
def test_a_bullet_is_not_a_minus_sign(bullet):
    assert texts(bullet + "x(x - 1) - 3(x - 1)") == ["x(x - 1) - 3(x - 1)"]


def test_a_bullet_sign_is_a_product_sign_only_inside_a_part():
    assert texts("x•x = x²") == ["x*x", "x^2"]
    assert texts("•x(x - 1) - 3(x - 1)") == texts("x(x - 1) - 3(x - 1)•") == ["x(x - 1) - 3(x - 1)"]


def test_a_minus_sign_with_no_space_after_it_stays_a_minus_sign():
    assert texts("-x^2 + 9") == ["-x^2 + 9"]
    assert texts("- -x^2 + 9") == ["-x^2 + 9"]


def test_words_before_and_after_the_math_are_not_math():
    assert texts("Distribute the first factor: x(x - 1)(x - 8) - 3(x - 1)(x - 8), by distributivity.") == \
        ["x(x - 1)(x - 8) - 3(x - 1)(x - 8)"]
    assert texts("Next, expand x*x to get x^2 exactly") == ["x*x", "x^2"]
    assert texts("**Step 3:** x^2 - 5x + 2(x - 5)") == ["x^2 - 5x + 2(x - 5)"]
    assert texts("\\text{Combine like terms: } x^2 - 3x - 10") == ["x^2 - 3x - 10"]


def test_a_comment_in_parentheses_after_the_math_is_cut_away():
    assert texts("x^2 - 5x + 2(x - 5) (distribute x)") == ["x^2 - 5x + 2(x - 5)"]
    assert texts("(power rule) x^3 - 8x^2") == ["x^3 - 8x^2"]


def test_each_part_of_a_chain_is_a_step():
    assert texts("(x - 3)(x + 5) = x(x + 5) - 3(x + 5) = x^2 + 5x - 3x - 15") == \
        ["(x - 3)(x + 5)", "x(x + 5) - 3(x + 5)", "x^2 + 5x - 3x - 15"]
    assert texts("&= x^2 + 2x - 15 \\\\") == ["x^2 + 2x - 15"]
    assert texts("x(x + 5) \\Rightarrow x^2 + 5x") == ["x(x + 5)", "x^2 + 5x"]
    assert texts("(x+7)(x-2) -> $x \\cdot x - 2x$ => x^2 --> x²") == ["(x + 7)(x - 2)", "x*x - 2x", "x^2", "x^2"]


def test_the_forms_of_model_replies():
    assert texts("$(x^2)(x) + (-1)(4)$ -- wait, this was incorrect.") == ["x^2*x - 4"]
    assert texts("x^2 - 3x + 2x - 6 -- that is (x+2)(x-3) — no") == ["x^2 - 3x + 2x - 6", "(x + 2)(x - 3)"]
    assert texts("$11x(x^2 - 3x - 54) \\rightarrow 11x^3 - 33x^2 - 594x$") == ["11x(x^2 - 3x - 54)",
                                                                                "11x^3 - 33x^2 - 594x"]
    assert texts("y \\leftarrow x \\longrightarrow x^2") == ["y", "x", "x^2"]
    assert texts("Wait, this is $(x - 9z)y + (x - 9z)8x$.") == ["y(x - 9z) + 8x(x - 9z)"]
    assert texts("$x$ is $x(x - 1)$") == ["x", "x(x - 1)"]


def test_a_number_after_a_variable_or_an_exponent_is_not_a_product():
    assert texts("x 3 + 1") == texts("x^2 3") == texts("(x - 1)^2 3") == []


def test_a_thousands_separator_is_part_of_the_number():
    assert texts("x^5 + 59,049, so") == ["x^5 + 59049"]


@pytest.mark.parametrize("written", ["\\frac{1}{2}x + 1", "x/2 + 1", "2.5x + 1", "x \\pm 3", "x^0 + 1", "x^{-1}",
                                     "x^2^3", "x 3", "x3", "()", "x^99 + 1", "x^", ""])
def test_a_text_that_is_not_a_polynomial_gives_no_expression(written):
    assert line_expressions(written) == []
    with pytest.raises(ParseError):
        parse(written)


def test_large_inputs_give_no_expression_and_no_error():
    assert line_expressions("x + " + "7" * 5000) == []
    assert line_expressions("0" * 5000 + "5x") == []
    assert line_expressions("(" * 5000 + "x" + ")" * 5000) == []
    assert line_expressions("x" + "^2" * 3000) == []


@pytest.mark.parametrize("read, not_read", [
    ("x" * 24, "x" * 25), ("(x + 1)^12(x - 1)^12", "(x + 1)^12(x - 1)^12(x + 2)"),
    ("((x + 1)^12)^2", "((x + 1)^12)^2x"), ("(2x)^12", "(2x)^12*3"), ("2^12*2^11x", "2^12*2^12x"),
    ("(5xyz)^3 + x^12", "((x + 1)^12)^12"), ("x(x + 1)^12 - x^2 - x", "((((((x + 1)^12)^12)^12)^12)^12)^12")])
def test_the_parser_reads_a_product_of_24_factors_and_not_more(read, not_read):
    assert len(line_expressions(read)) == 1
    assert line_expressions(not_read) == []
    with pytest.raises(ParseError):
        parse(not_read)


X, Y, Z = POINT["x"], POINT["y"], POINT["z"]
PAIRS = ((POINT, PRIME), ({"x": 3, "y": 5, "z": 7}, 1_000_003))
TWOS = 2 * (10 ** 5000 - 1) // 9


@pytest.mark.parametrize("written, expected", [
    ("x" * 25, lambda p, m: pow(p["x"], 25, m)),
    ("x^13 - 2^100", lambda p, m: pow(p["x"], 13, m) - pow(2, 100, m)),
    ("((x + 1)^12)^12", lambda p, m: pow(p["x"] + 1, 144, m)),
    ("(((((x + y)^12)^12)^12)^12)^12z", lambda p, m: pow(p["x"] + p["y"], 12 ** 5, m) * p["z"]),
    ("-(2x - y)^3 * 999999999999999^12 * (999999999999999)^12",
     lambda p, m: -pow(2 * p["x"] - p["y"], 3, m) * pow(10 ** 15 - 1, 24, m)),
    ("(x + 1)^999999999999999", lambda p, m: pow(p["x"] + 1, 10 ** 15 - 1, m)),
    ("x^0 + 1", lambda p, m: 2), ("(x - 1)^0", lambda p, m: 1), ("x⁰y", lambda p, m: p["y"]),
    ("(" * 5000 + "x" + ")" * 5000, lambda p, m: p["x"]),
    ("12345678901234567890x", lambda p, m: 12345678901234567890 * p["x"]),
    ("x^12345678901234567890", lambda p, m: pow(p["x"], 12345678901234567890, m)),
    ("1" + "0" * 5000, lambda p, m: pow(10, 5000, m)), ("x" + "²" * 5000, lambda p, m: pow(p["x"], TWOS, m))])
def test_the_values_of_a_part_of_any_size_at_points_modulo_primes(written, expected):
    """The fail check reads each side of an "=" with no limit of size: numbers and exponents of any number of digits,
    the exponent 0, any depth of parentheses and any number of factors."""
    assert part_values(tokenize(written, digits=None), PAIRS) == tuple(expected(p, m) % m for p, m in PAIRS)


@pytest.mark.parametrize("written", ["x^2 - 9", "(x - 3)^2", "(2x)^2", "-(x - 1)", "x(-3)", "x - (-3)",
                                     "(5xyz)^3 + x^12", "x(x + 1)^12 - x^2 - x", "+(x - 1) + 2", "-(-(x + 2y)^2)^3",
                                     "(x + 1)2", "x * -y", "- -x - -y", "x^{2}y^(3)", "(x+1)²(x-1)³",
                                     "((-(x))) + ((2(y)))", "((x)(-y))"])
def test_the_values_of_a_part_and_the_parser_give_the_same_value(written):
    assert part_values(tokenize(written, digits=None), PAIRS[:1]) == (value(parse(written)),)


@pytest.mark.parametrize("written", ["x^2^3", "x²^2", "x/2", "x 3", "x^2 3", "()", "x^", "x^{1+1}", "x^-1", "(x",
                                     "x)", "x + ", "*x", "x^y"])
def test_the_values_refuse_a_text_that_is_not_a_polynomial(written):
    with pytest.raises(ParseError):
        part_values(tokenize(written, digits=None), PAIRS)


@pytest.mark.parametrize("written, expected", [
    ("x/2", lambda p, m: p["x"] * pow(2, -1, m)), ("x/2 + x/2", lambda p, m: p["x"]),
    ("\\frac{x + 1}{x - 1}", lambda p, m: (p["x"] + 1) * pow(p["x"] - 1, -1, m)),
    ("\\dfrac{1}{2}x", lambda p, m: p["x"] * pow(2, -1, m)),
    ("\\tfrac{\\frac{x}{2}}{y}", lambda p, m: p["x"] * pow(2 * p["y"], -1, m)),
    ("x \\div 2", lambda p, m: p["x"] * pow(2, -1, m)), ("x ÷ 2", lambda p, m: p["x"] * pow(2, -1, m)),
    ("0.5x", lambda p, m: p["x"] * pow(2, -1, m)), ("1.25", lambda p, m: 5 * pow(4, -1, m)),
    ("x/2*y", lambda p, m: p["x"] * p["y"] * pow(2, -1, m)), ("x/2/3", lambda p, m: p["x"] * pow(6, -1, m)),
    ("x/(2y)", lambda p, m: p["x"] * pow(2 * p["y"], -1, m)), ("-x/-2", lambda p, m: p["x"] * pow(2, -1, m)),
    ("x^2/2^2", lambda p, m: p["x"] ** 2 * pow(4, -1, m)), ("((x))/((2))", lambda p, m: p["x"] * pow(2, -1, m)),
    ("(x^2 - 1)/(x - 1)", lambda p, m: p["x"] + 1), ("\\frac12", lambda p, m: pow(2, -1, m)),
    ("\\frac 1 2x", lambda p, m: p["x"] * pow(2, -1, m)), ("\\frac1x", lambda p, m: pow(p["x"], -1, m)),
    ("\\frac x2", lambda p, m: p["x"] * pow(2, -1, m)), ("\\frac{x}2", lambda p, m: p["x"] * pow(2, -1, m)),
    ("\\frac1{x + 1}", lambda p, m: pow(p["x"] + 1, -1, m)), ("\\dfrac\t1\t2", lambda p, m: pow(2, -1, m)),
    ("\\tfrac xy", lambda p, m: p["x"] * pow(p["y"], -1, m)),
    ("\\frac{x^{2}}2", lambda p, m: p["x"] ** 2 * pow(2, -1, m)),
    ("\\frac{\\frac12}3", lambda p, m: pow(6, -1, m)), ("\\frac1{\\frac12}", lambda p, m: 2),
    ("\\frac٣4", lambda p, m: 3 * pow(4, -1, m)), ("2\\frac{x}{2}", lambda p, m: p["x"]),
    ("2 \\cdot \\frac{1}{2}", lambda p, m: 1), ("2*\\frac12", lambda p, m: 1), ("(2)\\frac12", lambda p, m: 1),
    ("x\\frac12", lambda p, m: p["x"] * pow(2, -1, m)), ("2\\frac{1}{x}", lambda p, m: 2 * pow(p["x"], -1, m)),
    ("0.5\\frac12", lambda p, m: pow(4, -1, m)), ("x^2\\frac12", lambda p, m: p["x"] ** 2 * pow(2, -1, m)),
    ("\\frac12\\frac12", lambda p, m: pow(4, -1, m)), ("\\frac12 \\cdot 2", lambda p, m: 1)])
def test_the_fail_check_reads_a_divisor_and_a_decimal_number_as_the_inverse_of_their_value(written, expected):
    """A part with a division is a fraction of polynomials. A divisor gives the inverse of its value modulo the
    prime, and a decimal number is its digits divided by a power of 10. An argument of \\frac is a group or one
    character, as in LaTeX: \\frac12 is \\frac{1}{2}. A fraction after a product sign, a factor that is not a number,
    an exponent or a decimal number, and a fraction with an argument that is not a number, are products."""
    tokens = tokenize(written, digits=None, fractions=True)
    assert part_values(tokens, PAIRS) == tuple(expected(p, m) % m for p, m in PAIRS)


@pytest.mark.parametrize("written", ["1/2x", "x/2y", "x/2(x + 1)", "x/2 3", "\\frac{x}", "\\frac1", "\\frac",
                                     "\\frac\\pi2", "\\frac{x\\}2", "x/", "/x"])
def test_a_factor_after_a_divisor_with_no_product_sign_has_2_readings_and_gives_no_value(written):
    """1/2x is (1/2)x or 1/(2x), thus it is not one fraction. A fraction needs 2 arguments: a group or one character
    each. A command is not an argument, and \\} does not close a group: \\frac{x\\}2 has no second argument."""
    with pytest.raises(ParseError):
        part_values(tokenize(written, digits=None, fractions=True), PAIRS)


@pytest.mark.parametrize("written", ["2\\frac{1}{2}", "2\\frac12", "2 \\frac{1}{2}", "2\\dfrac{1}{2}", "2\\tfrac12",
                                     "12\\,\\frac{3}{4}x", "x + 2\\frac{1}{2}", "-2\\frac12", "\\frac{2\\frac12}{3}",
                                     "2\\frac123", "2^{2\\frac12}"])
def test_a_number_directly_before_a_fraction_of_2_numbers_has_2_readings_and_gives_no_value(written):
    """2\\frac{1}{2} is the mixed number 2 + 1/2 or the product 2 * 1/2, also with spaces before \\frac. Thus it is not
    one fraction, as 1/2x."""
    with pytest.raises(ParseError):
        part_values(tokenize(written, digits=None, fractions=True), PAIRS)


@pytest.mark.parametrize("written", ["x/0", "x/(x - x)", "\\frac{1}{y - y}"])
def test_a_divisor_that_is_0_at_a_point_gives_no_value(written):
    with pytest.raises(ZeroDivisor):
        part_values(tokenize(written, digits=None, fractions=True), PAIRS)


def test_the_steps_read_no_division_no_decimal_number_and_no_root():
    """A part of a step with a division, a decimal number, a root or an absolute value is not a candidate. Only the fail
    check reads a division, a decimal number, a root and an absolute value (fractions=True). The index of \\sqrt[k] can
    have spaces, tabs and any number of digits. The brace after \\sqrt opens the group of its number (OPEN with ROOT).
    A sign | of an absolute value can open or close it (ABS with None):
    \\lvert, \\left| and \\bigl| open it (ABS with OPEN), and \\rvert, \\right| and \\bigr| close it (ABS with
    CLOSE). The sign of a norm (\\|) is BAD."""
    assert tokenize("x/2") == [(VARIABLE, "x"), (BAD, None), (NUMBER, 2)]
    assert tokenize("0.5x") == [(BAD, None), (VARIABLE, "x")]
    assert tokenize("√x") == tokenize("∛x") == tokenize("\\sqrt[3]x") == [(BAD, None), (VARIABLE, "x")]
    assert tokenize("x/2", digits=None, fractions=True) == [(VARIABLE, "x"), (DIVIDE, None), (NUMBER, 2)]
    assert tokenize("0.25x", digits=None, fractions=True) == [(DECIMAL, (25, 2)), (VARIABLE, "x")]
    for written, index in (("√x", 2), ("∛x", 3), ("∜x", 4), ("\\sqrt x", 2), ("\\sqrt[5]x", 5), ("\\sqrt [ 3 ] x", 3),
                           ("\\sqrt\tx", 2), ("\\sqrt\u00a0x", 2), ("\\sqrt[\t3\t]x", 3), ("\\sqrt[٣]x", 3),
                           ("\\sqrt[" + "9" * 5000 + "]x", 10 ** 5000 - 1)):
        assert tokenize(written, digits=None, fractions=True) == [(ROOT, index), (VARIABLE, "x")]
    for written, index in (("\\sqrt{x}", 2), ("\\sqrt {x}", 2), ("\\sqrt\t{x}", 2), ("\\sqrt[3]{x}", 3),
                           ("\\sqrt [ 3 ] \t{x}", 3)):
        assert tokenize(written, digits=None, fractions=True) == [(ROOT, index), (OPEN, ROOT), (VARIABLE, "x"),
                                                                  (CLOSE, None)]
        assert tokenize(written) == [(BAD, None), (OPEN, None), (VARIABLE, "x"), (CLOSE, None)]
    assert tokenize("√{x}", digits=None, fractions=True) == [(ROOT, 2), (OPEN, None), (VARIABLE, "x"), (CLOSE, None)]
    for written, opening, closing in (
            ("|x|", None, None), ("\\vert x \\vert", None, None), ("\\big| x \\big|", None, None),
            ("\\Bigg\\vert x \\Bigg\\vert", None, None), ("\\lvert x \\rvert", OPEN, CLOSE),
            ("\\left| x \\right|", OPEN, CLOSE), ("\\left\\vert x \\right\\vert", OPEN, CLOSE),
            ("\\left\\lvert x \\right\\rvert", OPEN, CLOSE), ("\\bigl| x \\bigr|", OPEN, CLOSE),
            ("\\Biggl\\vert x \\Biggr\\vert", OPEN, CLOSE), ("\\Big\\lvert x \\Big\\rvert", OPEN, CLOSE),
            ("\\left | x \\right |", OPEN, CLOSE), ("\\lvert x|", OPEN, None), ("|x\\rvert", None, CLOSE)):
        assert tokenize(written, digits=None, fractions=True) == [(ABS, opening), (VARIABLE, "x"), (ABS, closing)]
        assert tokenize(written) == [(BAD, None), (VARIABLE, "x"), (BAD, None)]
    assert tokenize("\\|x\\|", digits=None, fractions=True) == [(BAD, None), (VARIABLE, "x"), (BAD, None)]
    assert line_expressions("x/2 + 1, x - 1, 0.5x") == [parse("x - 1")]
    assert texts("|x^2 - 1|, 2 + |x| - 2, terms. | Expanded: x^2 - 1") == ["x^2 - 1"]


def test_the_fail_check_gives_a_value_to_the_factorial_of_an_integer_from_0_to_1000():
    """The argument is a number or a group in parentheses with no variable that the parser reads. The group keeps its
    parentheses. Each other factorial is BAD, and the group of its argument is one BAD token."""
    fail_check = functools.partial(tokenize, digits=None, fractions=True)
    assert fail_check("3!") == [(NUMBER, 6)]
    assert fail_check("0!") == fail_check("1!") == [(NUMBER, 1)]
    assert fail_check("1000!") == [(NUMBER, math.factorial(1000))]
    assert fail_check("(2 + 1)!") == fail_check("(3)!") == [(OPEN, None), (NUMBER, 6), (CLOSE, None)]
    assert fail_check("((2 + 1)!)!") == [(OPEN, None), (NUMBER, 720), (CLOSE, None)]
    assert fail_check("2(2 + 1)!") == [(NUMBER, 2), (OPEN, None), (NUMBER, 6), (CLOSE, None)]
    assert fail_check("1001!") == [(NUMBER, 1001), (BAD, None)]
    assert fail_check("x!") == [(VARIABLE, "x"), (BAD, None)]
    assert fail_check("x^3!") == [(VARIABLE, "x"), (POWER, "^"), (NUMBER, 3), (BAD, None)]
    assert fail_check("3!!") == [(NUMBER, 6), (BAD, None)]
    assert fail_check("(x - 1)!") == fail_check("(-1)!") == fail_check("(1/2)!") == [(BAD, None)]
    assert fail_check("(x - 1) (comment)!") == [(OPEN, None), (VARIABLE, "x"), (MINUS, None), (NUMBER, 1),
                                                 (CLOSE, None), (OPEN, None), (BREAK, None), (CLOSE, None), (BAD, None)]
    assert fail_check("x \\! y") == [(VARIABLE, "x"), (VARIABLE, "y")]
    assert fail_check("3!= 7") == [(NUMBER, 3), (BREAK, None), (NUMBER, 7)]


def test_the_steps_read_no_factorial_and_an_other_sign_of_a_factorial_is_punctuation():
    """A ! directly after a number, a variable, a superscript or ")" is a factorial: BAD. An other ! cuts the line, and
    the sign != too."""
    for written in ("3!", "x!", "x²!", "(x)!", "(x) !"):
        assert tokenize(written)[-1] == (BAD, None)
    assert tokenize("Wait!") == [(BREAK, None), (BREAK, None)]
    assert tokenize("x != y") == [(VARIABLE, "x"), (BREAK, None), (VARIABLE, "y")]
    assert texts("(x^2 - 1)!, x^2 - 1! and x(x - 3) + 8(x!), but Wait! x^2 - 1, x^2 - 1 != x^2") == ["x^2 - 1",
                                                                                                    "x^2 - 1", "x^2"]


@pytest.mark.parametrize("written, expected", [("**x** + x", ["x + x"]), ("x + **x**", ["x + x"]),
                                               ("**x**^2(x - 1)", ["x^2(x - 1)"]), ("**2** + 3x", ["2 + 3x"]),
                                               ("**x^2 - 5x** - 36", ["x^2 - 5x - 36"]), ("**x** * **x**", ["x*x"]),
                                               ("**x + 1**", ["x + 1"]), ("x**2 + y**2", ["x^2 + y^2"]),
                                               ("**x**2", []), ("**x**(x - 1)", []), ("x**-1", []),
                                               ("**Step 3:** x^2 - 5x", ["x^2 - 5x"])])
def test_bold_marks_around_a_term_give_no_token_and_a_sign_that_can_also_be_a_power_has_2_readings(written,
                                                                                                    expected):
    assert texts(written) == expected


def test_an_argument_of_one_character_of_a_fraction_is_a_group_of_this_character():
    """As in LaTeX, an argument of \\frac, \\dfrac and \\tfrac is a group in braces or one character, after any
    spaces: \\frac123 is \\frac{1}{2}3. \\{ and \\} are not braces of a group. \\fracx is a command, not \\frac.
    The steps read no fraction."""
    for written, braced in (("\\frac123", "\\frac{1}{2}3"), ("\\frac 1\t2", "\\frac{1}{2}"),
                            ("\\frac{12}3", "\\frac{12}{3}"), ("\\frac1{23}", "\\frac{1}{23}"),
                            ("\\frac{\\frac12}{\\frac34}", "\\frac{\\frac{1}{2}}{\\frac{3}{4}}"),
                            ("\\sqrt{\\frac12}x", "\\sqrt{\\frac{1}{2}}x"), ("\\frac{\\{x\\}}2", "\\frac{\\{x\\}}{2}")):
        assert tokenize(written, digits=None, fractions=True) == tokenize(braced, digits=None, fractions=True), written
    assert tokenize("\\fracxy", digits=None, fractions=True) == [(BREAK, None)]
    assert tokenize("\\frac12") == [(BAD, None), (NUMBER, 12)]


def test_a_decimal_number_can_start_with_its_point():
    """.5 is 0.5. A point after a number with no digit after it ends a sentence: it cuts the line."""
    assert tokenize(".5x", digits=None, fractions=True) == [(DECIMAL, (5, 1)), (VARIABLE, "x")]
    assert tokenize("-.25", digits=None, fractions=True) == [(MINUS, None), (DECIMAL, (25, 2))]
    assert tokenize("x/.5", digits=None, fractions=True) == [(VARIABLE, "x"), (DIVIDE, None), (DECIMAL, (5, 1))]
    assert tokenize(".5x") == [(BAD, None), (VARIABLE, "x")]
    assert tokenize("x = 5.") == [(VARIABLE, "x"), (BREAK, None), (NUMBER, 5), (BREAK, None)]
    assert tokenize("x. 5", digits=None, fractions=True) == [(VARIABLE, "x"), (BREAK, None), (NUMBER, 5)]
    assert line_expressions("x - 1, .5x, 0.5x") == [parse("x - 1")]


def test_the_fail_check_reads_a_number_of_any_number_of_digits_and_the_steps_read_15_digits_or_less():
    assert tokenize("12345678901234567890", digits=None) == [(NUMBER, 12345678901234567890)]
    assert tokenize("1" + "0" * 5000, digits=None) == [(NUMBER, 10 ** 5000)]
    assert tokenize("x" + "²" * 5000, digits=None) == [(VARIABLE, "x"), (SUPERSCRIPT, TWOS)]
    assert tokenize("12345678901234567890") == [(BAD, None)]
    assert tokenize("x" + "²" * 5000) == [(VARIABLE, "x"), (BAD, None)]
    assert tokenize("x" + "²" * 15) == [(VARIABLE, "x"), (SUPERSCRIPT, 222_222_222_222_222)]


CODE = ["__import__('os').system('touch {flag}')", "exec(\"open('{flag}', 'w')\")",
        "(lambda: __import__('os').system('touch {flag}'))()", "x**2 + eval(\"open('{flag}', 'w')\")",
        "sympify('open(\"{flag}\", \"w\")')", "x; import os; os.system('touch {flag}')"]


@pytest.mark.parametrize("code", CODE)
def test_code_gives_no_step_no_error_and_never_runs(code, tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the parser ran code")
    for name in ("eval", "exec"):
        monkeypatch.setattr(builtins, name, refuse)
    monkeypatch.setattr(sympy, "sympify", refuse)
    monkeypatch.setattr(sympy_parser, "parse_expr", refuse)
    flag = tmp_path / "flag"
    line = code.format(flag=flag)
    assert all(text(expression) in ("x", "x^2") for expression in line_expressions(line))
    assert not flag.exists()


def test_the_escaped_star_of_markdown_is_a_product_sign():
    assert line_expressions("y\\*y + 4\\*3z\\*z") == line_expressions("y*y + 4*3z*z") != []
