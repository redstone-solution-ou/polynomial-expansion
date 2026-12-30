"""The parser of polynomial expansion: it reads the polynomials of a line of text, with no eval.

The parser reads the forms that models write: ^, **, ^{2}, ², ³, ·, •, ×, \\cdot, \\times, the escaped star \\* of
markdown, the minus signs − and –, $...$, \\(...\\), \\left( and \\right), and implicit products such as 3x, 2(x - 1),
(x - 1)(x + 2), (x - 1)8x and xy. A bullet at the start of a line (-, *, •, 1.) is not a minus sign, but the text after
a tag of a reply has no bullet (segments with bullets=False). Words, punctuation, =, the dashes -- and —, and the arrows
(->, =>, \\rightarrow) cut a line into parts. Each part is a candidate expression.

The math delimiters $, \\(, \\), \\[ and \\], and the backtick ` of markdown, give no token. Thus they do not change the
read of a part: x + $x$ is x + x. The bold marks of markdown around a term also give no token: **x** + x is x + x, but
**x**2 has 2 readings (without_bold). A superscript minus directly before superscript digits is a negative exponent:
x⁻¹ gives the tokens of x^-1.

The bullet sign • is a product sign, but at the start or at the end of a part, it goes away. A comment in parentheses
after or before the math goes away. A part with a fraction, a division, a decimal number, a root, an absolute value or
a factorial is not a candidate. A part with a number of more than MAX_DIGITS digits, or more than MAX_TOKENS tokens, is
also not a candidate. A sign | between words keeps the parts around it, because the words cut the line. A decimal
number can start with its point: .5 is 0.5.

A sign ! directly after a number, a variable, a superscript or ")" is a factorial: (x^2 - 1)! is not a candidate. An
other sign ! is punctuation: it cuts the line, as in "Wait! I see". The sign != with no space is "not equal": it cuts
the line, as =.

The parser does not read a product of more than MAX_FACTORS factors. A power of a part in parentheses multiplies its
number of factors by the exponent: (x + 1)^12 has 12 factors, (5xyz)^3 has 12, and ((x + 1)^12)^12 has 144.

part_values() reads a part for the fail check of a reply (steps.false_equality): it gives its values at points modulo
primes. It has the grammar of the parser and no limit of size: numbers and exponents of any number of digits (tokenize
with digits=None), the exponent 0, any number of factors and tokens, and any depth of parentheses (a loop with a stack,
not a recursion). Its notation rules are those of the parser: an exponent is a number, and a power of a power (x^2^3)
or a number after a factor with no product sign (x 2) has 2 readings, thus it is not a polynomial. As in LaTeX, an
argument of \\frac is a group or one character: \\frac12 is \\frac{1}{2} (braced_fractions). A number directly before
a fraction of 2 numbers, with no product sign, also has 2 readings: 2\\frac12 is a mixed number or a product
(mixed_number_at).

For the fail check, the factorial of an integer from 0 to MAX_FACTORIAL gets its value (factorial_values). Its argument
is a number, or a group of numbers in parentheses that the parser reads: 3! is 6, and (2 + 1)! is (6). Each other
factorial is BAD: thus its side gets no check, for example x!, (-1)! and 1001!. A sign ! directly after an exponent
(x^3!), the number of a root (√4!) or a group of a fraction (\\frac{6}{3}!) has 2 readings. 2 signs ! (3!!) also have 2
readings. These forms are BAD too.

A part with a root or a rational exponent, and a part with an absolute value (|x|, \\lvert x \\rvert,
\\left| x \\right|), have no value modulo a prime: reals.py reads them. The token of a sign of an absolute value keeps
its side: \\lvert, \\left| and \\bigl| open the absolute value (OPEN), \\rvert, \\right| and \\bigr| close it (CLOSE),
and |, \\vert and \\big| can do both (None).

A token is a pair (kind, value).
"""
import functools
import math
import re

from .expressions import Power, Sum, sum_of, term
from .solver import ExpressionTooLarge, merged_polynomial

NUMBER, VARIABLE, PLUS, MINUS, TIMES, POWER, SUPERSCRIPT, OPEN, CLOSE = (
    "number", "variable", "+", "-", "*", "^", "superscript", "(", ")")
BREAK, BAD = "break", "bad"
DIVIDE, FRACTION, DECIMAL, ROOT, ABS, FACTORIAL = "/", "fraction", "decimal", "root", "|", "!"
ROOT_GROUP = (OPEN, ROOT)
NUMBER_ARGUMENTS = [OPEN, NUMBER, CLOSE, OPEN, NUMBER, CLOSE]
MAX_DIGITS = 15
MAX_DEPTH = 20
MAX_EXPONENT = 12
MAX_TOKENS = 2000
MAX_FACTORS = 24
MAX_FACTORIAL = 1000
CHUNK_DIGITS = 4000
CACHED_CHARACTERS = 2000
CACHED_LINES = 4096
SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
BULLET = re.compile(r"\s*(?:[-*•·+]|\d{1,3}[.)]|\(\d{1,3}\))\s+")
TOKEN = re.compile(r"""\s*(?:
    (?P<decimal>\d*\.\d+)
  | (?P<number>\d{1,3}(?:,\d{3})+(?!\d|,\d)|\d+)
  | (?P<letters>[A-Za-z]+)
  | (?P<bar>\\(?:left|right|[bB]igg?[lr]?)\s*(?:\||\\[lr]?vert(?![A-Za-z])))
  | (?P<sized>\\(?:left|right|[bB]igg?[lr]?)\s*(?:\\[{}]|[()\[\]]))
  | (?P<root>\\sqrt\s*(?:\[\s*\d+\s*\])?(?:\s*\{)?)
  | (?P<command>\\(?:left|right)\s*\.|\\[A-Za-z]+|\\.)
  | (?P<negative>⁻[⁰¹²³⁴⁵⁶⁷⁸⁹]+)
  | (?P<superscript>[⁰¹²³⁴⁵⁶⁷⁸⁹]+)
  | (?P<power>\*\*|\^)
  | (?P<arrow>-{1,2}>|={1,2}>|-{2,})
  | (?P<unequal>!=)
  | (?P<char>.))
""", re.VERBOSE | re.DOTALL)
CHARACTERS = {"+": PLUS, "-": MINUS, "−": MINUS, "–": MINUS, "*": TIMES, "·": TIMES, "⋅": TIMES, "∙": TIMES,
              "•": TIMES, "×": TIMES, "(": OPEN, "[": OPEN, "{": OPEN, ")": CLOSE, "]": CLOSE, "}": CLOSE, "=": BREAK,
              "$": None, "`": None, "/": BAD, "÷": BAD, "±": BAD, "∓": BAD, "⁻": BAD, "√": BAD, "∛": BAD, "∜": BAD,
              "|": BAD, "!": FACTORIAL}
COMMANDS = {"cdot": TIMES, "times": TIMES, "ast": TIMES, "*": TIMES, "{": OPEN, "}": CLOSE, ",": None, ";": None,
            ":": None, "!": None, " ": None, "quad": None, "qquad": None, "displaystyle": None, "textstyle": None,
            "left": None, "right": None, "(": None, ")": None, "[": None, "]": None, "frac": BAD, "dfrac": BAD,
            "tfrac": BAD, "sqrt": BAD, "div": BAD, "pm": BAD, "mp": BAD, "over": BAD, "vert": BAD, "lvert": BAD,
            "rvert": BAD}


EXPONENT_KINDS = (POWER, SUPERSCRIPT)
BOLD = (POWER, "**")
FACTOR_ENDS = (NUMBER, VARIABLE, CLOSE, SUPERSCRIPT, DECIMAL)
EXPONENT_STARTS = (NUMBER, OPEN, DECIMAL)
POWERS = {variable: Power(variable, 1) for variable in "xyz"}
NUMBER_LIMIT = 10 ** MAX_DIGITS


class ParseError(ValueError):
    """The text is not a polynomial that the parser reads."""


def digits_value(digits: str) -> int:
    """The integer of a text of decimal digits of any length. int() refuses a text of more than 4,300 digits, thus a
    long text gets its value in parts of CHUNK_DIGITS digits."""
    if len(digits) <= CHUNK_DIGITS:
        return int(digits)
    found = 0
    for start in range(0, len(digits), CHUNK_DIGITS):
        part = digits[start:start + CHUNK_DIGITS]
        found = found * 10 ** len(part) + int(part)
    return found


def number_token(text: str, digits: int | None = MAX_DIGITS) -> tuple:
    """The token of a number, with no thousands separator. A number of more than digits digits is BAD (no limit for
    None)."""
    text = text.replace(",", "")
    return (NUMBER, digits_value(text)) if digits is None or len(text) <= digits else (BAD, None)


def command_token(command: str):
    """The token of a LaTeX command: \\cdot is a product, \\{ a parenthesis, \\, a space, \\frac and the signs \\vert,
    \\lvert and \\rvert of an absolute value are not a polynomial, and \\left. and the math delimiters \\(, \\), \\[ and
    \\] are nothing. The other commands, for example \\text or \\rightarrow, cut the line."""
    name = command[1:].replace(" ", "").rstrip(".")
    return COMMANDS.get(name, BREAK)


CHARACTER_TOKENS = {character: None if kind is None else (kind, character if kind == TIMES else None)
                    for character, kind in CHARACTERS.items()}
FRACTION_CHARACTER_TOKENS = {**CHARACTER_TOKENS, "/": (DIVIDE, None), "÷": (DIVIDE, None), "√": (ROOT, 2),
                             "∛": (ROOT, 3), "∜": (ROOT, 4), "|": (ABS, None)}
FRACTION_COMMANDS = {"div": (DIVIDE, None), "frac": (FRACTION, None), "dfrac": (FRACTION, None),
                     "tfrac": (FRACTION, None), "|": (BAD, None), "vert": (ABS, None), "lvert": (ABS, OPEN),
                     "rvert": (ABS, CLOSE), "Vert": (BAD, None), "lVert": (BAD, None), "rVert": (BAD, None)}
BAR = re.compile(r"\\(left|right|[bB]igg?([lr]?))\s*(?:\||\\([lr]?)vert)")
LATEX_PIECE = re.compile(r"\\(?:(?P<fraction>[dt]?frac)(?![A-Za-z])|[A-Za-z]+|.)|(?P<brace>[{}])", re.DOTALL)
FRACTION_ARGUMENT = re.compile(r"\s*(?:(?P<group>\{)|(?P<character>[^\s{}\\]))")
SIDES = {"left": OPEN, "right": CLOSE, "l": OPEN, "r": CLOSE}
LETTERS = frozenset("xyz")


def bar_side(value: str) -> str | None:
    """The side of a sign of an absolute value after \\left, \\right or \\big: OPEN for \\left, \\bigl and \\lvert,
    CLOSE for \\right, \\bigr and \\rvert, else None: | and \\vert after \\big can open or close it."""
    size, side, vert = BAR.match(value).groups()
    return SIDES.get(size) or SIDES.get(side) or SIDES.get(vert)


def tokens_of(kind: str, value: str, digits: int | None = MAX_DIGITS, fractions: bool = False) -> list:
    """The tokens of a match of TOKEN that is not one character. A number or a superscript of more than digits digits
    is BAD (no limit for None). With fractions, a decimal number is a DECIMAL token (its digits and the number of digits
    after the point), \\div, \\frac, \\dfrac and \\tfrac are DIVIDE and FRACTION tokens, and \\sqrt and
    \\sqrt[k] are ROOT tokens with the index 2 or k: the digits of k, with any spaces and tabs, and any number of
    digits. The brace after them is ROOT_GROUP: it opens the group of the number of the root (reals.real_value).
    Else they are BAD, and the brace is (OPEN, None). With fractions, the signs of an absolute value (|, \\vert,
    \\lvert, \\rvert, and | or \\vert after \\left, \\right or \\big) are ABS tokens with their side (bar_side). Else
    they are BAD: a part with an absolute value is not a candidate. A superscript minus and superscript digits give the
    tokens of ^, a minus sign and the number: x⁻¹ is x^-1."""
    if kind == "number":
        return [number_token(value, digits)]
    if kind == "root":
        index = "".join(character for character in value if character.isdecimal())
        group = [ROOT_GROUP if fractions else (OPEN, None)] if value.endswith("{") else []
        return ([(ROOT, digits_value(index) if index else 2)] if fractions else [(BAD, None)]) + group
    if kind == "bar":
        return [(ABS, bar_side(value)) if fractions else (BAD, None)]
    if fractions and kind == "decimal":
        whole, _, part = value.partition(".")
        return [(DECIMAL, (digits_value(whole + part), len(part)))]
    if fractions and kind == "command" and value[1:] in FRACTION_COMMANDS:
        return [FRACTION_COMMANDS[value[1:]]]
    if kind == "letters":
        return [(VARIABLE, letter) for letter in value] if LETTERS.issuperset(value) else [(BREAK, None)]
    if kind == "sized":
        return [(OPEN if value[-1] in "([{" else CLOSE, None)]
    if kind == "command":
        token = command_token(value)
        return [] if token is None else [(token, None)]
    if kind == "negative":
        return [(POWER, "^"), (MINUS, None), number_token(value[1:].translate(SUPERSCRIPTS), digits)]
    if kind == "superscript":
        if digits is not None and len(value) > digits:
            return [(BAD, None)]
        return [(SUPERSCRIPT, digits_value(value.translate(SUPERSCRIPTS)))]
    if kind == "arrow" or kind == "unequal":
        return [(BREAK, None)]
    return [(POWER, value)] if kind == "power" else [(BAD, None)]


VARIABLE_TOKENS = {letter: (VARIABLE, letter) for letter in LETTERS}
POWER_TOKENS = {sign: (POWER, sign) for sign in ("^", "**")}


def braced_fractions(text: str) -> str:
    """The text with each argument of one character of \\frac, \\dfrac and \\tfrac in braces, as in LaTeX: \\frac12
    is \\frac{1}{2}, and \\frac{x}2 is \\frac{x}{2}. An argument is a group in braces or one character, after any
    spaces. A command is not an argument of one character, and \\{ and \\} do not open or close a group. One pass: a
    stack keeps the number of arguments that wait after each open group."""
    pieces, groups, waits, position = [], [], 0, 0
    while True:
        if waits:
            argument = FRACTION_ARGUMENT.match(text, position)
            if argument and argument.group("character"):
                pieces.append(f"{text[position:argument.start('character')]}{{{argument.group('character')}}}")
                position, waits = argument.end(), waits - 1
                continue
            if argument:
                pieces.append(text[position:argument.end()])
                groups.append(waits - 1)
                position, waits = argument.end(), 0
                continue
            waits = 0
        piece = LATEX_PIECE.search(text, position)
        if piece is None:
            pieces.append(text[position:])
            return "".join(pieces)
        pieces.append(text[position:piece.end()])
        position = piece.end()
        if piece.group("fraction"):
            waits = 2
        elif piece.group("brace") == "{":
            groups.append(0)
        elif piece.group("brace"):
            waits = groups.pop() if groups else 0


def tokenize(text: str, digits: int | None = MAX_DIGITS, fractions: bool = False) -> list:
    """The tokens of a text. A word, punctuation and = give the token BREAK, and the math delimiters ($, \\(, \\), \\[,
    \\]) and the backtick ` give no token. A number or a superscript of more than digits digits is BAD: the steps read
    MAX_DIGITS digits or less, and the fail check (digits=None) any number. A division, a decimal number, a root and a
    sign of an absolute value are BAD, and with fractions (the fail check) they are DIVIDE, FRACTION, DECIMAL, ROOT and
    ABS tokens (tokens_of): √, ∛ and ∜ have the index 2, 3 and 4. With fractions, an argument of one character of a
    fraction is a group (braced_fractions). A factorial is BAD in the steps (without_factorials), and with fractions it
    gets its value or it is BAD (factorial_values). The sign != is BREAK. One character, one variable, a number of
    MAX_DIGITS digits or less with no comma, and a power sign are the short paths."""
    if fractions and "frac" in text:
        text = braced_fractions(text)
    tokens = []
    append = tokens.append
    characters = FRACTION_CHARACTER_TOKENS if fractions else CHARACTER_TOKENS
    for match in TOKEN.finditer(text):
        kind = match.lastgroup
        value = match.group(kind)
        if kind == "char":
            token = characters.get(value, (BREAK, None))
            if token is not None:
                append(token)
        elif kind == "letters" and value in VARIABLE_TOKENS:
            append(VARIABLE_TOKENS[value])
        elif kind == "number" and len(value) <= MAX_DIGITS and "," not in value:
            append((NUMBER, int(value)))
        elif kind == "power":
            append(POWER_TOKENS[value])
        else:
            tokens.extend(tokens_of(kind, value, digits, fractions))
    if "!" in text:
        return factorial_values(tokens) if fractions else without_factorials(tokens)
    return tokens


def without_factorials(tokens: list) -> list:
    """The tokens of the steps with no FACTORIAL token. A sign ! directly after a number, a variable, a superscript or
    ")" (FACTOR_ENDS) is a factorial. It is BAD: thus a part with a factorial is not a candidate. An other sign ! is
    punctuation: it cuts the line (BREAK), as in "Wait! I see"."""
    return [token if token[0] != FACTORIAL else (BAD if position and tokens[position - 1][0] in FACTOR_ENDS else BREAK,
                                                 None)
            for position, token in enumerate(tokens)]


def is_exponent_at(tokens: list, position: int) -> bool:
    """The factor at the position is an exponent: it comes directly after ^, or after a sign ** directly after a factor
    (else this ** opens a bold mark, without_bold), maybe with a sign + or - between them."""
    if position and tokens[position - 1][0] in (PLUS, MINUS):
        position -= 1
    if not position or tokens[position - 1][0] != POWER:
        return False
    return tokens[position - 1][1] == "^" or (position > 1 and tokens[position - 2][0] in FACTOR_ENDS)


def is_argument_at(tokens: list, position: int) -> bool:
    """The factor at the position is an exponent (is_exponent_at), the number of a root or the first group of a
    fraction."""
    return is_exponent_at(tokens, position) or (position > 0 and tokens[position - 1][0] in (ROOT, FRACTION))


def constant_value(tokens) -> int | None:
    """The value of the tokens of a group with no variable that the parser reads (parse_tokens), with MAX_DIGITS digits
    or less in each number, else None. One number, also in parentheses, is the short path: ((3)!)! has 2 such groups."""
    if len(tokens) == 1 and tokens[0][0] == NUMBER:
        return tokens[0][1]
    if len(tokens) == 3 and tokens[0][0] == OPEN and tokens[1][0] == NUMBER and tokens[2][0] == CLOSE:
        return tokens[1][1]
    if any(kind == VARIABLE or (kind == NUMBER and value >= NUMBER_LIMIT) for kind, value in tokens):
        return None
    try:
        return merged_polynomial(parse_tokens(tokens)).get((0, 0, 0), 0)
    except (ParseError, ExpressionTooLarge):
        return None


@functools.lru_cache(maxsize=MAX_FACTORIAL + 1)
def factorial(number: int) -> int:
    """The factorial of an integer from 0 to MAX_FACTORIAL, with a cache: a reply can write 1000! many times."""
    return math.factorial(number)


def factorial_values(tokens: list) -> list:
    """The tokens of the fail check with the value of each factorial of an integer from 0 to MAX_FACTORIAL. Its argument
    is a number, or a group in parentheses with no variable that the parser reads (constant_value): 3! is 6, and
    (2 + 1)! is (6). Thus 2(2 + 1)! is 2(6). Each other factorial is BAD: its side gets no check. These forms have 2
    readings: an argument that is an exponent (x^3! is x^(3!) or (x^3)!), the number of a root (√4!) or a group of a
    fraction (\\frac{6}{3}!), and a ! directly after a ! (3!! is a double factorial or (3!)!). A group stops at a BREAK,
    as a part. A group that is not a constant becomes one BAD token: thus each token gets at most one read."""
    found, opens, closed, role, after = [], [], None, None, False
    for kind, value in tokens:
        if kind != FACTORIAL:
            if kind == OPEN:
                previous = found[-1][0] if found else None
                numerator = previous == FRACTION
                argument = is_argument_at(found, len(found)) or (previous == CLOSE and role == "numerator")
                opens.append((len(found), "numerator" if numerator else "argument" if argument else None))
            elif kind == CLOSE:
                closed, role = opens.pop() if opens else (None, "unmatched")
            elif kind == BREAK:
                opens.clear()
            found.append((kind, value))
            after = False
            continue
        last = None if after or not found else found[-1][0]
        if last == NUMBER and not is_argument_at(found, len(found) - 1) and 0 <= found[-1][1] <= MAX_FACTORIAL:
            found[-1] = (NUMBER, factorial(found[-1][1]))
        elif last == CLOSE and role is None:
            argument = constant_value(found[closed + 1:-1])
            if argument is not None and 0 <= argument <= MAX_FACTORIAL:
                found[closed + 1:-1] = [(NUMBER, factorial(argument))]
            else:
                found[closed:] = [(BAD, None)]
        else:
            found.append((BAD, None))
        after = True
    return found


def without_bullet(line: str) -> str:
    """The line with no bullet at its start: "- ", "* ", "• ", "1. " or "2) ", also 2 of them."""
    for _ in range(2):
        found = BULLET.match(line)
        if not found:
            break
        line = line[found.end():]
    return line


def balanced(part: list) -> list:
    """The part with no comment in parentheses: no text up to an unmatched ")", no text from an unmatched "("."""
    start, opens = 0, []
    for position, (kind, _) in enumerate(part):
        if kind == OPEN:
            opens.append(position)
        elif kind == CLOSE and opens:
            opens.pop()
        elif kind == CLOSE:
            start = position + 1
    return part[start:opens[0] if opens else len(part)]


def without_empty_groups(part: list) -> list:
    """The part with no empty parentheses, for example the {} of \\text{} or of \\boxed{}."""
    kept = []
    for token in part:
        if token[0] == CLOSE and kept and kept[-1][0] == OPEN:
            kept.pop()
        else:
            kept.append(token)
    return kept


def trimmed(part: list) -> list:
    """The part with no markdown emphasis (*, **) and no bullet sign • at its 2 ends. Thus • is a product sign only
    between 2 tokens of a part."""
    marks = {(TIMES, "*"), (POWER, "**"), (TIMES, "•")}
    start, end = 0, len(part)
    while start < end and part[start] in marks:
        start += 1
    while end > start and part[end - 1] in marks:
        end -= 1
    return part[start:end]


def without_bold(part: list) -> list:
    """The part with no bold marks of markdown around a term: **x** + x is x + x, and **x**^2 is x^2. A sign ** with no
    number, variable, superscript or ")" directly before it (FACTOR_ENDS) opens a bold mark. The next sign ** directly
    after one of them closes it, and the 2 signs give no token. When a number or "(" comes directly after the sign that
    closes, it can also be a power: the part has 2 readings, thus it is BAD (**x**2). The other signs ** are powers:
    x**2."""
    if BOLD not in part:
        return part
    dropped, opening = set(), None
    for position, token in enumerate(part):
        if token != BOLD:
            continue
        if position == 0 or part[position - 1][0] not in FACTOR_ENDS:
            opening = position
        elif opening is not None:
            if position + 1 < len(part) and part[position + 1][0] in EXPONENT_STARTS:
                return [(BAD, None)]
            dropped.update((opening, position))
            opening = None
    return [token for position, token in enumerate(part) if position not in dropped]


def cleaned(part: list) -> tuple:
    """The tokens of a part with no empty parentheses, no comment in parentheses, no bold marks around a term
    (without_bold) and no markdown emphasis at its 2 ends."""
    return tuple(trimmed(without_bold(balanced(without_empty_groups(part)))))


def candidate(part: list) -> tuple | None:
    """The tokens of a part that can be a polynomial, or None."""
    part = cleaned(part)
    if not part or len(part) > MAX_TOKENS or (BAD, None) in part or not any(k == VARIABLE for k, _ in part):
        return None
    return part


def segments(line: str, bullets: bool = True) -> list[tuple]:
    """The candidate expressions of a line, as tuples of tokens, in their order. With bullets, a bullet at the start of
    the line is not a minus sign (without_bullet). The text after a tag of a reply (steps.after_tag) has no bullet:
    its minus sign is a sign. A cache keeps them for the last CACHED_LINES lines of CACHED_CHARACTERS characters or
    less: a reply that loops repeats its lines."""
    return list(cached_segments(line, bullets) if len(line) <= CACHED_CHARACTERS else line_segments(line, bullets))


@functools.lru_cache(maxsize=CACHED_LINES)
def cached_segments(line: str, bullets: bool = True) -> tuple:
    """line_segments() with a cache."""
    return line_segments(line, bullets)


def line_segments(line: str, bullets: bool = True) -> tuple:
    """The candidate expressions of a line, as a tuple of tuples of tokens (segments)."""
    parts, current = [], []
    for token in tokenize(without_bullet(line) if bullets else line):
        if token[0] == BREAK:
            parts.append(current)
            current = []
        else:
            current.append(token)
    parts.append(current)
    return tuple(found for part in parts if (found := candidate(part)) is not None)


class Parser:
    """A recursive descent parser of the tokens of one expression.

    expression := signs product (("+" | "-") signs product)*
    product := factor ("*" signs factor | factor)*, where an implicit number must come after ")"
    factor := (number | variable | "(" expression ")") (("^" | "**") exponent | superscript)?
    """

    __slots__ = ("tokens", "kinds", "position", "depth")

    def __init__(self, tokens):
        self.tokens, self.kinds, self.position, self.depth = tokens, [k for k, _ in tokens] + [None], 0, 0

    def take(self):
        self.position += 1
        return self.tokens[self.position - 1]

    def expression(self) -> Sum:
        terms = [self.product(self.signs())]
        while self.kinds[self.position] in (PLUS, MINUS):
            terms.append(self.product(self.signs()))
        return sum_of(terms)

    def signs(self) -> int:
        sign = 1
        while self.kinds[self.position] in (PLUS, MINUS):
            sign = -sign if self.take()[0] == MINUS else sign
        return sign

    def product(self, sign: int):
        factors, kinds = [], self.kinds
        sign = self.factor(sign, factors)
        while True:
            kind = kinds[self.position]
            if kind == TIMES:
                self.position += 1
                sign = self.factor(sign * self.signs(), factors)
            elif kind == VARIABLE or kind == OPEN:
                sign = self.factor(sign, factors)
            elif kind == NUMBER:
                if kinds[self.position - 1] != CLOSE:
                    raise ParseError("a number after a factor that is not in parentheses, with no product sign")
                sign = self.factor(sign, factors)
            else:
                return term(sign, factors)

    def factor(self, sign: int, factors: list) -> int:
        """Add the factors of one factor to the product. A variable or a number with no exponent is the short path."""
        kinds, position = self.kinds, self.position
        kind = kinds[position]
        if (kind == VARIABLE or kind == NUMBER) and kinds[position + 1] not in EXPONENT_KINDS:
            if len(factors) >= MAX_FACTORS:
                raise ParseError(f"a product of more than {MAX_FACTORS} factors")
            self.position = position + 1
            value = self.tokens[position][1]
            factors.append(POWERS[value] if kind == VARIABLE else value)
            return sign
        base = self.primary()
        exponent = self.exponent()
        if isinstance(base, Power):
            added = [Power(base.variable, exponent)]
        elif isinstance(base, Sum) and len(base.terms) == 1:
            sign *= base.terms[0].sign ** exponent
            added = base.terms[0].factors * exponent
        else:
            added = [base] * exponent
        if len(factors) + len(added) > MAX_FACTORS:
            raise ParseError(f"a product of more than {MAX_FACTORS} factors")
        factors.extend(added)
        return sign

    def primary(self):
        kind = self.kinds[self.position]
        if kind == NUMBER:
            return self.take()[1]
        if kind == VARIABLE:
            return Power(self.take()[1], 1)
        if kind != OPEN:
            raise ParseError(f"no factor at {kind}")
        self.take()
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise ParseError("too many parentheses in parentheses")
        inner = self.expression()
        if self.kinds[self.position] != CLOSE:
            raise ParseError("a parenthesis is not closed")
        self.take()
        self.depth -= 1
        return inner

    def exponent(self) -> int:
        if self.kinds[self.position] == SUPERSCRIPT:
            value = self.take()[1]
        elif self.kinds[self.position] == POWER:
            self.take()
            value = self.exponent_value()
        else:
            return 1
        if not 1 <= value <= MAX_EXPONENT or self.kinds[self.position] in (POWER, SUPERSCRIPT):
            raise ParseError("the exponent must be an integer from 1 to MAX_EXPONENT, with no power of a power")
        return value

    def exponent_value(self) -> int:
        grouped = self.kinds[self.position] == OPEN
        if grouped:
            self.take()
        if self.kinds[self.position] != NUMBER:
            raise ParseError("the exponent is not a number")
        value = self.take()[1]
        if grouped and self.kinds[self.position] != CLOSE:
            raise ParseError("the exponent is not a number")
        if grouped:
            self.take()
        return value


def parse_tokens(tokens) -> Sum:
    """The expression of the tokens of one candidate. Raise ParseError when it is not a polynomial."""
    reader = Parser(tokens)
    expression = reader.expression()
    if reader.position != len(tokens):
        raise ParseError("tokens after the expression")
    return expression


START, FACTOR, RAISE, AFTER = "start", "factor", "raise", "after"


def exponent_at(tokens, kinds: list, position: int) -> tuple[int, int]:
    """The exponent of a factor at the position (1 when there is none) and the position after it: a superscript, or
    ^ or ** and a number, maybe in parentheses. The exponent can be 0. Raise ParseError for a power of a power."""
    kind = kinds[position]
    if kind == SUPERSCRIPT:
        exponent, position = tokens[position][1], position + 1
    elif kind == POWER:
        grouped = kinds[position + 1] == OPEN
        position += 1 + grouped
        if kinds[position] != NUMBER or (grouped and kinds[position + 1] != CLOSE):
            raise ParseError("the exponent is not a number")
        exponent, position = tokens[position][1], position + 1 + grouped
    else:
        return 1, position
    if kinds[position] in EXPONENT_KINDS:
        raise ParseError("a power of a power")
    return exponent, position


class ZeroDivisor(ParseError):
    """A divisor of the part is 0 at the point, modulo the prime."""


def mixed_number_at(tokens, position: int) -> bool:
    """The FRACTION at the position has a number directly before it and 2 arguments that are numbers: 2\\frac{1}{2} is
    the mixed number 2 + 1/2 or the product 2 * 1/2. An exponent is not such a number: x^2\\frac12 is x^2/2."""
    if position == 0 or tokens[position - 1][0] != NUMBER or (position > 1 and tokens[position - 2][0] == POWER):
        return False
    return [kind for kind, _ in tokens[position + 1:position + 7]] == NUMBER_ARGUMENTS


def fraction_tokens(tokens) -> list:
    """The tokens with each FRACTION and its 2 groups {a}{b} as ((a)/(b)). An argument of one character is a group
    (braced_fractions). The other tokens stay, also the brace of a root (ROOT_GROUP). Raise ParseError when a FRACTION
    has no 2 groups, and for a number directly before a FRACTION of 2 numbers, with no product sign: it has 2 readings
    (mixed_number_at)."""
    if not any(kind == FRACTION for kind, _ in tokens):
        return list(tokens)
    found, roles, waits = [], [], None
    for position, (kind, value) in enumerate(tokens):
        if waits is not None and kind != OPEN:
            raise ParseError("a fraction with no group")
        if kind == FRACTION:
            if waits is not None:
                raise ParseError("a fraction with no group")
            if mixed_number_at(tokens, position):
                raise ParseError("a number before a fraction of 2 numbers is a mixed number or a product")
            waits = "numerator"
        elif kind == OPEN:
            found.extend([(OPEN, None)] * (waits == "numerator") + [(kind, value)])
            roles.append(waits)
            waits = None
        elif kind == CLOSE and roles:
            role = roles.pop()
            found.extend([(CLOSE, None)] * (2 if role == "denominator" else 1))
            if role == "numerator":
                found.append((DIVIDE, None))
                waits = "denominator"
        else:
            found.append((kind, value))
    if waits is not None or any(role is not None for role in roles):
        raise ParseError("a fraction with no group")
    return found


def part_value(tokens, point: dict, prime: int) -> int:
    """The value of the polynomial of the tokens at the point, modulo the prime, by the grammar of Parser with no limit
    of size, and with divisions (part_values). The states: START reads the signs of a product, FACTOR its next factor,
    RAISE the exponent of a factor, AFTER the token after a factor. A stack keeps the sum, the product and the division
    around each open parenthesis. A run of parentheses (( or )) with nothing between them takes one step. A factor
    after / is a divisor: its value goes into the product as its inverse modulo the prime. A decimal number is its
    digits divided by a power of 10. Raise ZeroDivisor when a divisor is 0 at the point."""
    kinds = [kind for kind, _ in tokens] + [None]
    position, stack, total, product, base, state = 0, [], 0, 1, 0, START
    dividing = divided = False
    while True:
        if state is START:
            product, divided = 1, False
            while kinds[position] == PLUS or kinds[position] == MINUS:
                product = -product if kinds[position] == MINUS else product
                position += 1
            state = FACTOR
        elif state is FACTOR:
            kind = kinds[position]
            if kind == NUMBER or kind == VARIABLE:
                value = tokens[position][1]
                base, position, state = (value if kind == NUMBER else point[value]) % prime, position + 1, RAISE
            elif kind == DECIMAL:
                digits, scale = tokens[position][1]
                base = digits * pow(pow(10, scale, prime), -1, prime) % prime
                position, state = position + 1, RAISE
            elif kind == OPEN:
                stack.append((total, product, dividing))
                end = position + 1
                while kinds[end] == OPEN:
                    end += 1
                stack.extend([(0, 1, False)] * (end - position - 1))
                total, position, state, dividing = 0, end, START, False
            else:
                raise ParseError(f"no factor at {kind}")
        elif state is RAISE:
            exponent, position = exponent_at(tokens, kinds, position)
            factor = pow(base, exponent, prime)
            if dividing:
                if factor == 0:
                    raise ZeroDivisor("a divisor is 0 at the point")
                factor = pow(factor, -1, prime)
            product, divided, dividing, state = product * factor % prime, dividing, False, AFTER
        else:
            kind = kinds[position]
            if kind == TIMES or kind == DIVIDE:
                position += 1
                while kinds[position] == PLUS or kinds[position] == MINUS:
                    product = -product if kinds[position] == MINUS else product
                    position += 1
                dividing, state = kind == DIVIDE, FACTOR
            elif kind == VARIABLE or kind == OPEN or kind == NUMBER or kind == DECIMAL:
                if (kind == NUMBER or kind == DECIMAL) and kinds[position - 1] != CLOSE:
                    raise ParseError("a number after a factor that is not in parentheses, with no product sign")
                if divided:
                    raise ParseError("a factor after a divisor with no product sign has 2 readings")
                state = FACTOR
            else:
                total = (total + product) % prime
                if kind == PLUS or kind == MINUS:
                    state = START
                elif not stack:
                    if position != len(tokens):
                        raise ParseError("tokens after the expression")
                    return total
                elif kind != CLOSE:
                    raise ParseError("a parenthesis is not closed")
                else:
                    base = total
                    total, product, dividing = stack.pop()
                    position += 1
                    while total == 0 and product == 1 and not dividing and kinds[position] == CLOSE and stack:
                        total, product, dividing = stack.pop()
                        position += 1
                    state = RAISE


def part_values(tokens, pairs) -> tuple:
    """The values of the polynomial of the tokens of one part at each (point, prime) pair, for the fail check of a reply
    (steps.false_equality). The read has the grammar of Parser and no limit of size: numbers and exponents of any number
    of digits (tokenize with digits=None), the exponent 0, any number of factors and of tokens, and any depth of
    parentheses. It also reads divisions, fractions and decimal numbers (tokenize with fractions=True): a divisor gives
    the inverse of its value modulo the prime. Raise ParseError when the tokens are not a polynomial or a fraction of
    polynomials, and ZeroDivisor when a divisor is 0 at a point."""
    tokens = fraction_tokens(tokens)
    return tuple(part_value(tokens, point, prime) for point, prime in pairs)


def parse(text: str) -> Sum:
    """The expression of a text that holds only one polynomial."""
    tokens = tokenize(text)
    if not tokens or any(kind in (BREAK, BAD) for kind, _ in tokens) or len(tokens) > MAX_TOKENS:
        raise ParseError(f"the text is not one polynomial: {text[:80]!r}")
    return parse_tokens(without_empty_groups(tokens))


def line_expressions(line: str) -> list[Sum]:
    """The expressions of the candidates of a line that the parser reads."""
    found = []
    for tokens in segments(line):
        try:
            found.append(parse_tokens(tokens))
        except ParseError:
            continue
    return found
