"""The step check and the score of polynomial expansion.

score(item, reply) gets the full reply. The item selects the read of the reply. The text of the reply does not
select it:
- The prompt of questions.prompt_text: the reply is the thinking, </think>, then the answer. The steps come only from
  the step lines of the thinking: the text before the first </think> and each later <think> ... </think> block. When
  the reply starts with <think>, after only spaces and new lines, the thinking starts after it (thinking_text). An
  other <think> before the first </think> is text of the thinking: thus a false equality before it fails the reply.
  The answer comes from the last answer line between the last </think> and the next <think>, or the end of the reply.
  Thus the answer never comes from the thinking, and a reply with no </think> gets 0.
- The prompt for a Claude model ("claude": True in the metadata): the steps come from the step lines before the last
  answer line, and the answer from that line. A reply with no answer line gets 0.
The 2 reads use the same tags. The prompts write "STEP:" and "FINAL ANSWER:", and the read accepts more forms.
- A step line starts with the word step in any case, after spaces, a bullet (-, *, •) or **, with an optional
  number, then ":", "." or ")", and an optional ** with a space after it. Thus "Step 1:", "**STEP 2:**" and "- step."
  are step lines. A ** directly before the text opens a bold mark of the text: the step of STEP: **x** + x is x + x.
- An answer line starts with "final answer" in any case, after optional marks (-, *, •, #, >), then ":". When the text
  after the tag has no answer text (no letter and no digit after the removal of the LaTeX commands, for example $$ or
  \\[), the answer comes from the next line that is not empty, if that line has no tag. Thus the answer of
  "FINAL ANSWER: 0" is 0, also before a line with the product, and an empty answer line before a step line gives no
  answer.
- The answer is the text after the last "=" of this text, and it must be the expanded polynomial: only markup can be
  around it ($, `, \\(, \\), \\[, \\], \\boxed, a period at its end, and the emphasis * and ** of markdown). Thus the
  answer of (x - 1)(x + 1) = x^2 - 1 is x^2 - 1. A sign |, a word or a function around the polynomial changes it, or
  can change it: |x^2 - 1|, \\lfloor x^2 - 1 \\rfloor, sin(x^2 - 1), x^2 - 1 (mod 2) and x^2 - 1 = 0 give no answer.
  \\{ and \\} are not markup: \\{x^2 - 1\\} is a set, and it gives no answer.
- The text after a tag has no bullet: a minus sign at its start is a sign, also with a space after it. A bullet before
  the tag, and a bullet at the start of the next line of an empty answer line, are bullets.

A candidate is an expression of a step line (parser.segments). The math delimiters $, \\(, \\), \\[ and \\], and the
backtick ` of markdown, do not change it: $x^2$ - $8x$ is x^2 - 8x. The bold marks of markdown around a term also do
not change it: **x^2** - **8x** is x^2 - 8x (parser.without_bold). A part with an absolute value is not a candidate, as
a part with a root or a fraction: |x^2 - 1| gives no point. A part with a factorial is also not a candidate: a sign !
directly after a number, a variable, a superscript or ")" is a factorial, thus (x^2 - 1)! gives no point. An other
sign ! is punctuation, as in "Wait! I see" (parser.without_factorials). The first step before the candidates is the
question. Each candidate gets one check (moves.py) against the step before it, also on its line:
- wrong: it is not equal to the product. It gets no point, and the next candidate goes to the same step.
- same: a new notation of the step before it. repeated: equal to an earlier step or to the question. No point.
- unreachable: no moves of the solver properties reach it from the step before it (moves.move_count gives None).
  No point.
- unconfirmed: the count found no route to it in its limits (moves.move_count gives the flag False). No point.
- valid or chain: the count found a route to it, and it is the new step before the next candidates.
A step line gets at most one point. The step of a line is its last candidate with a route found (valid). k is the
fewest moves from the step of the lines before it (moves.move_count), on any route. The step gets 1 point and
k - 1 skipped steps. The other candidates with a route found on the line (chain) get no point. Thus a chain of 17
moves on one line gets 1 point and 16 skipped steps. The counts of one reply share one moves.Budget.
The moves from the last valid step to the expanded polynomial are also skipped steps (fewest.fewest). The answer is
never a step. The score is valid steps / (valid steps + skipped steps) for a correct answer, else 0. Thus a reply
with one move on each step line and the expanded polynomial as its last step gets 1 on any route, longer or shorter
than the route of the solver, and a correct answer with no valid step gets 0.
Each count is the count of a route (moves.py). The count of 0 or 1 move and the count of 2 moves of the short search
are the fewest moves. At levels 4 and 5, D* (fewest.py) can be above the fewest moves, and the routes of the
searches need not be the shortest: then a count can be above the fewest moves.

A false equality fails the reply: its score is 0, also with a correct answer. It is an "=" on a step line between 2
expressions that are not equal. The check compares the 2 parts adjacent to the "=": the last part before it and the
first part after it. Thus x, 2*10 = 20, y does not fail. The math delimiters do not change the read of a side: thus
x + $x$ = 2x does not fail, and x + $x$ = $x$ + 2x fails. The bold marks around a term are the same: **x** + x = 3x
fails, and **x** + x = 2x does not.

The check reads each side with no limit of size (parser.part_values): numbers and exponents of any number of digits,
the exponent 0, any number of factors and any depth of parentheses. A different value at a point shows a false
equality. But x and 2x - 1234567891 have the same value at the point. Thus with the same value, the exact polynomials
decide, when the parser of the steps reads each side and each side has MAX_MONOMIALS raw products or less. Else the
values at the points of a hash of the steps decide, modulo the prime of this hash. A true equality never fails, and a
false one passes only when its 2 sides have equal values at these points.

The check also reads fractions and decimal numbers (0.5 and .5): a divisor is the inverse of its value modulo the
prime. As in LaTeX, an argument of \\frac is a group or one character: \\frac12 is 1/2. A side with a root (√, ∛, ∜,
\\sqrt, \\sqrt[k]), a rational or negative exponent (x^(1/2), x^-1) or an absolute value (|x|, \\lvert x \\rvert,
\\left| x \\right|) has no value modulo a prime: the exact check of reals.py decides, with values at real points and
a separation bound. A minus sign and a number directly after ^ are a negative exponent: x^-1 is x^{-1}. A superscript
minus directly before superscript digits is the same: x⁻¹ is x^-1 (parser.tokenize). Thus √4 = 3, x^-1 = x, x⁻¹ = x,
|x| = -1 and ||x| - 1| = |x| - 1 fail the reply, and √4 = 2, x^-1 = 1/x, 2⁻¹ = 0.5 and |x| = √(x^2) do not.

\\lvert, \\left| and \\bigl| open an absolute value, and \\rvert, \\right| and \\bigr| close it: thus
\\lvert x \\rvert + 2\\lvert y \\rvert = -1 fails. The sign | can open or close it. After a sign | that closed one, a
sign | that opens a product shows 2 readings: 2|x| + 3|y| is also 2|3xy|. Thus such a side gets no check. A side in an
other notation gets no check: an exponent that is not a number or a fraction of 2 numbers (x^{1+1}), a power of a
power (x^2^3), a number after a factor with no product sign (x 2), a factor after a divisor with no product sign
(1/2x), a root of a factor with an exponent (√x^2), and a number directly before a fraction of 2 numbers with no
product sign (2\\frac12 is the mixed number 2.5 or the product 1, parser.mixed_number_at). A sign ** that closes a
bold mark and can also be a power has 2 readings too: **x**2 gets no check.

An "=" with a word on one of its 2 sides gets no check: a letter other than x, y and z, after the removal of the LaTeX
commands. Thus 2*10 = 21, x = 2 and x = 2x - 1234567891 fail the reply. A true partial result, for example
x(x - 6) = x^2 - 6x, changes nothing. A step line with a wrong expression and no "=" gets no point and does not fail.
The signs !=, <=, >= and the arrows => and ==> are not equalities (EQUALS): thus 2 != 3 and 3!= 7 do not fail.

The check gives a value to the factorial of an integer from 0 to 1000 (parser.factorial_values). Its argument is a
number, or a group of numbers in parentheses that the parser reads. Thus 3! = 7 and (2 + 1)! = 7 fail the reply,
and 3! = 6, (2 + 1)! = 6 and 0! = 1 do not. A side with an other factorial gets no check, for example x! = 1,
(-1)! = 5 and 1001! = 5. A sign ! directly after an exponent, the number of a root or a group of a fraction has 2
readings, and 2 signs ! too. Thus x^3! = x^6 and 3!! = 3 get no check.

The answer is correct when it is equal to the product and expanded: the solver needs no step from it. The order of
its terms has no effect.

The check reads each candidate only once (by its tokens), thus the score of a reply that loops is fast. It checks the
value of a candidate at a point first (expressions.value), then its expanded polynomial from its form. The fail check
comes first: it keeps the values of its parts, thus the step check does not read a wrong candidate again.
"""
import functools
import re

from . import reals
from .expressions import POINT, PRIME, Sum, canonical, hashed_points, polynomial_value, text, value
from .fewest import fewest
from .moves import Budget, Step, form_polynomial, move_count, step_form
from .parser import (BAD, BREAK, CACHED_CHARACTERS, CACHED_LINES, MAX_TOKENS, VARIABLE, ParseError, ZeroDivisor,
                     cleaned, parse, parse_tokens, part_values, segments, tokenize, trimmed, without_bullet)
from .questions import THINK_END, THINK_START
from .solver import MAX_MONOMIALS, ExpressionTooLarge, expansion, size

EQUALS = re.compile(r"(?<![!<>=])={1,2}(?![=>])")
LATEX_COMMAND = re.compile(r"\\[A-Za-z]+")
WORD_LETTER = re.compile(r"[a-wA-Z]")
ANSWER_TEXT = re.compile(r"[A-Za-z0-9]")
UNDEFINED, REAL = "undefined", "real"
STEP_LINE = re.compile(r"[\s\-*\u2022]*step\s*\d*[\s*]*[:.)](?:\s*\*+(?!\S))?\s*", re.IGNORECASE)
ANSWER_LINE = re.compile(r"[\s\-*\u2022#>]*final\s+answer[\s*]*:[\s*]*", re.IGNORECASE)
ANSWER_MARKUP = re.compile(r"\$|`|\\[()\[\]]|\\boxed(?![A-Za-z])")
SET_BRACE = re.compile(r"\\[{}]")
END_POINT = re.compile(r"\.(?=[\s*]*$)")
BOXED = "\\boxed{"


@functools.lru_cache(maxsize=4096)
def question_facts(question: str) -> tuple[tuple, int, frozenset, tuple]:
    """The product of a question (its expanded polynomial and its value), its solver steps, its variables and its
    canonical form."""
    expression = parse(question)
    steps, expanded = expansion(expression)
    variables = frozenset(v for v, exponent in zip("xyz", map(max, zip(*expanded))) if exponent)
    return (frozenset(expanded.items()), polynomial_value(expanded)), steps, variables, canonical(expression)


def equal_candidate(tokens: tuple, target: tuple) -> tuple[int, Sum] | None:
    """The solver steps and the expression of a candidate that is equal to the product, else None."""
    try:
        expression = parse_tokens(tokens)
        if value(expression) != target[1]:
            return None
        steps, expanded = expansion(expression)
    except (ParseError, ExpressionTooLarge):
        return None
    return (steps, expression) if frozenset(expanded.items()) == target[0] else None


def count_if_equal(tokens: tuple, target: tuple) -> int | None:
    """The solver steps from a candidate that is equal to the product, else None."""
    found = equal_candidate(tokens, target)
    return None if found is None else found[0]


def equal_step(tokens: tuple, target: tuple, reads: dict) -> Step | None:
    """The step of a candidate that is equal to the product, else None. The check of the value at a point comes
    first (reads keeps it, also from read_part). Then the form gives the expanded polynomial (moves.form_polynomial). A
    candidate of more than MAX_MONOMIALS raw products is not a step."""
    known = reads.get(tokens, False)
    if known is None or (known is not False and known != target[1]):
        return None
    try:
        expression = parse_tokens(tokens)
        reads[tokens] = value(expression)
        if reads[tokens] != target[1]:
            return None
        size(expression, MAX_MONOMIALS)
    except ParseError:
        reads[tokens] = None
        return None
    except ExpressionTooLarge:
        return None
    step = Step(expression)
    return step if frozenset(form_polynomial(step.form)) == target[0] else None


def has_only(tokens: tuple, variables: frozenset) -> bool:
    """The candidate has only the variables of the product."""
    return all(value in variables for kind, value in tokens if kind == VARIABLE)


def route(steps: str, question: str, reads: dict | None = None, bullets: bool = True):
    """The check of each candidate of the lines of steps, in their order: (tokens, expression or None, check, moves,
    skipped). check is valid, chain, same (a new notation of the step before it), repeated (an earlier step or the
    question), wrong (not equal to the product), unreachable or unconfirmed (no route found in the limits of the
    search). The last item is the last valid step, or the question. bullets: a bullet at the start of a line is not a
    minus sign (parser.segments). The lines after a step tag have no bullet.

    Each candidate gets its check against the step before it, also on its line. The last of the candidates that pass
    is the step of the line (valid): its moves come from the step of the lines before it, on the shorter of the route
    found and the route of the chain. The other ones are a chain: no point, and each one gives its moves from the
    candidate before it. reads keeps the value of each candidate, also from false_equality() (read_part)."""
    target, _, variables, _ = question_facts(question)
    last = Step(parse(question))
    seen_forms, known, reads, budget = {last.form}, {}, ({} if reads is None else reads), Budget()
    for line in steps.splitlines():
        if not any(letter in line for letter in "xyz"):
            continue
        start, records = last, []
        for tokens in segments(line, bullets):
            if tokens not in known:
                known[tokens] = equal_step(tokens, target, reads) if has_only(tokens, variables) else None
            step = known[tokens]
            if step is None:
                records.append((tokens, None, "wrong", None, 0))
            elif step.form == last.form:
                records.append((tokens, step.expression, "same", 0, 0))
            elif step.form in seen_forms:
                records.append((tokens, step.expression, "repeated", None, 0))
            elif (found := move_count(last, step, budget)) is None:
                records.append((tokens, step.expression, "unreachable", None, 0))
            elif not found[1]:
                records.append((tokens, step.expression, "unconfirmed", None, 0))
            else:
                seen_forms.add(step.form)
                last = step
                records.append((tokens, step.expression, "chain", found[0], 0))
        passed = [position for position, record in enumerate(records) if record[2] == "chain"]
        if passed:
            *chain, final = passed
            moves = sum(records[position][3] for position in passed)
            if chain and (found := move_count(start, last, budget)) is not None and found[1]:
                moves = min(moves, found[0])
            records[final] = records[final][:2] + ("valid", moves, moves - 1)
        yield from records
    yield last.expression


def route_counts(steps: str, question: str, reads: dict | None = None, bullets: bool = True) -> tuple[int, int, Sum]:
    """The valid steps, the skipped steps between them, and the last valid step (or the question). bullets: as in
    route()."""
    valid = skipped = 0
    for record in route(steps, question, reads, bullets):
        if isinstance(record, Sum):
            return valid, skipped, record
        valid, skipped = valid + (record[2] == "valid"), skipped + record[4]
    raise AssertionError("route() ends with the last step")


def valid_steps(steps: str, question: str) -> int:
    """The number of valid steps of the lines of steps: each line of the text is a step line."""
    return route_counts(steps, question)[0]


def last_boxed(reply: str) -> str | None:
    """The text in the last boxed answer of the reply, or None."""
    start = reply.rfind(BOXED)
    if start < 0:
        return None
    depth, begin = 0, start + len(BOXED)
    for position in range(begin, len(reply)):
        depth += {"{": 1, "}": -1}.get(reply[position], 0)
        if depth < 0:
            return reply[begin:position]
    return None


def answer_tokens(answer_text: str) -> tuple | None:
    """The tokens of a boxed answer: the last candidate of the last boxed text before the first <think> of
    answer_text, or None when there is no candidate. It reads a reply that gives its answer in \\boxed{}. The score
    does not use it."""
    boxed = last_boxed(answer_text.partition(THINK_START)[0])
    found = segments(boxed) if boxed is not None else []
    return found[-1] if found else None


def after_tag(line: str, tag: re.Pattern) -> str | None:
    """The text after the tag of a line that starts with the tag, else None."""
    found = tag.match(line)
    return line[found.end():] if found else None


def step_lines(lines: list[str]) -> str:
    """The text after the step tag of each line that starts with it, one on each line."""
    return "\n".join(step for line in lines if (step := after_tag(line, STEP_LINE)) is not None)


def last_answer_line(lines: list[str]) -> int | None:
    """The position of the last line that starts with the answer tag, or None."""
    return next((p for p in reversed(range(len(lines))) if after_tag(lines[p], ANSWER_LINE) is not None), None)


def is_tag_line(line: str) -> bool:
    """The line starts with the step tag or with the answer tag."""
    return after_tag(line, STEP_LINE) is not None or after_tag(line, ANSWER_LINE) is not None


def has_answer_text(text: str) -> bool:
    """The text has a letter or a digit, after the removal of the LaTeX commands. Thus $$, \\[ and \\boxed{ are no
    answer text, and 0 and "none" are."""
    return ANSWER_TEXT.search(LATEX_COMMAND.sub(" ", text)) is not None


def answer_text_tokens(text: str) -> tuple | None:
    """The tokens of the answer of an answer text, or None. The answer is the text after the last "=" (EQUALS), and it
    must be one expression: after the removal of the markup (ANSWER_MARKUP: $, `, \\(, \\), \\[, \\], \\boxed) and of a
    period at its end, its tokens have no break and no bad token, and there are MAX_TOKENS or less. The emphasis * and
    ** of markdown at its 2 ends goes away. Thus a sign | or a word around the polynomial gives no answer: |x^2 - 1|,
    sin(x^2 - 1) and x^2 - 1 (mod 2) are not the expanded polynomial. A brace of a set (SET_BRACE: \\{, \\}) also gives
    no answer: \\{x^2 - 1\\} is a set."""
    last = END_POINT.sub(" ", ANSWER_MARKUP.sub(" ", EQUALS.split(text)[-1])).strip()
    if SET_BRACE.search(last):
        return None
    tokens = tuple(trimmed(tokenize(last)))
    if not tokens or len(tokens) > MAX_TOKENS or any(kind == BREAK or kind == BAD for kind, _ in tokens):
        return None
    return tokens


def answer_line_tokens(lines: list[str], position: int) -> tuple | None:
    """The tokens of the answer of the text after the tag of the answer line (answer_text_tokens), with its sign (no
    bullet). When this text has no answer text (has_answer_text), the answer of the next line that is not empty, if
    that line has no tag (is_tag_line): a bullet at its start is a bullet. None when there is no answer."""
    rest = after_tag(lines[position], ANSWER_LINE)
    if has_answer_text(rest):
        return answer_text_tokens(rest)
    following = next((line for line in lines[position + 1:] if line.strip()), None)
    return None if following is None or is_tag_line(following) else answer_text_tokens(without_bullet(following))


def thinking_text(reply: str) -> str:
    """The thinking of a reply: the text before the first </think>, and the text of each later <think> ... </think>
    block. The chat template of Qwen 3.5 ends the prompt with <think>, thus the reply is thinking from its first
    token. When the reply starts with <think>, after only spaces and new lines, the thinking starts after it. An other
    <think> before the first </think> is text of the thinking. The text between a </think> and the next <think>, and a
    <think> with no </think> after it, are not thinking."""
    first, _, rest = reply.partition(THINK_END)
    stripped = first.lstrip()
    parts = [stripped[len(THINK_START):] if stripped.startswith(THINK_START) else first]
    while True:
        _, start, rest = rest.partition(THINK_START)
        inside, end, after = rest.partition(THINK_END)
        if not start or not end:
            return "\n".join(parts)
        parts.append(inside)
        rest = after


def thinking_parts(reply: str) -> tuple[str, tuple | None] | None:
    """The steps and the answer tokens of a reply to the prompt of questions.prompt_text: the text after the step tag
    of each line of the thinking (thinking_text), and the answer of the last answer line after the last </think>, up
    to a <think> that opens a new thinking part. None for a reply with no </think>."""
    _, end, answer_text = reply.rpartition(THINK_END)
    if not end:
        return None
    answer_lines = answer_text.partition(THINK_START)[0].splitlines()
    last = last_answer_line(answer_lines)
    return (step_lines(thinking_text(reply).splitlines()),
            None if last is None else answer_line_tokens(answer_lines, last))


def tagged_parts(reply: str) -> tuple[str, tuple | None] | None:
    """The steps and the answer tokens of a reply to the prompt for a Claude model: the text after the step tag of
    each line before the last answer line, and the answer of that line. None for a reply with no answer line."""
    lines = reply.splitlines()
    last = last_answer_line(lines)
    return None if last is None else (step_lines(lines[:last]), answer_line_tokens(lines, last))


def reply_parts(item: dict, reply: str) -> tuple[str, tuple | None] | None:
    """The steps and the answer tokens of a reply, or None. The item selects the read: the step lines before the last
    answer line for an item with the prompt for a Claude model, else the step lines of the thinking and the answer
    line after it."""
    return tagged_parts(reply) if item["metadata"].get("claude") else thinking_parts(reply)


def side_parts(text: str) -> list[tuple]:
    """The parts of one side of an equality that keep a token (parser.cleaned), in their order. A minus sign at its
    start stays a sign. The numbers can have any number of digits, and a part can have divisions, fractions and
    decimal numbers (parser.tokenize with digits=None and fractions=True). A cache keeps them for the last sides of
    parser.CACHED_CHARACTERS characters or less, as for parser.segments."""
    return list(cached_side_parts(text) if len(text) <= CACHED_CHARACTERS else text_side_parts(text))


@functools.lru_cache(maxsize=CACHED_LINES)
def cached_side_parts(text: str) -> tuple:
    """text_side_parts() with a cache."""
    return text_side_parts(text)


def text_side_parts(text: str) -> tuple:
    """The parts of one side of an equality (side_parts), as a tuple."""
    parts, current = [], []
    for token in tokenize(text, digits=None, fractions=True):
        if token[0] == BREAK:
            parts.append(current)
            current = []
        else:
            current.append(token)
    parts.append(current)
    return tuple(found for part in parts if (found := cleaned(part)))


def compared_pair(left: str, right: str) -> tuple | None:
    """The 2 parts that an "=" between 2 sides compares: the last part before the "=" and the first part after it.
    None when a side has no part."""
    before, after = side_parts(left), side_parts(right)
    return (before[-1], after[0]) if before and after else None


def has_word(text: str) -> bool:
    """The text has a letter other than x, y and z, after the removal of the LaTeX commands."""
    return WORD_LETTER.search(LATEX_COMMAND.sub(" ", text)) is not None


def hashed_values(expression: Sum, steps: str) -> tuple:
    """The values of an expression at the points of a hash of the steps, modulo the prime of this hash
    (expressions.hashed_points)."""
    prime, points = hashed_points(steps)
    return tuple(value(expression, point, prime) for point in points)


def hashed_part(tokens: tuple, trees: dict, steps: str) -> tuple | None:
    """The values of a part at the points of a hash of the steps, modulo the prime of this hash (hashed_values), by
    parser.part_values, else None. trees keeps these values: thus the memory and the work of the garbage collector stay
    small."""
    if tokens not in trees:
        prime, points = hashed_points(steps)
        try:
            trees[tokens] = part_values(tokens, tuple((point, prime) for point in points))
        except ParseError:
            trees[tokens] = None
    return trees[tokens]


def read_part(tokens: tuple, reads: dict) -> tuple:
    """The value at a point (expressions.value) of a part, and its expression of the parser of the steps
    (parser.parse_tokens) when this call reads it, False when this parser cannot read it, else None. reads keeps the
    values, also for the step check after the fail check (equal_step): thus a part gets only one read. A part that this
    parser cannot read gets its value from parser.part_values, or UNDEFINED when a divisor of the part is 0 at the
    point. A part that part_values cannot read gets REAL: only the real check reads it (reals.real_differs), for
    example a part with a root."""
    found = reads.get(tokens, False)
    if found is not False:
        return found, None
    try:
        expression = parse_tokens(tokens)
    except ParseError:
        try:
            reads[tokens] = part_values(tokens, ((POINT, PRIME),))[0]
        except ZeroDivisor:
            reads[tokens] = UNDEFINED
        except ParseError:
            reads[tokens] = REAL
        return reads[tokens], False
    reads[tokens] = value(expression)
    return reads[tokens], expression


def exact_reading(tokens: tuple, expression, steps: str) -> tuple | None:
    """For a part that the parser of the steps reads (expression from read_part, or parser.parse_tokens when it is
    None): (True, its form (moves.step_form)) when it has MAX_MONOMIALS raw products or less (solver.size), else (False,
    its values at the points of a hash of the steps (hashed_values)). None when this parser cannot read the part."""
    if expression is False:
        return None
    if expression is None:
        try:
            expression = parse_tokens(tokens)
        except ParseError:
            return None
    try:
        size(expression, MAX_MONOMIALS)
    except ExpressionTooLarge:
        return False, hashed_values(expression, steps)
    return True, step_form(expression)


def is_false(pair: tuple, reads: dict, trees: dict, steps: str, budget: reals.Budget) -> bool:
    """True when the 2 parts of the pair are not equal. Different values at a point show a false equality. With equal
    values, the exact polynomials decide when each part has MAX_MONOMIALS raw products or less: 2 different polynomials
    can have the same value at the point, for example x and 2x - 1234567891. Else the values at the points of a hash of
    the steps decide, modulo the prime of this hash (hashed_values). 2 equal polynomials have equal values at each
    point, thus a true equality never fails. A crafted equality cannot know these points and this prime. 2 parts with
    the same tokens or the same form are equal. A part with a division has the values of a fraction of polynomials: 2
    equal fractions also have equal values at each point where their divisors are not 0. When a divisor is 0 at the
    point (UNDEFINED), the hashed points decide, and a divisor that is 0 there too (a divisor 0) gives no check. When
    only the real check reads a part (REAL), it decides (reals.real_differs, with the budget), and a part that it
    cannot read gives no check. trees: the dict of hashed_part."""
    (first_value, first_expression), (second_value, second_expression) = (read_part(part, reads) for part in pair)
    if first_value is None or second_value is None or pair[0] == pair[1]:
        return False
    if REAL in (first_value, second_value):
        try:
            return reals.real_differs(pair, steps, budget)
        except ParseError:
            return False
    if first_value != second_value and UNDEFINED not in (first_value, second_value):
        return True
    found = [exact_reading(part, expression, steps) for part, expression in zip(pair, (first_expression,
                                                                                       second_expression))]
    if all(reading is not None and reading[0] for reading in found):
        forms = [reading[1] for reading in found]
        return forms[0] != forms[1] and form_polynomial(forms[0]) != form_polynomial(forms[1])
    hashed = [reading[1] if reading is not None and not reading[0] else hashed_part(part, trees, steps)
              for part, reading in zip(pair, found)]
    return None not in hashed and hashed[0] != hashed[1]


def false_equality(steps: str, reads: dict | None = None) -> bool:
    """True when a step line has "=" between 2 parts that are not equal (compared_pair, is_false). An "=" with a word
    on one of its 2 sides gets no check. reads keeps the value of each part (read_part)."""
    known, trees, budget = ({} if reads is None else reads), {}, reals.Budget()
    for line in steps.splitlines():
        sides = EQUALS.split(line)
        for left, right in zip(sides, sides[1:]):
            if has_word(left) or has_word(right):
                continue
            pair = compared_pair(left, right)
            if pair is not None and is_false(pair, known, trees, steps, budget):
                return True
    return False


def check_reply(item: dict, reply: str) -> dict:
    """The valid steps, the skipped steps, the solver steps of the question, the check of the answer, the fail of a
    false equality and the score of a reply."""
    question = item["metadata"]["question"]
    target, total, _, _ = question_facts(question)
    parts = reply_parts(item, reply)
    if parts is None:
        return {"valid_steps": 0, "skipped_steps": 0, "solver_steps": total, "correct": False, "failed": False,
                "score": 0.0}
    steps, tokens = parts
    reads = {}
    failed = false_equality(steps, reads)
    valid, skipped, last = route_counts(steps, question, reads, bullets=False)
    skipped += fewest(last)
    correct = tokens is not None and count_if_equal(tokens, target) == 0
    result = valid / (valid + skipped) if correct and valid and not failed else 0.0
    return {"valid_steps": valid, "skipped_steps": skipped, "solver_steps": total, "correct": correct,
            "failed": failed, "score": result}


def score(item: dict, reply: str) -> float:
    """valid steps / (valid steps + skipped steps) for a correct answer and no false equality, else 0."""
    return check_reply(item, reply)["score"]


def trace_record(tokens: tuple, target: tuple, check: str, moves: int | None, skipped: int) -> dict:
    """The text of a candidate, its solver steps when it is equal to the product, and its check."""
    try:
        expression = text(parse_tokens(tokens))
    except ParseError:
        expression = None
    return {"expression": expression, "remaining": count_if_equal(tokens, target), "moves": moves, "check": check,
            "skipped": skipped, "valid": check == "valid", "answer": check == "answer"}


def step_trace(item: dict, reply: str) -> list[dict]:
    """Each candidate of the steps, then the answer: its text, its solver steps when it is equal to the product, its
    moves from the step before it, its check and its skipped steps. A record for each candidate, also when it occurs
    again. For the answer: the fewest moves from the last valid step to the expanded polynomial. For a reader of the
    replies."""
    question = item["metadata"]["question"]
    target = question_facts(question)[0]
    steps, tokens = reply_parts(item, reply) or ("", None)
    records, last = [], parse(question)
    for record in route(steps, question, bullets=False):
        if isinstance(record, Sum):
            last = record
            break
        candidate, _, check, moves, skipped = record
        records.append(trace_record(candidate, target, check, moves, skipped))
    if tokens is not None:
        to_the_end = fewest(last)
        records.append(trace_record(tokens, target, "answer", to_the_end, to_the_end))
    return records
