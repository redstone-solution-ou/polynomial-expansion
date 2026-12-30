"""The questions of polynomial expansion: the factors, the text, the 2 prompts and the held-out seeds.

The level of a question is its number of factors, from 2 to 5. The set x has the factors x + c. The set xyz has the
factors u + c*v, with u and v 2 different unknowns of x, y and z. In the 2 sets, c is an integer from -9 to 9, and
not 0. The seed of a question sets its factors: random.Random("polynomial_expansion/<set>/<level>/<seed>").

The held-out seeds of a set and a level are the first HELD_OUT_SIZE seeds 0, 1, 2, ... whose products are all
different. held_out_seeds.json holds them with their questions. To write it again from the generator:

    python -m polynomial_expansion --write-held-out-seeds

The prompt asks for one STEP: line for each step in the thinking, then one FINAL ANSWER: line after the thinking. It
gives this format, then an example (a product of 2 factors, with the steps of the solver), then the question. The
example writes the thinking between <think> and </think>, as the chat template of Qwen 3.5 writes it. It does not
have the label "Thinking:", because a model can copy this label and write a "Thinking:" list after </think>, where
the score reads no step. The example has the coefficient 10, thus it is never a question.

The prompt for a Claude model asks only for a format of the reply, and nothing about the thinking: one STEP: line
for each step, then one FINAL ANSWER: line. It gives this format, then an example reply with the steps of the solver
of the same example, then the question.
"""
import functools
import json
import random
from pathlib import Path

from .items import HELD_OUT_SIZE
from .expressions import text
from .parser import parse
from .solver import polynomial, solve

SETS = ("x", "xyz")
LEVELS = (2, 3, 4, 5)
COEFFICIENTS = [c for c in range(-9, 10) if c]
PAIRS = [(u, v) for u in "xyz" for v in "xyz" if u != v]
HELD_OUT_PATH = Path(__file__).with_name("held_out_seeds.json")
EXAMPLES = {"x": "(x + 2)(x - 10)", "xyz": "(x + 3y)(x - 10y)"}
STEP_TAG, ANSWER_TAG = "STEP:", "FINAL ANSWER:"
THINK_START, THINK_END = "<think>", "</think>"
INSTRUCTION = (f"Expand the product. In your thinking, write one {STEP_TAG} line for each step. Each step applies one "
               f"math property and writes the full expression. After your thinking, write the expanded polynomial on "
               f"one {ANSWER_TAG} line.")
CLAUDE_INSTRUCTION = ("Expand the product. Write the reply in this format, with one step of the computation on each "
                      "STEP line. Each step applies one math property and writes the full expression.")
CLAUDE_FORMAT = (f"{STEP_TAG} <one step of the computation>\n{STEP_TAG} <one step of the computation>\n"
                 f"{ANSWER_TAG} <the expanded polynomial>")


def check_group(question_set: str, level: int) -> None:
    """Raise ValueError for a set that is not x or xyz, or a level that is not an integer from 2 to 5."""
    if question_set not in SETS or type(level) is not int or level not in LEVELS:
        raise ValueError(f"the set must be one of {SETS} and the level one of {LEVELS}, not {question_set!r} and "
                         f"{level!r}")


def make_factors(question_set: str, level: int, seed) -> list[tuple[str, int, str]]:
    """The factors (u, c, v) of the question: u + c*v, with v = "" in the set x."""
    check_group(question_set, level)
    rng = random.Random(f"polynomial_expansion/{question_set}/{level}/{seed}")
    factors = []
    for _ in range(level):
        u, v = ("x", "") if question_set == "x" else rng.choice(PAIRS)
        factors.append((u, rng.choice(COEFFICIENTS), v))
    return factors


def factor_text(u: str, c: int, v: str) -> str:
    """The text of the factor u + c*v, for example (x - 2z), (x - y) or (x + 1)."""
    magnitude = str(abs(c)) if abs(c) != 1 or not v else ""
    return f"({u} {'+' if c > 0 else '-'} {magnitude}{v})"


def make_question(question_set: str, level: int, seed) -> str:
    """The text of the question, for example (x - 3)(x - 1)(x - 8) or (x - y)(x - 2z)."""
    return "".join(factor_text(u, c, v) for u, c, v in make_factors(question_set, level, seed))


def product_key(question: str) -> frozenset:
    """The expanded polynomial of a question, as a set of (exponents, coefficient)."""
    return frozenset(polynomial(parse(question)).items())


@functools.cache
def example_lines(question_set: str) -> list[str]:
    """The steps of the solver for the example of the set, from the product to the expanded polynomial."""
    return [text(expression) for expression in solve(parse(EXAMPLES[question_set]))]


def example_steps(question_set: str) -> str:
    """The STEP: lines of the example of the set: one line for each step of the solver after the product."""
    return "\n".join(f"{STEP_TAG} {line}" for line in example_lines(question_set)[1:])


def prompt_text(question_set: str, question: str) -> str:
    """The format, then the example of the set: its STEP: lines between <think> and </think>, then its FINAL ANSWER:
    line. Then the question."""
    thinking = f"{THINK_START}\n{example_steps(question_set)}\n{THINK_END}"
    example = f"Example: {EXAMPLES[question_set]}\n\n{thinking}\n\n{ANSWER_TAG} {example_lines(question_set)[-1]}"
    return f"{INSTRUCTION}\n\n{example}\n\nQuestion: {question}"


def claude_prompt_text(question_set: str, question: str) -> str:
    """The prompt for a Claude model: the format of the reply, then an example reply with the steps of the solver,
    then the question. It asks nothing about the thinking."""
    reply = f"{example_steps(question_set)}\n{ANSWER_TAG} {example_lines(question_set)[-1]}"
    example = f"Example: {EXAMPLES[question_set]}\n\nReply:\n{reply}"
    return f"{CLAUDE_INSTRUCTION}\n\n{CLAUDE_FORMAT}\n\n{example}\n\nQuestion: {question}"


def group_seeds(question_set: str, level: int) -> list[dict]:
    """The held-out seeds of a set and a level: the first seeds whose products are all different."""
    entries, products, seed = [], set(), 0
    while len(entries) < HELD_OUT_SIZE:
        question = make_question(question_set, level, seed)
        if product_key(question) not in products:
            products.add(product_key(question))
            entries.append({"set": question_set, "level": level, "seed": seed, "question": question})
        seed += 1
    return entries


def build_held_out_seeds() -> list[dict]:
    """The held-out seeds of each set and level, with their questions."""
    return [entry for question_set in SETS for level in LEVELS for entry in group_seeds(question_set, level)]


@functools.cache
def held_out_file() -> str:
    """The text of held_out_seeds.json, read once in each process."""
    return HELD_OUT_PATH.read_text(encoding="utf-8")


def held_out_seeds() -> list[dict]:
    """The held-out seeds of held_out_seeds.json, with their questions."""
    return json.loads(held_out_file())


def seeds_json(entries: list[dict]) -> str:
    """The text of held_out_seeds.json: a JSON list with one entry on each line."""
    return "[\n" + ",\n".join(json.dumps(entry) for entry in entries) + "\n]\n"
