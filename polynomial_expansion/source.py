"""The polynomial expansion source: its items, its held-out items and its training source.

An item has the prompt of questions.prompt_text, the expanded polynomial as its reference, and the metadata set,
level, seed, question and solver_steps. A training source never gives a question with the product of a held-out
question of its set and level.

An item for a Claude model has the prompt of questions.claude_prompt_text, and also "claude": True in its metadata.
Never send the prompt of questions.prompt_text to a Claude model: it asks the model to think in a given way. Each
script that sends it calls claude_guard.refuse_claude_model first.
"""
import functools
from collections.abc import Sequence

from .items import make_item, mark_held_out, user_prompt
from .expressions import polynomial_text
from .parser import parse
from .questions import check_group, claude_prompt_text, held_out_seeds, make_question, product_key, prompt_text
from .solver import expansion

NAME = "polynomial_expansion"
CONFIG_KEYS = {"claude", "level", "set"}
MAX_ATTEMPTS = 1000


def question_item(question_set: str, level: int, seed, *, claude: bool = False) -> dict:
    """The item of the question of a set, a level and a seed. claude: the item for a Claude model."""
    question = make_question(question_set, level, seed)
    steps, expanded = expansion(parse(question))
    metadata = {"set": question_set, "level": level, "seed": seed, "question": question, "solver_steps": steps}
    prompt = (claude_prompt_text if claude else prompt_text)(question_set, question)
    return make_item(NAME, f"{question_set}/{level}/{seed}", user_prompt(prompt), polynomial_text(expanded),
                     {**metadata, "claude": True} if claude else metadata)


def checked_config(config: dict | None) -> tuple[int | None, str | None, bool]:
    """The level, the set and the key claude of a config of the held-out items. Each key is optional."""
    config = dict(config or {})
    if not set(config) <= CONFIG_KEYS:
        raise ValueError(f"the config of the held-out items takes only the keys {sorted(CONFIG_KEYS)}, not {config}")
    level, question_set, claude = config.get("level", 2), config.get("set", "x"), config.get("claude", False)
    check_group(question_set, level)
    if type(claude) is not bool:
        raise ValueError(f"the key claude of the config must be true or false, not {claude!r}")
    return config.get("level"), config.get("set"), claude


def held_out_items(config: dict | None = None) -> list[dict]:
    """The held-out items of the config {"level": 2 to 5, "set": "x" or "xyz", "claude": true or false}: 50 for each
    level and set. With "claude": true, the items have the prompt for a Claude model."""
    level, question_set, claude = checked_config(config)
    return [mark_held_out(question_item(e["set"], e["level"], e["seed"], claude=claude)) for e in held_out_seeds()
            if level in (None, e["level"]) and question_set in (None, e["set"])]


@functools.cache
def held_out_products(question_set: str, level: int) -> frozenset:
    """The products of the held-out questions of a set and a level."""
    return frozenset(product_key(e["question"]) for e in held_out_seeds()
                     if (e["set"], e["level"]) == (question_set, level))


class PolynomialExpansionSource(Sequence):
    """The `size` questions of one set and level from a seed. The source makes each question when a caller asks for it.

    Item i is the question of the seed "<seed>/<i>". When its product is the product of a held-out question, item i
    is the question of the seed "<seed>/<i>/<attempt>", for attempt = 1, 2, ...
    """

    def __init__(self, question_set: str, level: int, seed: int, size: int):
        check_group(question_set, level)
        self.question_set, self.level, self.seed, self.size = question_set, level, seed, size
        self.held_out = held_out_products(question_set, level)

    def __len__(self) -> int:
        return self.size

    def question_seed(self, index: int) -> str:
        """The seed of item index: the first seed whose question does not have a held-out product."""
        for attempt in range(MAX_ATTEMPTS):
            seed = f"{self.seed}/{index}" + (f"/{attempt}" if attempt else "")
            if product_key(make_question(self.question_set, self.level, seed)) not in self.held_out:
                return seed
        raise ValueError(f"no question of {self.question_set}/{self.level}/{self.seed}/{index} is a training question")

    def __getitem__(self, index: int) -> dict:
        if not 0 <= index < self.size:
            raise IndexError(index)
        return question_item(self.question_set, self.level, self.question_seed(index))
