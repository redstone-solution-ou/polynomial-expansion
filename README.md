# Polynomial expansion

A model expands a product of 2 to 5 factors step by step, for example (x - 3)(x - 1)(x - 8). The package checks each
step of the reply and gives a score from 0 to 1. It is a benchmark and an RL environment for language models:

- The benchmark: 400 frozen questions, 50 for each set and level, and a command that tests a model through an
  OpenAI-compatible endpoint.
- The RL environment: a training source that never gives a held-out question, and a reward function for a GRPO
  trainer.

The scores of one model are in [doc/scores.md](doc/scores.md).

## Install

The package needs Python 3.10 or newer, and only the standard library.

```bash
pip install "git+https://github.com/redstone-solution-ou/polynomial-expansion"
```

With no install, the package also imports from the root of a clone of the repository.

## Score a reply

```python
from polynomial_expansion import check_reply, held_out_items

item = held_out_items({"level": 2, "set": "x"})[0]
print(item["metadata"]["question"])
reply = "STEP: x(x + 7) - 2(x + 7)\nSTEP: x^2 + 5x - 14\n</think>\n\nFINAL ANSWER: x^2 + 5x - 14"
print(check_reply(item, reply))
```

The output:

```
(x - 2)(x + 7)
{'valid_steps': 2, 'skipped_steps': 4, 'solver_steps': 6, 'correct': True, 'failed': False, 'score': 0.3333333333333333}
```

The answer is correct, but the second step skips 4 steps of the solver. Thus the score is 2 / (2 + 4).
`item["prompt"]` holds the chat messages to send to the model. [How it works](#how-it-works) gives the rules.

## Test a model

```bash
export OPENAI_API_KEY=<the key of the endpoint>
python -m polynomial_expansion.benchmark --base-url http://localhost:8000/v1 --model Qwen/Qwen3.5-0.8B \
    --limit 50 --out results.json
```

The command sends the prompt of each frozen item to the endpoint, scores each reply, and writes `results.json`: the
settings, the counts, the summary and one record for each item. It prints the counts and the summary. These are the
options:

- `--set x` or `--set xyz`, and `--level 2` to `--level 5`: test only the items of this set or level.
- `--limit N`: test only the first N items.
- `--max-tokens N`: the token limit of each reply.
- `--api-key-env NAME`: the environment variable with the key. The default is `OPENAI_API_KEY`.
- `--claude`: send the prompt for a Claude model (see below).

The score reads the steps in the thinking. When the endpoint gives the thinking in a separate field
(`reasoning_content` or `reasoning`), the reply becomes the thinking, `</think>`, then the answer.

The prompt asks the model to think in a given way: one `STEP:` line for each step. Never send this prompt to a Claude
model. The command refuses a model name with claude, anthropic, opus, sonnet, haiku or fable. With `--claude`, the
command sends the prompt for a Claude model. This prompt asks only for a format of the reply.

To test a model through another harness, give `benchmark.run_item(item, session)` a session object. Its method
`send(text)` gives an object with `text` and `usage`. `benchmark.run_items(items, open_session, call_errors)` records
an exception of `call_errors` as an error, never as a score. `benchmark.summarize(results)` gives the mean score, the
share of correct answers and the share of false equalities, for all items and for each set and level.

## Train a model

`PolynomialExpansionSource(set, level, seed, size)` gives `size` training items of one set and level. It never gives
the product of a held-out question. `rl.grpo_row(item)` gives the row of an item for a GRPO trainer. `rl.reward` has
the signature that the GRPO trainer of [TRL](https://github.com/huggingface/trl) calls: the prompts, the completions,
and one list for each column of the rows.

```python
from polynomial_expansion import PolynomialExpansionSource
from polynomial_expansion.rl import grpo_row, reward

source = PolynomialExpansionSource("x", level=3, seed=0, size=1000)
rows = [grpo_row(item) for item in source]
answer = source[0]["reference"]
completion = f"STEP: {answer}\n</think>\n\nFINAL ANSWER: {answer}"
print(reward(prompts=[rows[0]["prompt"]], completions=[completion], question=[rows[0]["question"]]))
```

The output is `[0.06666666666666667]`: the answer is correct, but its one step skips 14 moves.

With TRL and its `datasets` package (the package does not install them):

```python
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

trainer = GRPOTrainer(model="Qwen/Qwen3.5-0.8B", reward_funcs=reward, train_dataset=Dataset.from_list(rows),
                      args=GRPOConfig(output_dir="grpo"))
trainer.train()
```

Give the reward the full completion, with the thinking and `</think>`. The chat template of Qwen 3.5 ends the prompt
with `<think>`, thus the completion starts in the thinking.

## Run the tests

```bash
pip install ".[test]"
python -m pytest
```

The tests need pytest and sympy. They take approximately 1 minute.

## How it works

The package makes each question ([`polynomial_expansion/`](polynomial_expansion/__init__.py)). A question is a product of 2 to 5 factors. The number of factors is the level of the question. The model expands the product step by step in its thinking, then it writes the expanded polynomial. A Claude model writes the steps in its reply (see [The prompt](#the-prompt)).

| Set | Factor | Example |
|---|---|---|
| `x` | x + c | (x - 3)(x - 1)(x - 8) |
| `xyz` | u + c·v, with u and v 2 different unknowns of x, y and z | (x - y)(x - 2z) |

In the 2 sets, c is an integer from -9 to 9, and not 0. The seed of a question sets its factors: `random.Random("polynomial_expansion/<set>/<level>/<seed>")`.

### The prompt

The prompt is one user message in 3 parts:

1. The format. The thinking has one `STEP:` line for each step. Each step applies one math property and writes the full expression. After the thinking, one `FINAL ANSWER:` line gives the expanded polynomial.
2. An example: a product of 2 factors, the steps of the solver between `<think>` and `</think>`, each on a `STEP:` line, then the `FINAL ANSWER:` line. The example of the set `x` is (x + 2)(x - 10), and the example of the set `xyz` is (x + 3y)(x - 10y).
3. The question.

The coefficient 10 is not in the questions, thus an example is never a question. This is the example of the set `x`:

```
Example: (x + 2)(x - 10)

<think>
STEP: x(x - 10) + 2(x - 10)
STEP: x*x - 10x + 2(x - 10)
STEP: x^2 - 10x + 2(x - 10)
STEP: x^2 - 10x + 2x - 2*10
STEP: x^2 - 10x + 2x - 20
STEP: x^2 - 8x - 20
</think>

FINAL ANSWER: x^2 - 8x - 20
```

The chat template of Qwen 3.5 ends the prompt with `<think>`, thus the reply starts in the thinking. The example writes the thinking as this template writes it. It does not have the label `Thinking:`. With this label, a model can copy it and write a `Thinking:` list after `</think>`, where the score reads no step.

A Claude model gets a different prompt: `question_item(set, level, seed, claude=True)`, or `"claude": true` in the config of the held-out items. This prompt asks only for a format of the reply, and nothing about the thinking. It also has 3 parts:

1. The format: one `STEP:` line for each step of the computation, then one `FINAL ANSWER:` line with the expanded polynomial. Each step applies one math property and writes the full expression.
2. An example reply: the steps of the solver of the same example, each on a `STEP:` line, then the `FINAL ANSWER:` line.
3. The question.

This is the example reply of the set `x`:

```
STEP: x(x - 10) + 2(x - 10)
STEP: x*x - 10x + 2(x - 10)
STEP: x^2 - 10x + 2(x - 10)
STEP: x^2 - 10x + 2x - 2*10
STEP: x^2 - 10x + 2x - 20
STEP: x^2 - 8x - 20
FINAL ANSWER: x^2 - 8x - 20
```

### The solver

The solver expands a product step by step. Each step applies one math property at one place:

- the product of 2 numbers (3*8 = 24), or of 2 powers of one variable (x^2*x = x^3)
- the sum of 2 like terms (8x + 24x = 32x), and the removal of a term with the factor 0
- distributivity: a sum in a product goes over the other factors of the product.

The first step distributes the first factor over the product of the other factors. These are the first 4 lines of the 17 steps of (x - 3)(x - 1)(x - 8) (`SOLUTION` in [`tests/test_solver.py`](tests/test_solver.py)):

```
(x - 3)(x - 1)(x - 8)
x(x - 1)(x - 8) - 3(x - 1)(x - 8)
x*x(x - 8) - x(x - 8) - 3(x - 1)(x - 8)
x^2(x - 8) - x(x - 8) - 3(x - 1)(x - 8)
```

The order of the steps is in the docstring of [`solver.py`](polynomial_expansion/solver.py). Some changes are only notation, and they are not steps. These changes are a factor 1, a sum of one term in parentheses, and the order of the factors or of the terms. Thus x*1, x*3 and +(x - 1) are equal to x, 3x and x - 1, with no step.

`solver.remaining(expression)` gives the number of solver steps from any expression to its expanded polynomial. It counts with a formula on the expression, with no loop over the steps. A test checks on 200 random expressions that each solver step decreases this count by 1.

| Level | Solver steps of the held-out questions, set `x` | Solver steps of the held-out questions, set `xyz` |
|---|---|---|
| 2 | 4 to 7, mean 5.9 | 4 to 7, mean 5.6 |
| 3 | 14 to 20, mean 18.4 | 14 to 23, mean 18.3 |
| 4 | 38 to 49, mean 45.3 | 40 to 59, mean 47.9 |
| 5 | 85 to 109, mean 102.6 | 99 to 127, mean 115.9 |

### The score

`score(item, reply)` gets the full reply: the thinking, `</think>`, then the answer.

- A step is an expression in a step line of the thinking. The thinking is the text before the first `</think>`, and the text of each later `<think> ... </think>` block. The other lines of the thinking give no step. A step line between a `</think>` and the next `<think>`, or after a `<think>` with no `</think>`, gives no step.
- The chat template of Qwen 3.5 ends the prompt with `<think>`, thus the reply is thinking from its first token. When the reply starts with `<think>`, with only spaces and new lines before it, the thinking starts after this `<think>`. An other `<think>` before the first `</think>` is text of the thinking. Thus a false equality before it fails the reply, and a valid step before it gives its point.
- The answer comes from the last answer line between the last `</think>` and the next `<think>`, or the end of the reply. Thus the answer never comes from the thinking. A `\boxed{}` with no answer line gives no answer.
- When the text after the tag of the answer line has no answer text, the answer comes from the next line that is not empty. That line must have no tag. No answer text is no letter and no digit, after the removal of the LaTeX commands, for example `$$`, `\[` or `\boxed{`. Thus an empty answer line before a step line gives no answer. The answer of `FINAL ANSWER: 0` is 0, also before a line with the product.
- The answer is the text after the last `=` of this text. It must be the expanded polynomial, with only markup around it. The markup is `$`, `` ` ``, `\(`, `\)`, `\[`, `\]`, `\boxed`, a period at the end, and the `*` and `**` of markdown. Thus `FINAL ANSWER: (x - 1)(x + 1) = x^2 - 1` and `FINAL ANSWER: $\boxed{x^2 - 1}$.` give the answer x^2 - 1.
- A sign `|`, a word or a function around the polynomial changes it, or can change it. Thus these answers to (x - 1)(x + 1) are not correct: `|x^2 - 1|`, `\lfloor x^2 - 1 \rfloor`, `sin(x^2 - 1)`, `x^2 - 1 (mod 2)`, `x^2 - 1 (expanded)` and `x^2 - 1 = 0`. The braces `\{` and `\}` of a set are also not markup: `\{x^2 - 1\}` is not correct.
- The answer is correct when it is equal to the product and expanded: the solver needs no step from it. The order of its terms has no effect.
- A reply with no `</think>` gets 0.

For an item for a Claude model, the score reads the format of its prompt. The item selects this read. The text of the reply does not select it:

- A step is an expression in a step line before the last answer line. The other lines give no step.
- The answer comes from the last answer line. The read of a Claude reply does not use `</think>`.
- A reply with no answer line gets 0. The other rules are the same as above.

The prompts write the tags `STEP:` and `FINAL ANSWER:`. The read accepts more forms.

- A step line starts with the word step in any case, after spaces, a bullet (`-`, `*`, `•`) or `**`. Then come an optional number, `:`, `.` or `)`, and an optional `**` with a space after it. Thus `Step 1:`, `STEP 1:`, `*   Step 1:`, `**Step 1:**`, `Step 1.` and `STEP:` are step lines. `STEPS:`, `Step one:` and `Then STEP:` are not. A `**` directly before the text opens a bold mark of the text: the step of `STEP: **x** + x` is x + x.
- An answer line starts with "final answer" in any case, after optional marks (`-`, `*`, `•`, `#`, `>`), then `:`. Thus `Final answer:`, `**Final Answer:**` and `### Final Answer:` are answer lines. `FINAL ANSWER` with no colon and `The final answer:` are not.
- The text after a tag has no bullet: a minus sign at its start is a sign, also with a space after it. Thus `FINAL ANSWER: - 24 + 35x - 12x^2 + x^3` is a correct answer to (x - 3)(x - 1)(x - 8). A bullet before the tag is a bullet. On the next line of an empty answer line, a bullet at the start of the line is a bullet. This is the rule of each line.

The step check counts the moves of each step ([`moves.py`](polynomial_expansion/moves.py)).

- A move applies one math property of the solver at one place, in any order. The properties are these:
  - The product of 2 numbers, or of 2 powers of one variable.
  - The sum of 2 like monomials, or the removal of a term with the factor 0.
  - Distributivity: a sum in a product goes over a part of the other factors of the product, with the sign or not.
- Thus (x + 2)(x - 3)(x + 4) = (x(x - 3) + 2(x - 3))(x + 4) is one move. The distribution of the larger sum first is also one move.
- The notation rules of the solver are not moves (see [The solver](#the-solver)). Also, 0x and 0 have the same form: a term with the factor 0 has no other form.
- The first step before the steps is the question. Each expression of a step line gets a check. The check compares it with the step before it, also with an earlier expression of its line.
  - An expression that is not equal to the product gets no point. The next expression goes to the same step before it.
  - A new notation of the step before it, an earlier step and the question get no point.
  - An expression that no moves reach from the step before it gets no point. Examples are a number that a step splits (-24 = -23 - 1, 6x = 2*3x), a factorization and a step back. A change of the signs of 2 sums at once is also an example. A sum of value 0 is an example too, because a move never makes it from sums that are not 0. Thus x^2 - 1 + x(1 - 1) gets no point for (x - 1)(x + 1).
  - An expression with no route found in the limits of the count gets no point (`unconfirmed`, see below).
  - Else the count found a route to it, and it is the new step before the next expressions.
- A step line gets at most one point. The step of a line is its last expression that moves reach. It gets 1 point and k - 1 skipped steps, with k the fewest moves from the step of the lines before it, on any route. The other expressions that moves reach on the line get no point. For example, (x + 1)(x + 8)(x - 1)(x + 2) has D\* = 17 (see below). On one line, a route of 17 moves from it gets 1 point and 16 skipped steps.
- The moves from the last valid step to the expanded polynomial are also skipped steps. The answer is never a step.
- The score is valid steps / (valid steps + skipped steps) for a correct answer, else 0. Thus a reply with one move on each step line gets 1 on any route, longer or shorter than the route of the solver. Its last step must be the expanded polynomial. A reply of 15 lines to `x/3/0` gets 1, and the solver needs 19 steps. A correct answer with no valid step gets 0.
- Example: (x - 3)(x - 1)(x - 8), then (x^2 - 4x + 3)(x - 8) as the first step. This step takes 5 moves: it gets 1 point and 4 skipped steps.
- A false equality fails the reply: its score is 0, also with a correct answer. The rules of the check are these:
  - A false equality is an `=` on a step line between 2 expressions that are not equal. The check compares the 2 parts adjacent to the `=`: the last part before it and the first part after it. Thus these lines fail the reply: 2*10 = 21, x = 2, x^2 - 8x = 2*10. The line x, 2*10 = 20, y does not fail.
  - The math delimiters and the backtick of markdown do not change the read of a side (see [The parser](#the-parser)). Thus `x + $x$ = 2x` and `$x \cdot x$ + $2x$ = $x^2 + 2x$` do not fail. `x + $x$ = 3x` fails the reply.
  - The bold marks of markdown around a term also do not change the read of a side. Thus `**x** + x = 3x` and `**2** + 3 = 6` fail the reply, and `**x** + x = 2x` does not fail. A side with a sign `**` that can be a power and a bold mark gets no check, for example `**x**2`.
  - The check reads each side with no limit of size (`parser.part_values`). It reads numbers and exponents of any number of digits, and the exponent 0. It also reads any number of factors and of tokens, and any depth of parentheses: a loop with a stack reads them, not a recursion. Thus x\*x\*...\*x (25 factors) = 2 and x = x + 12345678901234567890 fail the reply. Also x^0 = 2 fails, and x in 21 or 5,000 parentheses, then = 2.
  - The check also reads fractions and decimal numbers. Examples are `/`, `÷`, `\div`, `\frac{a}{b}`, `\dfrac`, `\tfrac`, 0.5 and .5. A divisor gives the inverse of its value modulo the prime, at each point of the check. Thus x/2 = x and 0.5x = x fail the reply, and x/2 + x/2 = x and .5x = x/2 do not fail. 2 equal fractions have equal values at each point where their divisors are not 0.
  - As in LaTeX, an argument of `\frac` is a group in braces or one character. Thus `\frac12` is 1/2, and `\frac12 = 1` fails the reply.
  - A side with a number directly before `\frac`, `\dfrac` or `\tfrac` with 2 arguments that are numbers gets no check. It has 2 readings: a mixed number or a product. Here, a number has only digits. Thus `2\frac{1}{2} = \frac{5}{2}`, `2\frac12 = 1` and `2 \frac{1}{2} = 2.5` do not fail. A product sign or an exponent before `\frac`, or an argument that is not a number, gives a product. Thus `2 \cdot \frac{1}{2} = 2`, `x^2\frac12 = x^2` and `2\frac{x}{2} = 2x` fail the reply.
  - When a divisor is 0 at the first point, the points of the hash decide. Thus x/(x - 1234567891) = 2 fails, and (x^2 - 1234567891^2)/(x - 1234567891) = x + 1234567891 does not fail. A divisor 0, for example in x/0, gives no check.
  - A side with a root or a rational exponent has no value modulo a prime. Examples are x^(1/2), x^{-2/3}, x^0.5, x^-1, `√`, `∛`, `∜`, `\sqrt{a}` and `\sqrt[k]{a}`. The exact check of `reals.py` decides. The rules of the exact check are these:
    - It takes the values of the 2 sides at real points. These values are intervals of decimal numbers with outward rounding. Each variable has 3 values from a hash of the step lines, and the check uses each value with the 2 signs. One value is from 1 to 2, one is from 100 to 1000, and one is from 0.01 to 0.1.
    - An interval of the difference with no 0 shows a false equality. An interval with 0 that is narrower than the separation bound shows that the difference is 0 at the point. A difference that is not 0 is at least 1 / (u^(D - 1) l) (Burnikel, Fleischer, Mehlhorn and Schirra, 2000). u and l come from the numbers and the operations of the 2 sides. D is the product of the indices of their different roots.
    - Else the check takes more digits, from 50 up to 3,200 (`MAX_REAL_DIGITS`). An even root of a negative number or a divisor 0 gives no check at its point.
    - Thus √4 = 3, √2 = 1.41421356 and √(x^2 + 1/10^100) = x fail the reply. √4 = 2, (x + √2)(x - √2) = x^2 - 2 and √(10^60 + 1) - 10^30 = 1/(√(10^60 + 1) + 10^30) do not fail. A true equality never fails.
    - √(x^2) = x fails the reply, because √(x^2) = |x|: the points with x < 0 show it. Also √(x^2y^2) = xy fails.
    - A minus sign and a number directly after `^` are a negative exponent: x^-1 is x^{-1}. Thus x^-1 = x and 2^-1 = 2 fail the reply, also with a correct answer. x^-1 = 1/x, 2^-1 = 0.5 and x^-2 = x^{-2} do not fail. A minus sign and a decimal number give no check, for example x^-0.5. After `**`, a minus sign is not an exponent, because `**` is also the bold mark of markdown: `**x^2 - 5x** - 36`.
    - A superscript minus directly before superscript digits is also a negative exponent: x⁻¹ is x^-1. Thus x⁻¹ = x and 2⁻¹ = 2 fail the reply, and x⁻¹ = 1/x and 2⁻¹ = 0.5 do not fail.
    - The braces of `\sqrt{a}` and `\sqrt[k]{a}` hold the number a of the root, as in LaTeX. Thus an exponent after them applies to the root: `\sqrt{4}^2` is (√4)^2 = 4. Thus `\sqrt{4}^2 = 5` fails the reply, also with a correct answer, and `\sqrt{4}^2 = 4` does not fail. `√(4)^2` has 2 readings: √((4)^2) or (√(4))^2.
    - A true equality with 20 different roots gets no check: its bound needs more than 3,200 digits. The work of the exact check of one reply has a limit (`REAL_WORK`). After it, a side with a root gets no check.
    - A root of an index other than 2, for example ∛2 or x^(1/3), takes the work of 60 tokens (`ROOT_WORK`). Thus at 1,600 digits or more, it gets no check.
    - The numbers can have any number of digits, also in roots, exponents, fractions, decimal numbers and absolute values. Thus √ of a number of 5,000 digits, then `= 0`, fails the reply.
    - A value above the range of the decimal numbers gives no check, for example (√2)^(10^5000). A value below this range is in an interval from 0. Thus |x|^(10^5000) + 1 = 0 fails the reply, and |x|^(10^5000) = 0 gets no check.
  - A side with an absolute value also has no value modulo a prime. Examples are |x|, `\vert x \vert`, `\lvert x \rvert`, `\left| x \right|` and `\bigl| x \bigr|`. The exact check of `reals.py` decides. The rules are these:
    - At each point, the absolute value is the value or its negation, by the sign of the value. A value with 0 in its interval is 0 when the interval is narrower than the separation bound. Else the check takes more digits.
    - Thus |x| = -1 and |x| = x fail the reply: the points with x < 0 show the second one, as for √(x^2) = x. |x| = √(x^2), |x|^2 = x^2 and |2x| = 2|x| do not fail.
    - `\lvert`, `\left|` and `\bigl|` open an absolute value, and `\rvert`, `\right|` and `\bigr|` close it. Thus \lvert x \rvert + 2\lvert y \rvert = -1 fails the reply.
    - A sign | with no side (|, `\vert` and `\big|`) opens an absolute value where a factor can start. After a factor, it closes the absolute value that is open. Else it opens a new one, as a product: 2|x| is 2 times |x|.
    - A sign | with no side that opens a product after a sign | with no side that closed an absolute value shows 2 readings. For example, 2|x| + 3|y| is also 2|x\*|+3|\*y|, that is 2|3xy|. Thus such a side gets no check, for example |x||y| = 7. A second reading needs 2 signs | with no side that it reads in the other way. Thus a side with the signs of one side has one reading, for example |x| + 2\lvert y \rvert.
    - The points have |x| from 0.01 to 0.1, from 1 to 2 and from 100 to 1000. Thus ||x| - 1| = |x| - 1 and |x^2 - x| = x^2 - x fail the reply. An equality that is true only at such points passes, for example ||x| - 0.001| = |x| - 0.001.
  - The check gives a value to the factorial of an integer from 0 to 1000. Its argument is a number, or a group of numbers in parentheses that the parser reads. Thus `3! = 7` and `(2 + 1)! = 7` fail the reply, and `3! = 6`, `(2 + 1)! = 6` and `0! = 1` do not. A side with an other factorial gets no check, for example `x! = 1`, `(-1)! = 5` and `1001! = 5`.
  - A side in an other notation gets no check. Examples are a norm (`\|x\|`) and an exponent that is not a number or a fraction of 2 numbers (x^{1+1}). These forms have 2 readings, thus they get no check too:
    - a power of a power (x^2^3)
    - a number after a factor with no product sign (x 2)
    - a factor after a divisor with no product sign: 1/2x is (1/2)x or 1/(2x)
    - a root of a factor with an exponent: √x^2 is √(x^2) or (√x)^2
    - a number directly before a fraction of 2 numbers, with no product sign: `2\frac12` is the mixed number 2.5 or the product 1
    - a sign `**` that closes a bold mark, with a number or `(` directly after it: `**x**2` is a bold x before 2, or x^2
    - a sign `!` directly after an exponent, the number of a root or a group of a fraction: `x^3!` is x^(3!) or (x^3)!
    - 2 signs `!`: `3!!` is a double factorial or (3!)!
  - A different value of the 2 expressions at a point, modulo a prime, shows a false equality. But 2 different polynomials can have the same value at the point. An example is x and 2x - 1234567891.
  - Thus for the same value, the check compares the 2 expanded polynomials. It does this when the parser of the steps reads each side, and each side has 1,024 raw products or less (`MAX_MONOMIALS`). Else it compares the values at 2 points, modulo a prime of 128 bits. The points and the prime come from a hash of the step lines (`expressions.hashed_points`). Thus a crafted equality cannot know them.
  - 2 equal polynomials have equal values at each point, thus a true equality never fails. For example, (x + 1)^11 = (x + 1)(x + 1)^10 and (x + 1)^10 + x = x + (x + 1)^10 do not fail. A false equality passes only when its 2 sides have equal values at the 2 points. When their difference has the degree d, the probability of this is at most (d / 2^127)^2. Thus (x + 1)^10 + x = (x + 1)^10 + 2x - 1234567891 fails the reply.
  - An `=` with a word on one of its 2 sides gets no check. A word is a letter other than x, y and z, after the removal of the LaTeX commands, for example `\cdot`.
  - Thus a true partial result, for example x(x - 6) = x^2 - 6x, changes nothing.
  - The signs `!=`, `<=` and `>=` and the arrows `=>` and `==>` are not equalities. Thus x != y changes nothing. The sign `!=` has no space between `!` and `=`: thus `3!= 7` does not fail, and `3 ! = 7` fails.
  - A step line with a wrong expression and no `=` gets no point and does not fail.

The count of the moves of a step from a to b (`moves.moves_between`, `moves.move_count`):

- 0 or 1 move: exact.
- No route: the check of routes (`moves.reachable`) uses facts that are true for each move. For example, a move never adds a raw product: a product with no parentheses in the full distribution of an expression. Thus the check finds no route only when there is none.
- 2 moves or more: searches look for a route on the changed part of the step ([`moves.py`](polynomial_expansion/moves.py)). The count is the moves of the route that they find. A count of 2 is the fewest moves. At levels 4 and 5, a count of 3 or more can be above the fewest moves k (see the known limits below).
- A step gets a point only when the count finds a route to it. Else it gets no point (`unconfirmed`), and the next steps compare with the last valid step.
- The counts have limits of work: they keep the time of the score (see [Time of the score](#time-of-the-score)). The limits do not depend on the cache. Thus a reply gets the same score with and without the counts of other replies in the cache, in each order of the replies. A test checks this.
- The counts of one reply share 6,000 units of work for their searches (`moves.REPLY_WORK`). A unit is approximately the work of one result of a move. After these units, the counts that need no search continue for 1,000 more units (`moves.EXACT_WORK`). After them, only the count of 0 or 1 move continues: the other steps get no point. A step with no route found does not stop the searches of the next steps.
- The count of 0 or 1 move has no limit. Thus a reply with one move on each step line gets 1.

These are the known limits of the count:

- A reply of many far steps can lose the points of its last steps, because the work of the reply stops the searches. For example, 3 steps of level 5 with no route found can take all the work of the searches.
- At levels 4 and 5, a search can find a route that is not the shortest. Thus a count can be above the fewest moves k, and some far steps get no route found. Tests check that each line of 2 or 3 solver steps at levels 4 and 5 gets 2 or 3 moves.
- The check of routes can keep a step that no moves reach. Then the count finds no route, and the step gets no point. An example is a step that continues from a step that no moves reach.
- D\* can be above the fewest moves at levels 4 and 5 (see below).

D\* is the count of the moves from an expression to its expanded polynomial (`fewest.fewest`). It comes from a dynamic program over the routes of each term ([`fewest.py`](polynomial_expansion/fewest.py)). Each option of the program is a route, thus D\* is never below the fewest moves. A test compares it with a search over all moves, on every state of 6 questions. For example, the question (x + 9)(x + 3)(x - 7)(x - 5)(x + 1) has D\* = 34, and its solver route has 94 steps. One step from it to the expanded polynomial gets 1 point and 33 skipped steps.

At levels 4 and 5, the program misses some routes, thus D\* can be above the fewest moves. An example is a sum that goes into another sum, and then only one term of the result is expanded. For example, (-x^2 + 9xy - 8y^2)(x - 4z)(y - 3z) gets D\* = 24, and a route of 23 moves exists. Then the skipped steps after the last valid step, and the counts that use D\*, can be above the fewest moves. The count of 0 or 1 move does not use D\*. Thus with this gap, a reply with one move on each step line gets 1.

`check_reply(item, reply)` gives the valid steps, the skipped steps, the solver steps of the question and the check of the answer. It also gives the fail of a false equality and the score. `step_trace(item, reply)` is for a reader of the replies. It gives each step with its solver steps, its moves from the step before it, its check and its skipped steps. The check is `valid`, `chain`, `same`, `repeated`, `wrong`, `unreachable`, `unconfirmed` or `answer`.

A `chain` expression has a route found before the step of its line. An `unconfirmed` expression has no route found in the limits of the count. These 2 checks give no point. For the answer, the moves are the moves from the last valid step to the expanded polynomial.

A training on this source must give `score` the full reply. The text after the last `</think>` alone has no `</think>`, thus it gets 0.

### The parser

The parser reads the forms that Qwen and Claude write: `^`, `**`, `^{2}`, `²`, `³`, `·`, `•`, `×`, `\cdot`, `\times`, the escaped star `\*` of markdown, the minus signs `−` and `–`, `$...$`, `\(...\)` and `\left(`. It also reads the implicit products `3x`, `2(x-1)`, `(x-1)(x+2)`, `(x-9z)8x` and `xy`.

- A bullet at the start of a line (`-`, `*`, `•`, `1.`) is not a minus sign. The text after a tag of a reply has no bullet (`segments` with `bullets=False`): its minus sign is a sign.
- Words, punctuation, `=`, the dashes `--` and `—`, and the arrows (`->`, `=>`, `\rightarrow`) cut a line into parts. Each part is a candidate step.
- The math delimiters `$`, `$$`, `\(`, `\)`, `\[` and `\]`, and the backtick of markdown, give no token. Thus they do not change the read of a step or of a side of an equality. For example, `$x^2$ - $8x$` is the step x^2 - 8x, and `x + $x$ = 2x` is x + x = 2x.
- The bold marks of markdown around a term give no token (`without_bold`). A `**` with no number, variable, superscript or `)` directly before it opens a bold mark, and the next `**` directly after one of them closes it. Thus `**x** + x` is x + x, and `**x**^2` is x^2. When a number or `(` comes directly after the `**` that closes, this sign can also be a power. Thus such a part has 2 readings, and it is not read (`**x**2`). The other signs `**` are powers: `x**2` is x^2.
- A superscript minus directly before superscript digits is a negative exponent: `x⁻¹` gives the tokens of `x^-1`.
- The bullet sign `•` is a product sign, for example in x•x = x². At the start or at the end of a part, it is not a product sign: it goes away. Thus a `•` at the start of a line stays a bullet.
- A comment in parentheses before or after the math goes away, for example "(distributivity)".
- A part with a fraction, a division, a decimal number, a root (`√`, `∛`, `∜`, `\sqrt`), an absolute value (`|x|`, `\lvert x \rvert`, `\left| x \right|`) or a factorial is not a step. A part with a number of more than 15 digits is also not a step. Thus `|x^2 - 1|` gives no point for (x - 1)(x + 1). A sign `|` between words keeps the parts around it, because the words cut the line. A decimal number can start with its point: .5 is 0.5. A point after a number with no digit after it ends a sentence.
- The parser does not read a product of more than 24 factors. A power of a part in parentheses multiplies its number of factors by the exponent. Thus (x + 1)^12 has 12 factors, (5xyz)^3 has 12, and ((x + 1)^12)^12 has 144. Such a part gives no step and no answer.
- The check of false equalities reads the parts with `part_values`. It reads numbers and exponents of any number of digits (`tokenize` with `digits=None`), the exponent 0, any number of factors and any depth of parentheses. It also reads divisions, fractions and decimal numbers (`tokenize` with `fractions=True`): `/`, `÷`, `\div`, `\frac`, `\dfrac`, `\tfrac` and 0.5. `\frac{a}{b}` is ((a)/(b)), and an argument of one character needs no braces: `\frac12` is `\frac{1}{2}`. A number directly before a fraction of 2 numbers gives a `ParseError` (`mixed_number_at`).
- `part_values` gives the values of a part at points modulo primes, with no copy of the factors of a power. Its other rules are the rules of the parser.
- With `fractions=True`, the roots `√`, `∛`, `∜`, `\sqrt` and `\sqrt[k]` are tokens with the index 2, 3, 4, 2 and k. The exact check of `reals.py` reads them, and also the rational exponents. The index k can have spaces and tabs, and any number of digits. The brace after `\sqrt` or `\sqrt[k]` opens the group of the number of the root (`ROOT_GROUP`): an exponent after this group applies to the root.
- With `fractions=True`, the signs of an absolute value are ABS tokens: `|`, `\vert`, `\lvert`, `\rvert`, and `|` or `\vert` after `\left`, `\right` or `\big`. The token keeps the side of the sign: `\lvert`, `\left|` and `\bigl|` open (OPEN), `\rvert`, `\right|` and `\bigr|` close (CLOSE), and `|`, `\vert` and `\big|` can do both (None). Only the exact check of `reals.py` reads them. The sign of a norm (`\|`, `\Vert`) is BAD. For the steps, the signs of an absolute value are BAD: a part with an absolute value is not a step.
- A sign `!` directly after a number, x, y, z, a superscript or `)` is a factorial. Thus `(x^2 - 1)!` gives no point for (x - 1)(x + 1). An other sign `!` is punctuation: it cuts the line, as in "Wait! I see". The sign `!=` with no space is "not equal": it cuts the line, as `=`.
- With `fractions=True`, the factorial of an integer from 0 to 1000 gets its value (`factorial_values`): `3!` is 6, and `(2 + 1)!` is `(6)`. Each other factorial is BAD. For the steps, a factorial is BAD (`without_factorials`).
- The score reads any text with no error. A test gives it random lines of tabs, `\sqrt`, `\frac`, `^`, `{`, `}`, `|`, `!`, `√`, digits and signs, in both reply formats. The lines also have numbers of 4,400 digits: alone, and in roots, exponents, fractions, decimal numbers and absolute values.
- A cache keeps the parts of the last 4,096 lines of 2,000 characters or less (`segments`, and the sides of the check of false equalities). A reply that loops repeats its lines.
- A number or an exponent of more than 4,300 digits gets its value in parts: `int()` refuses such a text. The exact check of `reals.py` takes the decimal number of an int with no text (`reals.number_value`).

The parser never runs `eval`, `sympify` or `parse_expr` on the text of a reply. A test gives it code that `eval` would run: it finds no step and no error.

### Held-out seeds

The held-out seeds of a set and level are the first 50 seeds 0, 1, 2, ... whose products are all different. [`polynomial_expansion/held_out_seeds.json`](polynomial_expansion/held_out_seeds.json) gives the 400 seeds with their questions. A test checks the file against the generator. To write the file again from the generator:

```bash
python -m polynomial_expansion --write-held-out-seeds
```

`PolynomialExpansionSource(set, level, seed, size)` gives at index i the question of the seed `"<seed>/<i>"`. When this question has the product of a held-out question of its set and level, the source tries the seeds `"<seed>/<i>/1"`, `"<seed>/<i>/2"` and so on. At level 2, 30 % of the questions of the set `x` have a held-out product, and 1 % of the set `xyz`.

### Time of the score

The score of one reply of 32,768 tokens takes at most 1 s of CPU time on a free core, also with empty caches. A free core is a core that no other process uses. The tests check this time on long replies of 163,840 characters or more, in the 2 reply formats.

When 2 processes share a core, the CPU time of each one increases. Thus the tests divide a time of 1 s or more by the slowdown of the core. This slowdown is the CPU time of a fixed reference work around the score, divided by its time on a free core. The reference work does not use the score. Thus a score that gets 2 times slower fails the tests, also at a high load.

`REFERENCE_SECONDS` in [`tests/test_steps.py`](tests/test_steps.py) is the time of the reference work on a free core of a machine where the score of such a reply takes at most 1 s. On a slower core, the slowdown is above 1. Thus a slow machine or a high load does not make the time tests fail.

The limits of work of the counts and of the exact check, and the limit of 24 factors of the parser, keep this time. Above these limits, a step gets no point, or a side gets no check (see [The score](#the-score) and [The parser](#the-parser)). The check reads each step only once, by its tokens. Thus the score of a reply that loops is fast.

## License

See [LICENSE](LICENSE).
