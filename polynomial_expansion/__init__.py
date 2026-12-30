"""Polynomial expansion: an RL source that the code makes, with a check of each step.

A question is a product of 2 to 5 factors (its level), for example (x - 3)(x - 1)(x - 8) or (x - y)(x - 2z). The
model expands it step by step in its thinking, one property on each STEP: line, then writes the expanded polynomial
on one FINAL ANSWER: line after the thinking. The prompt for a Claude model (claude=True) asks only for a format of
the reply: one STEP: line for each step, then one FINAL ANSWER: line. A step that k moves of the solver properties
reach from the step before it gets 1 point and k - 1 skipped steps, on any route. The score is the valid steps /
(the valid steps + the skipped steps), when the answer is correct, else 0.

Modules: questions (the generator, the 2 prompts and the held-out seeds), expressions and parser (the expressions and
their text), solver (the steps of the solver and their count), moves (the moves on any route and their count between
2 steps), fewest (the fewest moves to the expanded polynomial), steps (the read, the step check and the score),
source (the items), claude_guard (the guard that keeps the prompt of the thinking from Claude models).
"""
from .claude_guard import refuse_claude_model
from .source import NAME, PolynomialExpansionSource, held_out_items, question_item
from .steps import check_reply, score, step_trace

__all__ = ["NAME", "PolynomialExpansionSource", "check_reply", "held_out_items", "question_item",
           "refuse_claude_model", "score", "step_trace"]
