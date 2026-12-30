"""The benchmark of polynomial expansion: the frozen items, the score of one reply, the summary, and a command that
tests a model through an OpenAI-compatible endpoint.

    python -m polynomial_expansion.benchmark --base-url http://localhost:8000/v1 --model MODEL --limit 50

The frozen items are the 400 held-out items: 50 for each set and level. The key of the endpoint comes from the
environment variable of --api-key-env (OPENAI_API_KEY by default). The command writes a JSON result file (--out): the
settings, the counts, the summary and one record for each item.

run_item(item, session) sends the prompt of an item and scores the reply. A session has send(text), which gives an
object with text and usage. A failed call raises an exception that the caller selects: run_items records it as an
error, never as a score. ApiSession is such a session for an OpenAI-compatible endpoint. Its failed call is CallError.

The prompt of the thinking asks the model to think in a given way. Thus the command refuses a Claude model with this
prompt (claude_guard.refuse_claude_model). With --claude, it sends the prompt for a Claude model.
"""
import argparse
import json
import os
import statistics
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .claude_guard import refuse_claude_model
from .questions import LEVELS, SETS, THINK_END
from .source import NAME, held_out_items
from .steps import check_reply

DEFAULT_KEY_ENV = "OPENAI_API_KEY"
TIMEOUT_SECONDS = 1800


class CallError(Exception):
    """A model call failed: an HTTP error, no connection, a timeout or an answer with no message."""


@dataclass
class Reply:
    """The text of one answer, its token use, and its thinking when the endpoint gives it in another field."""

    text: str
    usage: dict = field(default_factory=dict)
    reasoning: str = ""


def load_items(config: dict | None = None) -> list[dict]:
    """The frozen items of the config (source.held_out_items): all 400 items with no config."""
    return held_out_items(config)


def reply_text(item: dict, reply) -> str:
    """The text that the score reads. For the prompt of the thinking, a reply with its thinking in another field
    becomes the thinking, </think>, then the answer. For the prompt for a Claude model, it is the text of the reply."""
    reasoning = getattr(reply, "reasoning", "")
    if reasoning and not item["metadata"].get("claude"):
        return f"{reasoning}\n{THINK_END}\n\n{reply.text}"
    return reply.text


def run_item(item: dict, session) -> dict:
    """Send the prompt of the item in the session and score the reply. The result has the set, the level, the text of
    the reply, the token use and the fields of check_reply."""
    reply = session.send(item["prompt"][-1]["content"])
    text = reply_text(item, reply)
    metadata = item["metadata"]
    return {"set": metadata["set"], "level": metadata["level"], "response": text, "usage": reply.usage,
            **check_reply(item, text)}


def mean_scores(results: list[dict]) -> dict:
    """The number of results, the mean score, the share of correct answers and the share of false equalities."""
    return {"n": len(results), "score": statistics.fmean(r["score"] for r in results),
            "correct": statistics.fmean(r["correct"] for r in results),
            "failed": statistics.fmean(r["failed"] for r in results)}


def summarize(results: list[dict]) -> dict:
    """mean_scores of all the results, and of each set and level, from "x/2" to "xyz/5"."""
    groups = {f"{s}/{level}": [r for r in results if (r["set"], r["level"]) == (s, level)]
              for s in SETS for level in LEVELS}
    return {**mean_scores(results), "groups": {name: mean_scores(group) for name, group in groups.items() if group}}


def run_record(item: dict, session, call_errors: tuple) -> dict:
    """The record of one item: its result, or its error when the session raises one of call_errors."""
    try:
        return {"id": item["id"], "status": "scored", "result": run_item(item, session)}
    except call_errors as error:
        return {"id": item["id"], "status": "error", "error": str(error)}


def run_items(items: list[dict], open_session, call_errors: tuple = (CallError,)) -> list[dict]:
    """The record of each item, with a new session from open_session() for each item."""
    return [run_record(item, open_session(), call_errors) for item in items]


class ApiSession:
    """A model behind an OpenAI-compatible endpoint. Each send is a new chat with one user message."""

    def __init__(self, base_url: str, model: str, api_key: str = "", max_tokens: int | None = None,
                 timeout: float = TIMEOUT_SECONDS):
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key
        self.max_tokens, self.timeout = max_tokens, timeout

    def send(self, text: str) -> Reply:
        body = {"model": self.model, "messages": [{"role": "user", "content": text}]}
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        answer = self.post(body)
        try:
            message = answer["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as error:
            raise CallError(f"the answer has no message: {error!r}") from None
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        return Reply(message.get("content") or "", answer.get("usage") or {}, reasoning)

    def post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(f"{self.base_url}/chat/completions", json.dumps(body).encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise CallError(f"HTTP {error.code}: {error.read().decode(errors='replace')[:500]}") from None
        except (OSError, ValueError) as error:
            raise CallError(f"no answer from {self.base_url}: {error}") from None


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True, help="the endpoint, for example http://localhost:8000/v1")
    parser.add_argument("--model", required=True, help="the name of the model at the endpoint")
    parser.add_argument("--limit", type=int, help="test only the first LIMIT items")
    parser.add_argument("--set", dest="question_set", choices=SETS, help="test only the items of this set")
    parser.add_argument("--level", type=int, choices=LEVELS, help="test only the items of this level")
    parser.add_argument("--claude", action="store_true", help="send the prompt for a Claude model")
    parser.add_argument("--max-tokens", type=int, help="the token limit of each reply")
    parser.add_argument("--api-key-env", default=DEFAULT_KEY_ENV, help="the environment variable with the key")
    parser.add_argument("--out", type=Path, default=Path("results.json"), help="the JSON result file")
    return parser.parse_args(argv)


def selected_items(args: argparse.Namespace) -> list[dict]:
    """The frozen items of the set, the level and the prompt of the arguments, up to the limit."""
    config = {"claude": args.claude}
    config.update({"set": args.question_set} if args.question_set else {})
    config.update({"level": args.level} if args.level else {})
    return load_items(config)[:args.limit]


def result_file(args: argparse.Namespace, records: list[dict]) -> dict:
    """The content of the result file: the settings, the counts, the summary and the records."""
    scored = [record["result"] for record in records if record["status"] == "scored"]
    counts = {"items": len(records), "scored": len(scored), "errors": len(records) - len(scored)}
    return {"source": NAME, "model": args.model, "base_url": args.base_url, "claude": args.claude,
            "max_tokens": args.max_tokens, "counts": counts, "summary": summarize(scored) if scored else {},
            "records": records}


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.claude:
        refuse_claude_model(args.model)
    session = ApiSession(args.base_url, args.model, os.environ.get(args.api_key_env, ""), args.max_tokens)
    result = result_file(args, run_items(selected_items(args), lambda: session))
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"counts": result["counts"], "summary": result["summary"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
