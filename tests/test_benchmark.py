"""Tests of the benchmark: the frozen items, the score of one reply, the summary and the command."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from polynomial_expansion import benchmark
from polynomial_expansion.benchmark import ApiSession, CallError, Reply, load_items, run_item, run_items, summarize
from polynomial_expansion.expressions import text
from polynomial_expansion.parser import parse
from polynomial_expansion.solver import solve


def solver_steps(item: dict) -> str:
    lines = [text(expression) for expression in solve(parse(item["metadata"]["question"]))]
    return "\n".join(f"STEP: {line}" for line in lines[1:])


class FakeSession:
    """A session that gives the solver reply of each item: the thinking in the text, or in the field reasoning."""

    def __init__(self, items: list[dict], separate_thinking: bool = False):
        self.items = {item["prompt"][-1]["content"]: item for item in items}
        self.separate_thinking = separate_thinking

    def send(self, prompt: str) -> Reply:
        item = self.items[prompt]
        answer = f"FINAL ANSWER: {item['reference']}"
        if item["metadata"].get("claude"):
            return Reply(f"{solver_steps(item)}\n{answer}", {"completion_tokens": 7})
        if self.separate_thinking:
            return Reply(answer, {"completion_tokens": 7}, reasoning=solver_steps(item))
        return Reply(f"{solver_steps(item)}\n</think>\n\n{answer}", {"completion_tokens": 7})


class FailedCall(Exception):
    pass


class FailingSession:
    def send(self, prompt: str) -> Reply:
        raise FailedCall("usage limit")


def test_the_frozen_items_are_the_400_held_out_items():
    items = load_items()
    assert len(items) == 400 and len(load_items({"level": 5, "set": "xyz"})) == 50
    assert all(item["metadata"]["claude"] for item in load_items({"claude": True}))


@pytest.mark.parametrize("separate_thinking", [False, True])
def test_the_solver_reply_of_an_item_gets_the_score_1(separate_thinking):
    item = load_items({"level": 3, "set": "x"})[0]
    result = run_item(item, FakeSession([item], separate_thinking))
    assert (result["set"], result["level"], result["score"], result["correct"]) == ("x", 3, 1.0, True)
    assert result["usage"] == {"completion_tokens": 7} and "</think>" in result["response"]


def test_a_reply_to_the_prompt_for_a_claude_model_has_no_thinking():
    item = load_items({"level": 2, "set": "xyz", "claude": True})[0]
    result = run_item(item, FakeSession([item], separate_thinking=True))
    assert result["score"] == 1.0 and "</think>" not in result["response"]


def test_a_failed_call_of_the_caller_gives_an_error_record_and_another_exception_stops_the_run():
    items = load_items({"level": 2, "set": "x"})[:2]
    records = run_items(items, FailingSession, call_errors=(FailedCall,))
    assert records == [{"id": item["id"], "status": "error", "error": "usage limit"} for item in items]
    with pytest.raises(FailedCall):
        run_items(items, FailingSession)


def test_the_summary_gives_the_mean_scores_of_all_items_and_of_each_set_and_level():
    results = [{"set": "x", "level": 2, "score": 1.0, "correct": True, "failed": False},
               {"set": "x", "level": 2, "score": 0.0, "correct": False, "failed": True},
               {"set": "xyz", "level": 5, "score": 0.5, "correct": True, "failed": False}]
    summary = summarize(results)
    assert (summary["n"], summary["score"], summary["correct"]) == (3, 0.5, pytest.approx(2 / 3))
    assert summary["groups"] == {"x/2": {"n": 2, "score": 0.5, "correct": 0.5, "failed": 0.5},
                                 "xyz/5": {"n": 1, "score": 0.5, "correct": 1.0, "failed": 0.0}}


class Endpoint(BaseHTTPRequestHandler):
    """An OpenAI-compatible endpoint that gives the solver reply, with the thinking in the field reasoning_content."""

    items, requests = {}, []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Endpoint.requests.append((self.path, self.headers.get("Authorization"), body))
        item = Endpoint.items[body["messages"][-1]["content"]]
        message = {"role": "assistant", "content": f"FINAL ANSWER: {item['reference']}",
                   "reasoning_content": solver_steps(item)}
        answer = json.dumps({"choices": [{"message": message}], "usage": {"total_tokens": 9}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(answer)

    def log_message(self, *args):
        pass


@pytest.fixture
def endpoint():
    Endpoint.items = {item["prompt"][-1]["content"]: item for item in load_items()}
    Endpoint.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


def test_the_command_tests_a_model_through_the_endpoint_and_writes_the_result_file(endpoint, tmp_path, monkeypatch,
                                                                                   capsys):
    monkeypatch.setenv("OWN_KEY", "secret")
    out = tmp_path / "results.json"
    argv = ["--base-url", endpoint, "--model", "own-model", "--level", "2", "--limit", "3", "--api-key-env",
            "OWN_KEY", "--max-tokens", "100", "--out", str(out)]
    assert benchmark.main(argv) == 0
    result = json.loads(out.read_text())
    assert result["counts"] == {"items": 3, "scored": 3, "errors": 0} and result["summary"]["score"] == 1.0
    assert [record["id"] for record in result["records"]] == ["x/2/0", "x/2/1", "x/2/2"]
    path, key, body = Endpoint.requests[0]
    assert (path, key, body["model"], body["max_tokens"]) == ("/v1/chat/completions", "Bearer secret", "own-model", 100)
    assert json.loads(capsys.readouterr().out)["counts"]["scored"] == 3


def test_a_call_to_an_endpoint_with_no_server_raises_call_error():
    with pytest.raises(CallError):
        ApiSession("http://127.0.0.1:9", "own-model", timeout=5).send("Question")


def test_the_command_refuses_a_claude_model_with_the_prompt_of_the_thinking(endpoint, tmp_path):
    with pytest.raises(ValueError, match="Claude"):
        benchmark.main(["--base-url", endpoint, "--model", "claude-opus-5-6", "--out", str(tmp_path / "r.json")])
    assert Endpoint.requests == []
