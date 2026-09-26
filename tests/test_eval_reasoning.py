from __future__ import annotations

import argparse
import csv
import http.server
import json
import random
import threading
import urllib.error
from pathlib import Path

import pytest

from scripts import eval_reasoning as er


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def make_aime(path: Path) -> Path:
    return write_jsonl(
        path,
        [{"question": f"AIME question {index}?", "answer": str(index)} for index in range(30)],
    )


def make_gpqa(path: Path) -> Path:
    fieldnames = [
        "Question",
        "Correct Answer",
        "Incorrect Answer 1",
        "Incorrect Answer 2",
        "Incorrect Answer 3",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(198):
            writer.writerow(
                {
                    "Question": f"GPQA question {index}?",
                    "Correct Answer": f"correct-{index}",
                    "Incorrect Answer 1": f"wrong-a-{index}",
                    "Incorrect Answer 2": f"wrong-b-{index}",
                    "Incorrect Answer 3": f"wrong-c-{index}",
                }
            )
    return path


def make_gsm8k(test_path: Path, train_path: Path) -> tuple[Path, Path]:
    write_jsonl(
        test_path,
        [
            {"question": f"Test question {index}?", "answer": f"reasoning\n#### {index:,}"}
            for index in range(1319)
        ],
    )
    write_jsonl(
        train_path,
        [
            {"question": f"Train question {index}?", "answer": f"training work\n#### {index}"}
            for index in range(20)
        ],
    )
    return test_path, train_path


def test_protocol_constants_match_paper() -> None:
    assert er.AIME_SEEDS == tuple(range(2026, 2056))
    assert er.PROTOCOLS["aime25"] == er.Protocol("completion", 4, 0.6, 32768, 0.95, -1, 3600.0, 30)
    assert er.PROTOCOLS["aime26"] == er.PROTOCOLS["aime25"]
    assert er.PROTOCOLS["gpqa-diamond"] == er.Protocol("chat", 16, 0.6, 32768, 0.95, 20, 3600.0, 198)
    assert er.PROTOCOLS["gsm8k"].temperature == 0.0
    assert er.PROTOCOLS["gsm8k"].max_tokens == 16384
    assert er.GPQA_PERMUTATION_SEED == 20260924
    assert er.GSM8K_FEWSHOT_SEED == 42


def test_aime_uses_official_acereason_raw_completion_prompt(tmp_path: Path) -> None:
    cases = er.build_aime_cases(make_aime(tmp_path / "aime25.jsonl"), "aime25")
    assert len(cases) == 900
    assert {case.seed for case in cases} == set(range(2026, 2056))
    assert all(case.endpoint == "completion" and not case.messages for case in cases)
    assert cases[0].prompt == (
        "<|im_start|>system\n"
        "You are a helpful and harmless assistant. You should think step-by-step.<|im_end|>\n"
        "<|im_start|>user\n"
        "AIME question 0?\n\nPlease place your final answer inside \\boxed{}.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )
    assert [cases[index * 30].seed for index in range(30)] == list(range(2026, 2056))


@pytest.mark.parametrize(
    ("text", "expected", "prediction", "correct"),
    [
        (r"work \boxed{007}", "7", "7", True),
        (r"first \boxed{3}, final \boxed{42}.", "42", "42", True),
        ("Answer: 42", "42", "", False),
        (r"\boxed{\text{123}}", "123", "123", True),
    ],
)
def test_aime_boxed_integer_scorer(text: str, expected: str, prediction: str, correct: bool) -> None:
    actual, is_correct, _ = er.score_aime(text, expected)
    assert actual == prediction
    assert is_correct is correct


def test_gpqa_choice_permutations_exactly_match_reference_rng(tmp_path: Path) -> None:
    path = make_gpqa(tmp_path / "gpqa_diamond.csv")
    cases = er.build_gpqa_cases(path)
    assert len(cases) == 198 * 4
    rng = random.Random(20260924)
    expected_permutations = [rng.sample(range(4), 4) for _ in range(198 * 4)]
    assert [case.metadata["choice_permutation"] for case in cases] == expected_permutations
    assert [sum(case.repeat_index == repeat for case in cases) for repeat in range(4)] == [198] * 4
    assert "Answer: $LETTER" in cases[0].messages[0]["content"]
    assert cases[0].messages[0]["content"].endswith("D) " + [
        "correct-0",
        "wrong-a-0",
        "wrong-b-0",
        "wrong-c-0",
    ][expected_permutations[0][3]])


@pytest.mark.parametrize(
    ("text", "expected", "prediction", "method"),
    [
        ("reasoning\nAnswer: C", "C", "C", "answer-line"),
        (r"reasoning \boxed{B}", "B", "B", "boxed"),
        ("Answer: E", "A", "", "missing"),
    ],
)
def test_gpqa_answer_and_boxed_fallback(text: str, expected: str, prediction: str, method: str) -> None:
    actual, correct, actual_method = er.score_gpqa(text, expected)
    assert actual == prediction
    assert correct is bool(prediction and prediction == expected)
    assert actual_method == method


def test_gsm8k_five_shot_prompt_and_expansion(tmp_path: Path) -> None:
    test_path, train_path = make_gsm8k(tmp_path / "test.jsonl", tmp_path / "train.jsonl")
    cases = er.build_gsm8k_cases(test_path, train_path)
    assert len(cases) == 1319
    expected_indices = random.Random(42).sample(range(20), 5)
    assert cases[0].metadata["fewshot_indices"] == expected_indices
    prompt = cases[0].messages[0]["content"]
    for index in expected_indices:
        assert f"Question: Train question {index}?\nAnswer: training work\n#### {index}" in prompt
    assert prompt.endswith("Question: Test question 0?\nAnswer:")


def test_gsm8k_scorer_uses_last_marker_and_normalizes_commas() -> None:
    predicted, correct, method = er.score_gsm8k("#### 1\nrevision\n#### 1,234.", "1234")
    assert (predicted, correct, method) == ("1234", True, "####")


def test_dataset_cardinality_is_enforced(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "short.jsonl", [{"question": "q", "answer": "1"}])
    with pytest.raises(ValueError, match="exactly 30"):
        er.build_aime_cases(path, "aime26")


def make_case(endpoint: str = "completion") -> er.EvalCase:
    return er.EvalCase(
        ordinal=0,
        task="aime25" if endpoint == "completion" else "gpqa-diamond",
        example_id="example:1",
        expected="1" if endpoint == "completion" else "A",
        endpoint=endpoint,
        prompt="prompt" if endpoint == "completion" else "",
        messages=() if endpoint == "completion" else ({"role": "user", "content": "question"},),
        seed=2026 if endpoint == "completion" else None,
        repeat_index=0,
        metadata={},
    )


def test_request_payloads_and_url_normalization() -> None:
    protocol = er.PROTOCOLS["aime25"]
    client = er.OpenAICompatibleClient("http://localhost:8000/v1/", "model", "", protocol)
    assert client.api_root == "http://localhost:8000/v1"
    assert client.payload_for(make_case()) == {
        "model": "model",
        "temperature": 0.6,
        "max_tokens": 32768,
        "top_p": 0.95,
        "top_k": -1,
        "prompt": "prompt",
        "seed": 2026,
    }
    chat = er.OpenAICompatibleClient(
        "http://localhost:8000/v1/chat/completions", "model", "", er.PROTOCOLS["gpqa-diamond"]
    )
    assert chat.api_root == "http://localhost:8000/v1"
    assert chat.payload_for(make_case("chat"))["chat_template_kwargs"] == {"enable_thinking": True}


def test_transient_failure_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    client = er.OpenAICompatibleClient(
        "http://localhost:8000", "model", "", er.PROTOCOLS["aime25"], max_retries=3, retry_backoff=0
    )
    calls = 0

    def fake_post(url: str, payload: dict) -> dict:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise urllib.error.URLError("temporary")
        return {"id": "request-id", "choices": [{"text": r"\boxed{1}", "finish_reason": "stop"}]}

    monkeypatch.setattr(client, "_post_json", fake_post)
    result = client.generate(make_case())
    assert calls == 3
    assert result.attempts == 3
    assert result.text == r"\boxed{1}"


def test_nonretryable_http_error_stops_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    client = er.OpenAICompatibleClient(
        "http://localhost:8000", "model", "", er.PROTOCOLS["aime25"], max_retries=3, retry_backoff=0
    )
    calls = 0

    def fake_post(url: str, payload: dict) -> dict:
        nonlocal calls
        calls += 1
        raise urllib.error.HTTPError(url, 400, "bad", {}, None)

    monkeypatch.setattr(client, "_post_json", fake_post)
    with pytest.raises(er.APIRequestError, match="1 attempt"):
        client.generate(make_case())
    assert calls == 1


def test_real_http_round_trip_uses_openai_completion_endpoint() -> None:
    captured: dict = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - stdlib callback name
            length = int(self.headers["Content-Length"])
            captured["path"] = self.path
            captured["authorization"] = self.headers.get("Authorization")
            captured["payload"] = json.loads(self.rfile.read(length))
            response = json.dumps(
                {"id": "req-local", "choices": [{"text": r"\boxed{1}", "finish_reason": "stop"}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, format: str, *args) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = er.OpenAICompatibleClient(
            f"http://127.0.0.1:{server.server_port}",
            "paper-model",
            "secret",
            er.PROTOCOLS["aime25"],
        )
        result = client.generate(make_case())
    finally:
        server.shutdown()
        server.server_close()
        thread.join()

    assert result.text == r"\boxed{1}"
    assert captured["path"] == "/v1/completions"
    assert captured["authorization"] == "Bearer secret"
    assert captured["payload"]["prompt"] == "prompt"
    assert captured["payload"]["seed"] == 2026


def test_dry_run_validates_and_makes_no_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset = make_aime(tmp_path / "aime26.jsonl")
    output = tmp_path / "results"
    result = er.main(
        [
            "--task",
            "aime26",
            "--dataset",
            str(dataset),
            "--model",
            "paper-model",
            "--base-url",
            "http://127.0.0.1:8000",
            "--output",
            str(output),
            "--harness",
            "ignored-for-compatibility",
            "--dry-run",
        ]
    )
    manifest = json.loads(capsys.readouterr().out)
    assert result == 0
    assert manifest["num_requests"] == 900
    assert manifest["protocol"]["top_k"] == -1
    assert not output.exists()


def test_full_run_writes_jsonl_and_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = make_aime(tmp_path / "aime25.jsonl")
    output = tmp_path / "results"

    def fake_generate(self: er.OpenAICompatibleClient, case: er.EvalCase) -> er.Generated:
        return er.Generated(
            text=rf"solution \boxed{{{case.expected}}}",
            reasoning_content=None,
            usage={"completion_tokens": 3},
            finish_reason="stop",
            request_id=f"req-{case.ordinal}",
            attempts=1,
            latency_seconds=0.001,
        )

    monkeypatch.setattr(er.OpenAICompatibleClient, "generate", fake_generate)
    args = argparse.Namespace(
        task="aime25",
        dataset=dataset,
        train_dataset=None,
        model="paper-model",
        base_url="http://127.0.0.1:8000",
        output=output,
        api_key="",
        workers=8,
        timeout=None,
        max_retries=3,
        retry_backoff=0.0,
        overwrite=False,
        dry_run=False,
        harness=None,
    )
    assert er.run(args) == 0
    records = [json.loads(line) for line in (output / "records.jsonl").read_text().splitlines()]
    summary = json.loads((output / "summary.json").read_text())
    assert len(records) == 900
    assert summary["counts"] == {"total": 900, "scored": 900, "correct": 900, "errors": 0}
    assert summary["avg_at_30"] == 1.0
    assert len(summary["accuracy_by_seed"]) == 30


def test_summary_counts_api_errors_as_incorrect() -> None:
    records = [
        {"seed": 2026, "repeat_index": 0, "correct": True, "error": None},
        {"seed": 2026, "repeat_index": 0, "correct": False, "error": "failed"},
    ]
    summary = er.summarize_records(records, "gsm8k", "model", Path("test.jsonl"), er.PROTOCOLS["gsm8k"])
    assert summary["accuracy"] == 0.5
    assert summary["accuracy_on_scored"] == 1.0
    assert summary["counts"]["errors"] == 1
