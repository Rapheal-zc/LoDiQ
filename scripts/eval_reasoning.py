#!/usr/bin/env python3
"""Self-contained reproduction of the paper's generative reasoning evals.

The evaluator talks directly to an OpenAI-compatible server and intentionally
depends only on Python's standard library.  It implements the exact prompts,
sampling settings, choice permutations, and answer extraction used for the
LoDiQ AIME, GPQA-Diamond, and GSM8K results.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


AIME_PROMPT = (
    "<|im_start|>system\n"
    "You are a helpful and harmless assistant. You should think step-by-step."
    "<|im_end|>\n"
    "<|im_start|>user\n"
    "{question}\n\nPlease place your final answer inside \\boxed{{}}."
    "<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n"
)

GPQA_PROMPT = """Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{question}

A) {A}
B) {B}
C) {C}
D) {D}"""

GSM8K_PROMPT = """Solve each grade-school math problem. Follow the examples by showing your reasoning and writing the final numeric answer on its own last line in the exact form `#### <answer>`.

{examples}

Question: {question}
Answer:"""


@dataclass(frozen=True)
class Protocol:
    endpoint: str
    workers: int
    temperature: float
    max_tokens: int
    top_p: float
    top_k: int
    timeout: float
    expected_examples: int


PROTOCOLS: dict[str, Protocol] = {
    "aime25": Protocol("completion", 4, 0.6, 32768, 0.95, -1, 3600.0, 30),
    "aime26": Protocol("completion", 4, 0.6, 32768, 0.95, -1, 3600.0, 30),
    "gpqa-diamond": Protocol("chat", 16, 0.6, 32768, 0.95, 20, 3600.0, 198),
    "gsm8k": Protocol("chat", 4, 0.0, 16384, 1.0, 20, 900.0, 1319),
}

AIME_SEEDS = tuple(range(2026, 2056))
GPQA_PERMUTATION_SEED = 20260924
GPQA_REPEATS = 4
GSM8K_FEWSHOT_SEED = 42
GSM8K_NUM_FEWSHOT = 5


@dataclass(frozen=True)
class Example:
    example_id: str
    question: str
    answer: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class EvalCase:
    ordinal: int
    task: str
    example_id: str
    expected: str
    endpoint: str
    prompt: str
    messages: tuple[dict[str, str], ...]
    seed: int | None
    repeat_index: int
    metadata: dict[str, Any]


@dataclass(frozen=True)
class Generated:
    text: str
    reasoning_content: str | None
    usage: dict[str, Any]
    finish_reason: str | None
    request_id: str | None
    attempts: int
    latency_seconds: float


class APIRequestError(RuntimeError):
    """Raised after an API request exhausts its retry budget."""

    def __init__(self, message: str, attempts: int) -> None:
        super().__init__(message)
        self.attempts = attempts


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Load a local CSV, JSONL(.gz), or JSON list without optional packages."""
    name = path.name.lower()
    if name.endswith((".jsonl", ".jsonl.gz")):
        rows: list[dict[str, Any]] = []
        with _open_text(path) as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_no}: expected a JSON object")
                rows.append(value)
        return rows
    if name.endswith((".csv", ".csv.gz")):
        with _open_text(path) as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    if name.endswith((".json", ".json.gz")):
        with _open_text(path) as handle:
            value = json.load(handle)
        if isinstance(value, dict) and isinstance(value.get("data"), list):
            value = value["data"]
        if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
            raise ValueError(f"{path}: expected a JSON list of objects")
        return list(value)
    raise ValueError(f"Unsupported dataset format: {path}")


_SPACE_RE = re.compile(r"\s+")


def _normalize_text(value: Any) -> str:
    return _SPACE_RE.sub(" ", str(value)).strip()


def _stable_id(dataset_id: str, canonical: str) -> str:
    digest = hashlib.sha256(_normalize_text(canonical).encode("utf-8")).hexdigest()[:16]
    return f"{dataset_id}:{digest}"


def _first_present(row: Mapping[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return str(row[key]).strip()
    return ""


def _last_boxed(text: str) -> str:
    """Return the content of the last ``\\boxed{...}``, including nested braces."""
    candidates: list[str] = []
    start = 0
    marker = r"\boxed"
    while True:
        pos = text.find(marker, start)
        if pos < 0:
            break
        cursor = pos + len(marker)
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor < len(text) and text[cursor] == "{":
            depth = 1
            end = cursor + 1
            while end < len(text) and depth:
                if text[end] == "{":
                    depth += 1
                elif text[end] == "}":
                    depth -= 1
                end += 1
            if depth == 0:
                candidates.append(text[cursor + 1 : end - 1])
                start = end
                continue
        start = cursor + 1
    return candidates[-1].strip() if candidates else ""


def normalize_aime_answer(value: Any) -> str:
    raw = str(value).strip()
    boxed = _last_boxed(raw)
    if boxed:
        raw = boxed
    raw = raw.replace(",", "").replace("$", "").strip().rstrip(".")
    match = re.search(r"[-+]?\d+", raw)
    if not match:
        return raw.lower()
    integer = match.group(0)
    sign = "-" if integer.startswith("-") else ""
    digits = integer.lstrip("+-").lstrip("0") or "0"
    return sign + digits


def score_aime(text: str, expected: str) -> tuple[str, bool, str]:
    """Score the final boxed AIME integer (no free-form numeric fallback)."""
    boxed = _last_boxed(text)
    predicted = normalize_aime_answer(boxed) if boxed else ""
    return predicted, predicted == normalize_aime_answer(expected), "boxed" if boxed else "missing"


_GPQA_ANSWER_RE = re.compile(r"Answer[ \t]*:[ \t]*\$?([A-D])\$?", re.IGNORECASE)
_GPQA_BOXED_RE = re.compile(r"\\boxed\{\s*([A-D])\s*\}", re.IGNORECASE)


def score_gpqa(text: str, expected: str) -> tuple[str, bool, str]:
    match = _GPQA_ANSWER_RE.search(text)
    method = "answer-line"
    if match is None:
        match = _GPQA_BOXED_RE.search(text)
        method = "boxed" if match else "missing"
    predicted = match.group(1).upper() if match else ""
    return predicted, predicted == expected.strip().upper(), method


_GSM8K_ANSWER_RE = re.compile(r"####\s*([^\n]+)")


def normalize_gsm8k_answer(value: Any) -> str:
    return str(value).strip().splitlines()[0].strip().replace(",", "").rstrip(".")


def extract_gsm8k_answer(text: str) -> str:
    matches = _GSM8K_ANSWER_RE.findall(text)
    return normalize_gsm8k_answer(matches[-1]) if matches else ""


def score_gsm8k(text: str, expected: str) -> tuple[str, bool, str]:
    predicted = extract_gsm8k_answer(text)
    return predicted, predicted == normalize_gsm8k_answer(expected), "####" if predicted else "missing"


def _validate_count(task: str, rows: Sequence[Mapping[str, Any]]) -> None:
    expected = PROTOCOLS[task].expected_examples
    if len(rows) != expected:
        raise ValueError(f"{task} requires exactly {expected} evaluation examples; found {len(rows)}")


def load_aime_examples(path: Path, task: str) -> list[Example]:
    rows = load_rows(path)
    _validate_count(task, rows)
    dataset_id = path.name.split(".", 1)[0]
    examples: list[Example] = []
    for index, row in enumerate(rows):
        question = _first_present(row, ("Question", "question", "Problem", "problem", "prompt"))
        answer = _first_present(row, ("Answer", "answer", "target", "solution"))
        if not question or not answer:
            raise ValueError(f"{path}: AIME row {index} is missing question or answer")
        normalized = normalize_aime_answer(answer)
        examples.append(
            Example(
                _stable_id(dataset_id, f"{question}||ans={normalized}"),
                question,
                normalized,
                {"source_index": index},
            )
        )
    return examples


def load_gpqa_examples(path: Path) -> list[dict[str, str]]:
    rows = load_rows(path)
    _validate_count("gpqa-diamond", rows)
    fields = ("Question", "Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3")
    output: list[dict[str, str]] = []
    for index, row in enumerate(rows):
        converted = {field: str(row.get(field, "")).strip() for field in fields}
        if not all(converted.values()):
            raise ValueError(f"{path}: GPQA row {index} is missing one of {fields}")
        converted["source_index"] = str(index)
        output.append(converted)
    return output


def load_gsm8k_examples(path: Path) -> list[Example]:
    rows = load_rows(path)
    _validate_count("gsm8k", rows)
    examples: list[Example] = []
    for index, row in enumerate(rows):
        question = str(row.get("question", "")).strip()
        answer_text = str(row.get("answer", ""))
        answer = extract_gsm8k_answer(answer_text)
        if not question or not answer:
            raise ValueError(f"{path}: GSM8K row {index} is missing question or #### answer")
        examples.append(
            Example(
                _stable_id("gsm8k_test", f"{question}||{answer}"),
                question,
                answer,
                {"source_index": index},
            )
        )
    return examples


def build_aime_cases(path: Path, task: str) -> list[EvalCase]:
    examples = load_aime_examples(path, task)
    cases: list[EvalCase] = []
    for repeat_index, seed in enumerate(AIME_SEEDS):
        for example in examples:
            cases.append(
                EvalCase(
                    len(cases),
                    task,
                    example.example_id,
                    example.answer,
                    "completion",
                    AIME_PROMPT.format(question=example.question),
                    (),
                    seed,
                    repeat_index,
                    {**example.metadata, "sampling_seed": seed},
                )
            )
    return cases


def build_gpqa_cases(path: Path) -> list[EvalCase]:
    rows = load_gpqa_examples(path)
    dataset_id = path.stem
    rng = random.Random(GPQA_PERMUTATION_SEED)
    cases: list[EvalCase] = []
    for repeat_index in range(GPQA_REPEATS):
        for row in rows:
            incorrect = [row[f"Incorrect Answer {i}"] for i in range(1, 4)]
            all_choices = [row["Correct Answer"], *incorrect]
            permutation = rng.sample(range(4), 4)
            choices = [all_choices[index] for index in permutation]
            expected = "ABCD"[choices.index(row["Correct Answer"])]
            sorted_incorrect = "||".join(_normalize_text(answer) for answer in sorted(incorrect))
            canonical = (
                f"{_normalize_text(row['Question'])}||correct={_normalize_text(row['Correct Answer'])}"
                f"||incorrect={sorted_incorrect}"
            )
            base_id = _stable_id(dataset_id, canonical)
            prompt = GPQA_PROMPT.format(
                question=row["Question"], A=choices[0], B=choices[1], C=choices[2], D=choices[3]
            )
            cases.append(
                EvalCase(
                    len(cases),
                    "gpqa-diamond",
                    f"{base_id}@{len(cases)}",
                    expected,
                    "chat",
                    "",
                    ({"role": "user", "content": prompt},),
                    None,
                    repeat_index,
                    {
                        "source_index": int(row["source_index"]),
                        "choice_permutation": permutation,
                        "correct_text": row["Correct Answer"],
                    },
                )
            )
    return cases


def _gsm8k_examples_prefix(train_path: Path) -> tuple[str, list[int]]:
    rows = load_rows(train_path)
    if len(rows) < GSM8K_NUM_FEWSHOT:
        raise ValueError(f"GSM8K training split needs at least {GSM8K_NUM_FEWSHOT} examples")
    # Sample the examples themselves, matching ``random.sample(train_examples, 5)``
    # in the reference assay.  Keeping indices alongside rows makes the exact
    # demonstration set auditable in every output record.
    selected_pairs = random.Random(GSM8K_FEWSHOT_SEED).sample(
        list(enumerate(rows)), GSM8K_NUM_FEWSHOT
    )
    selected_indices = [index for index, _ in selected_pairs]
    selected = [row for _, row in selected_pairs]
    for index, row in zip(selected_indices, selected):
        if not str(row.get("question", "")).strip() or not extract_gsm8k_answer(str(row.get("answer", ""))):
            raise ValueError(f"{train_path}: selected GSM8K training row {index} is malformed")
    prefix = "\n\n".join(
        f"Question: {str(row['question'])}\nAnswer: {str(row['answer'])}" for row in selected
    )
    return prefix, selected_indices


def build_gsm8k_cases(path: Path, train_path: Path) -> list[EvalCase]:
    examples = load_gsm8k_examples(path)
    prefix, indices = _gsm8k_examples_prefix(train_path)
    cases: list[EvalCase] = []
    for example in examples:
        prompt = GSM8K_PROMPT.format(examples=prefix, question=example.question)
        cases.append(
            EvalCase(
                len(cases),
                "gsm8k",
                example.example_id,
                example.answer,
                "chat",
                "",
                ({"role": "user", "content": prompt},),
                None,
                0,
                {**example.metadata, "fewshot_indices": indices, "fewshot_seed": GSM8K_FEWSHOT_SEED},
            )
        )
    return cases


def build_cases(task: str, dataset: Path, train_dataset: Path | None = None) -> list[EvalCase]:
    if task in ("aime25", "aime26"):
        if train_dataset is not None:
            raise ValueError("--train-dataset is only valid for GSM8K")
        return build_aime_cases(dataset, task)
    if task == "gpqa-diamond":
        if train_dataset is not None:
            raise ValueError("--train-dataset is only valid for GSM8K")
        return build_gpqa_cases(dataset)
    if task == "gsm8k":
        if train_dataset is None:
            raise ValueError("--train-dataset is required for the GSM8K five-shot protocol")
        return build_gsm8k_cases(dataset, train_dataset)
    raise ValueError(f"Unknown task: {task}")


def _api_root(base_url: str) -> str:
    value = base_url.rstrip("/")
    for suffix in ("/chat/completions", "/completions"):
        if value.endswith(suffix):
            value = value[: -len(suffix)]
    if not value.endswith("/v1"):
        value += "/v1"
    return value


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        protocol: Protocol,
        max_retries: int = 3,
        retry_backoff: float = 0.5,
    ) -> None:
        self.api_root = _api_root(base_url)
        self.model = model
        self.api_key = api_key
        self.protocol = protocol
        self.max_retries = max(0, max_retries)
        self.retry_backoff = max(0.0, retry_backoff)

    def payload_for(self, case: EvalCase) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.protocol.temperature,
            "max_tokens": self.protocol.max_tokens,
            "top_p": self.protocol.top_p,
            "top_k": self.protocol.top_k,
        }
        if case.endpoint == "completion":
            payload["prompt"] = case.prompt
        else:
            payload["messages"] = list(case.messages)
            payload["chat_template_kwargs"] = {"enable_thinking": True}
        if case.seed is not None:
            payload["seed"] = case.seed
        return payload

    def _post_json(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "User-Agent": "lodiq-reasoning-eval/1.0"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.protocol.timeout) as response:
            body = json.load(response)
        if not isinstance(body, dict):
            raise ValueError("API response is not a JSON object")
        return body

    @staticmethod
    def _retryable(error: BaseException) -> bool:
        if isinstance(error, urllib.error.HTTPError):
            return error.code in {429, 500, 502, 503, 504}
        return isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError, ValueError, json.JSONDecodeError))

    def generate(self, case: EvalCase) -> Generated:
        payload = self.payload_for(case)
        endpoint = "/completions" if case.endpoint == "completion" else "/chat/completions"
        url = self.api_root + endpoint
        started = time.perf_counter()
        last_error: BaseException | None = None
        for attempt in range(1, self.max_retries + 2):
            try:
                body = self._post_json(url, payload)
                choices = body.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise ValueError("API response has no choices")
                choice = choices[0]
                if not isinstance(choice, dict):
                    raise ValueError("API response choice is not an object")
                if case.endpoint == "completion":
                    text = choice.get("text", "")
                    reasoning = None
                else:
                    message = choice.get("message") or {}
                    if not isinstance(message, dict):
                        raise ValueError("API response message is not an object")
                    text = message.get("content") or ""
                    reasoning = message.get("reasoning_content")
                if not isinstance(text, str):
                    raise ValueError("API response text is not a string")
                usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
                return Generated(
                    text,
                    reasoning if isinstance(reasoning, str) else None,
                    dict(usage),
                    choice.get("finish_reason"),
                    str(body["id"]) if body.get("id") is not None else None,
                    attempt,
                    time.perf_counter() - started,
                )
            except Exception as error:  # the final error is serialized into the record
                last_error = error
                if attempt > self.max_retries or not self._retryable(error):
                    break
                window = self.retry_backoff * (2 ** (attempt - 1))
                time.sleep(random.uniform(0.0, window))
        assert last_error is not None
        raise APIRequestError(
            f"request failed after {attempt} attempt(s): {last_error}", attempts=attempt
        ) from last_error


def _score(case: EvalCase, text: str) -> tuple[str, bool, str]:
    if case.task in ("aime25", "aime26"):
        return score_aime(text, case.expected)
    if case.task == "gpqa-diamond":
        return score_gpqa(text, case.expected)
    return score_gsm8k(text, case.expected)


def evaluate_case(case: EvalCase, client: OpenAICompatibleClient) -> dict[str, Any]:
    request = client.payload_for(case)
    record: dict[str, Any] = {
        "schema_version": "1.0",
        "ordinal": case.ordinal,
        "task": case.task,
        "example_id": case.example_id,
        "repeat_index": case.repeat_index,
        "seed": case.seed,
        "expected": case.expected,
        "metadata": case.metadata,
        "request": request,
    }
    try:
        generated = client.generate(case)
        predicted, correct, extraction = _score(case, generated.text)
        record.update(
            {
                "prediction": predicted,
                "correct": correct,
                "extraction": extraction,
                "response_text": generated.text,
                "reasoning_content": generated.reasoning_content,
                "usage": generated.usage,
                "finish_reason": generated.finish_reason,
                "request_id": generated.request_id,
                "attempts": generated.attempts,
                "latency_seconds": generated.latency_seconds,
                "error": None,
            }
        )
    except Exception as error:
        attempts = error.attempts if isinstance(error, APIRequestError) else 1
        record.update(
            {
                "prediction": "",
                "correct": False,
                "extraction": "error",
                "response_text": "",
                "reasoning_content": None,
                "usage": {},
                "finish_reason": None,
                "request_id": None,
                "attempts": attempts,
                "latency_seconds": None,
                "error": f"{type(error).__name__}: {error}",
            }
        )
    return record


def summarize_records(
    records: Sequence[Mapping[str, Any]], task: str, model: str, dataset: Path, protocol: Protocol
) -> dict[str, Any]:
    total = len(records)
    errors = sum(record.get("error") is not None for record in records)
    scored = total - errors
    correct = sum(bool(record.get("correct")) for record in records)
    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "task": task,
        "model": model,
        "dataset": str(dataset.resolve()),
        "protocol": asdict(protocol),
        "counts": {"total": total, "scored": scored, "correct": correct, "errors": errors},
        "accuracy": correct / total if total else 0.0,
        "accuracy_percent": 100.0 * correct / total if total else 0.0,
        "accuracy_on_scored": correct / scored if scored else 0.0,
    }
    if task in ("aime25", "aime26"):
        by_seed: dict[str, float] = {}
        for seed in AIME_SEEDS:
            selected = [record for record in records if record.get("seed") == seed]
            by_seed[str(seed)] = sum(bool(record.get("correct")) for record in selected) / len(selected)
        summary.update(
            {
                "metric": "Avg@30",
                "seeds": list(AIME_SEEDS),
                "accuracy_by_seed": by_seed,
                "avg_at_30": summary["accuracy"],
            }
        )
    elif task == "gpqa-diamond":
        by_repeat: dict[str, float] = {}
        for repeat_index in range(GPQA_REPEATS):
            selected = [record for record in records if record.get("repeat_index") == repeat_index]
            by_repeat[str(repeat_index)] = sum(bool(record.get("correct")) for record in selected) / len(selected)
        summary.update(
            {
                "metric": "4-permutation accuracy",
                "choice_permutation_seed": GPQA_PERMUTATION_SEED,
                "accuracy_by_permutation": by_repeat,
            }
        )
    else:
        summary.update(
            {
                "metric": "5-shot exact-match accuracy",
                "fewshot_seed": GSM8K_FEWSHOT_SEED,
                "num_fewshot": GSM8K_NUM_FEWSHOT,
            }
        )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate AIME25/26, GPQA-Diamond, or GSM8K via an OpenAI-compatible API."
    )
    parser.add_argument("--task", choices=tuple(PROTOCOLS), required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="Local evaluation CSV/JSON/JSONL file.")
    parser.add_argument(
        "--train-dataset", type=Path, default=None, help="Local GSM8K train JSONL for five-shot examples."
    )
    parser.add_argument("--model", required=True, help="Model name exposed by the API server.")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible server root or /v1 URL.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for records.jsonl and summary.json.")
    parser.add_argument("--api-key", default=None, help="API key (defaults to OPENAI_API_KEY or LLM_API_KEY).")
    parser.add_argument("--workers", type=int, default=None, help="Override the protocol's request concurrency.")
    parser.add_argument("--timeout", type=float, default=None, help="Override the per-request timeout in seconds.")
    parser.add_argument("--max-retries", type=int, default=3, help="Retries after a transient request failure.")
    parser.add_argument("--retry-backoff", type=float, default=0.5, help="Initial exponential retry window.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing records.jsonl and summary.json files without touching other files.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate data and print the protocol without requests.")
    parser.add_argument(
        "--harness",
        default=None,
        help=argparse.SUPPRESS,  # accepted for backward CLI compatibility; no external harness is invoked
    )
    args = parser.parse_args(argv)
    if args.workers is not None and args.workers <= 0:
        parser.error("--workers must be positive")
    if args.timeout is not None and args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.max_retries < 0:
        parser.error("--max-retries must be non-negative")
    return args


def run(args: argparse.Namespace) -> int:
    if not args.dataset.is_file():
        raise FileNotFoundError(f"Dataset not found: {args.dataset}")
    if args.train_dataset is not None and not args.train_dataset.is_file():
        raise FileNotFoundError(f"Training dataset not found: {args.train_dataset}")

    protocol = PROTOCOLS[args.task]
    if args.workers is not None:
        protocol = replace(protocol, workers=args.workers)
    if args.timeout is not None:
        protocol = replace(protocol, timeout=args.timeout)
    cases = build_cases(args.task, args.dataset, args.train_dataset)
    expected_requests = {
        "aime25": 30 * 30,
        "aime26": 30 * 30,
        "gpqa-diamond": 198 * 4,
        "gsm8k": 1319,
    }[args.task]
    if len(cases) != expected_requests:
        raise AssertionError(f"protocol expansion produced {len(cases)}, expected {expected_requests}")

    dry_manifest = {
        "dry_run": True,
        "task": args.task,
        "model": args.model,
        "dataset": str(args.dataset.resolve()),
        "train_dataset": str(args.train_dataset.resolve()) if args.train_dataset else None,
        "protocol": asdict(protocol),
        "num_requests": len(cases),
        "first_case": {
            "example_id": cases[0].example_id,
            "seed": cases[0].seed,
            "repeat_index": cases[0].repeat_index,
            "endpoint": cases[0].endpoint,
        },
    }
    if args.dry_run:
        print(json.dumps(dry_manifest, indent=2, ensure_ascii=False))
        return 0

    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    records_path = output / "records.jsonl"
    summary_path = output / "summary.json"
    existing_outputs = [path for path in (records_path, summary_path) if path.exists()]
    if existing_outputs and not args.overwrite:
        names = ", ".join(path.name for path in existing_outputs)
        raise FileExistsError(
            f"Result file(s) already exist in {output}: {names}; pass --overwrite to replace them"
        )
    if args.overwrite:
        for path in existing_outputs:
            if not path.is_file():
                raise FileExistsError(f"Refusing to replace non-file result path: {path}")
            path.unlink()

    api_key = args.api_key
    if api_key is None:
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY", "")
    client = OpenAICompatibleClient(
        args.base_url,
        args.model,
        api_key,
        protocol,
        max_retries=args.max_retries,
        retry_backoff=args.retry_backoff,
    )

    compact_records: list[dict[str, Any]] = []
    completed = 0
    with records_path.open("x", encoding="utf-8") as handle:
        with ThreadPoolExecutor(max_workers=protocol.workers) as pool:
            futures = {pool.submit(evaluate_case, case, client): case for case in cases}
            for future in as_completed(futures):
                record = future.result()
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                compact_records.append(
                    {
                        "seed": record["seed"],
                        "repeat_index": record["repeat_index"],
                        "correct": record["correct"],
                        "error": record["error"],
                    }
                )
                completed += 1
                if completed % 25 == 0 or completed == len(cases):
                    print(f"completed {completed}/{len(cases)}", file=sys.stderr, flush=True)

    summary = summarize_records(compact_records, args.task, args.model, args.dataset, protocol)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 1 if summary["counts"]["errors"] else 0


def main(argv: Sequence[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
