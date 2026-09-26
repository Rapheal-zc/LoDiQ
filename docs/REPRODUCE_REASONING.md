# Generative reasoning evaluations

`lodiq eval-reasoning` is a self-contained evaluator for the paper's AIME,
GPQA-Diamond, and GSM8K results. It uses only the Python standard library and
does not require Leeuwenhoek or another evaluation harness. The command sends
requests to an already running OpenAI-compatible endpoint; it does not start or
configure a serving runtime. Dataset files are not redistributed by LoDiQ.

Pass the API root (with or without the trailing `/v1`) through `--base-url`.
For authenticated endpoints, use `--api-key` or set `OPENAI_API_KEY`; the
legacy `LLM_API_KEY` variable is also accepted. No key is required for an
unauthenticated local server.

```bash
export OPENAI_API_KEY="your-api-key"  # omit for an unauthenticated local server
```

Every run writes two files below `--output`:

- `records.jsonl` contains the prompt, sampling seed or choice permutation,
  raw completion, extracted answer, score, usage, latency, and any terminal
  request error for each attempt.
- `summary.json` contains the protocol, counts, aggregate accuracy, and the
  per-seed or per-permutation breakdown used to reproduce the paper metric.

The evaluator retries transient network, HTTP 429, and HTTP 5xx failures while
preserving the task's sampling seed. It refuses to replace existing result
files unless `--overwrite` is passed and never removes unrelated files from the
output directory. Use `--workers`, `--timeout`, and
`--max-retries` only when endpoint capacity requires an operational override;
these options do not change the prompts or scoring rules.

## AIME 2025 and 2026

The paper reports zero-shot Avg@30 for AceReason-Nemotron-1.1-7B. Each of the
30 AIME questions is sampled once for every seed from 2026 through 2055. The
generation settings are temperature 0.6, top-p 0.95, top-k -1, and at most
32,768 generated tokens. The exact NVIDIA/AceReason raw-completion prompt is
used, and the final boxed integer is scored after removing commas and leading
zeros.

```bash
lodiq eval-reasoning \
  --task aime25 \
  --dataset /path/to/aime2025.jsonl \
  --model served-model-name \
  --base-url http://127.0.0.1:8000 \
  --output results/aime25

lodiq eval-reasoning \
  --task aime26 \
  --dataset /path/to/aime2026.jsonl \
  --model served-model-name \
  --base-url http://127.0.0.1:8000 \
  --output results/aime26
```

The release command performs the 30 repeats in one invocation. The paper runs
were sharded into groups of five seeds for scheduling only. Aggregation gives
one unweighted mean over all 900 attempts per model and year.

## GPQA-Diamond

The Qwen3-8B result is Avg@4 over all 198 GPQA-Diamond examples. The four
choice permutations use assay seed 20260924. Generation uses temperature 0.6,
top-p 0.95, top-k 20, and a 32,768-token limit. The reported score uses the
format-tolerant parser `Answer: [A-D]`, with `\\boxed{[A-D]}` as a fallback.

```bash
lodiq eval-reasoning \
  --task gpqa-diamond \
  --dataset /path/to/gpqa_diamond.csv \
  --model served-model-name \
  --base-url http://127.0.0.1:8000 \
  --output results/gpqa_diamond
```

## GSM8K

GSM8K uses the complete 1,319-example test set, five demonstrations sampled
from the training split with seed 42, greedy decoding, and one run. The scorer
extracts the numeric answer following the final `####` marker. Thinking is
enabled and the output limit is 16,384 tokens.

```bash
lodiq eval-reasoning \
  --task gsm8k \
  --dataset /path/to/gsm8k_test.jsonl \
  --train-dataset /path/to/gsm8k_train.jsonl \
  --model served-model-name \
  --base-url http://127.0.0.1:8000 \
  --output results/gsm8k
```

Use `--dry-run` to validate the dataset cardinality and print the resolved
protocol without creating an output directory or sending requests. Run
`lodiq eval-reasoning --help` for all endpoint and concurrency options.
