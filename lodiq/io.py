from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def iter_jsonl(path: Path, limit: int = 0) -> Iterator[dict[str, object]]:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if limit and count >= limit:
                break
            if not line.strip():
                continue
            yield json.loads(line)
            count += 1


def iter_arrow_records(paths: Iterable[Path]) -> Iterator[dict[str, object]]:
    import pyarrow.ipc as ipc

    for path in paths:
        with path.open("rb") as handle:
            reader = ipc.open_stream(handle)
            for batch in reader:
                for record in batch.to_pylist():
                    yield record


def count_arrow_records(paths: Iterable[Path]) -> int:
    import pyarrow.ipc as ipc

    total = 0
    for path in paths:
        with path.open("rb") as handle:
            reader = ipc.open_stream(handle)
            total += sum(batch.num_rows for batch in reader)
    return total


def append_jsonl(path: Path, record: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
