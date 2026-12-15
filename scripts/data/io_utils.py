from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def dump_json(
    path: Path,
    value: Any,
    *,
    indent: int | None = None,
    sort_keys: bool = True,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        kwargs = {"ensure_ascii": False, "sort_keys": sort_keys, "indent": indent}
        if indent is None:
            kwargs["separators"] = (",", ":")
        json.dump(value, stream, **kwargs)
        stream.write("\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
