#!/usr/bin/env python3
"""PT 合成的资产门禁和确定性 seed 辅助函数（仅标准库）。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from typing import Any

PLACEHOLDER_MARKERS = ("REPLACE_", "TODO", "UNKNOWN")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _directory_report(path: Path) -> dict[str, int | str]:
    digest = hashlib.sha256()
    total_bytes = 0
    file_count = 0
    for member in sorted(path.rglob("*"), key=lambda item: item.relative_to(path).as_posix()):
        if member.is_symlink():
            raise ValueError(f"PT asset directory cannot contain symlinks: {member}")
        if not member.is_file():
            continue
        relative = member.relative_to(path).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        with member.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
                total_bytes += len(block)
        digest.update(b"\0")
        file_count += 1
    return {"files": file_count, "bytes": total_bytes, "sha256": digest.hexdigest()}


def _locked_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or any(marker in value.upper() for marker in PLACEHOLDER_MARKERS):
        raise ValueError(f"PT lock field is unresolved: {field}")
    return value


def _locked_sha256(value: Any, field: str) -> str:
    digest = _locked_text(value, field)
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError(f"PT lock field is not a lowercase SHA256: {field}")
    return digest


def _safe_relative(value: Any, field: str) -> Path:
    text = _locked_text(value, field)
    path = Path(text)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != text:
        raise ValueError(f"unsafe PT asset path in {field}: {text!r}")
    return path


def seed_for_sample(global_seed: int, namespace: str) -> int:
    if global_seed < 0:
        raise ValueError("PT seed must be non-negative")
    if not namespace:
        raise ValueError("PT seed namespace must be non-empty")
    return int.from_bytes(hashlib.sha256(f"{global_seed}:{namespace}".encode()).digest()[:8], "big")


def verify_asset_lock(asset_root: Path, lock_path: Path, *, verify_runtime: bool = True) -> dict[str, Any]:
    asset_root = asset_root.resolve(strict=True)
    if not asset_root.is_dir():
        raise ValueError(f"PT asset root is not a directory: {asset_root}")
    document = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise ValueError("PT asset lock must be a schema-v1 object")
    assets = document.get("assets")
    if not isinstance(assets, list) or not assets:
        raise ValueError("PT asset lock must contain assets")
    reports: list[dict[str, Any]] = []
    ids: set[str] = set()
    for index, item in enumerate(assets):
        if not isinstance(item, dict):
            raise ValueError(f"PT asset lock item {index} must be an object")
        asset_id = _locked_text(item.get("id"), f"assets[{index}].id")
        if asset_id in ids:
            raise ValueError(f"duplicate PT asset id: {asset_id}")
        ids.add(asset_id)
        relative = _safe_relative(item.get("path"), f"assets[{index}].path")
        candidate = asset_root / relative
        if candidate.is_symlink():
            raise ValueError(f"PT asset cannot be a symlink: {candidate}")
        kind = item.get("kind")
        if kind == "file":
            if not candidate.is_file():
                raise ValueError(f"missing PT asset file: {candidate}")
            report: dict[str, Any] = {
                "id": asset_id,
                "kind": kind,
                "path": relative.as_posix(),
                "bytes": candidate.stat().st_size,
                "sha256": _sha256_file(candidate),
            }
        elif kind == "directory":
            if not candidate.is_dir():
                raise ValueError(f"missing PT asset directory: {candidate}")
            report = {"id": asset_id, "kind": kind, "path": relative.as_posix(), **_directory_report(candidate)}
            required_members = item.get("required_members", [])
            if not isinstance(required_members, list):
                raise ValueError(f"{asset_id}.required_members must be a list")
            for member in required_members:
                member_path = _safe_relative(member, f"{asset_id}.required_members")
                if not (candidate / member_path).is_file():
                    raise ValueError(f"missing required PT asset member: {candidate / member_path}")
        else:
            raise ValueError(f"unsupported PT asset kind for {asset_id}: {kind!r}")
        expected_bytes = item.get("bytes")
        if not isinstance(expected_bytes, int) or expected_bytes < 0:
            raise ValueError(f"PT lock field is unresolved: {asset_id}.bytes")
        if report["bytes"] != expected_bytes:
            raise ValueError(f"PT asset bytes drift for {asset_id}: {report['bytes']} != {expected_bytes}")
        if kind == "directory":
            expected_files = item.get("files")
            if not isinstance(expected_files, int) or expected_files < 1:
                raise ValueError(f"PT lock field is unresolved: {asset_id}.files")
            if report["files"] != expected_files:
                raise ValueError(f"PT asset file-count drift for {asset_id}: {report['files']} != {expected_files}")
        expected_digest = _locked_sha256(item.get("sha256"), f"{asset_id}.sha256")
        if report["sha256"] != expected_digest:
            raise ValueError(f"PT asset sha256 drift for {asset_id}: {report['sha256']} != {expected_digest}")
        report["source_reference"] = _locked_text(item.get("source_reference"), f"{asset_id}.source_reference")
        report["license_reference"] = _locked_text(item.get("license_reference"), f"{asset_id}.license_reference")
        reports.append(report)

    runtime_report: dict[str, Any] = {}
    if verify_runtime:
        runtime = document.get("runtime")
        if not isinstance(runtime, dict):
            raise ValueError("PT asset lock must contain runtime")
        expected_python = _locked_text(runtime.get("python"), "runtime.python")
        observed_python = platform.python_version()
        if observed_python != expected_python:
            raise ValueError(f"PT Python version drift: {observed_python} != {expected_python}")
        packages = runtime.get("packages")
        if not isinstance(packages, dict) or not packages:
            raise ValueError("PT runtime package lock must be a non-empty object")
        observed_packages: dict[str, str] = {}
        for distribution, raw_version in packages.items():
            name = _locked_text(distribution, "runtime package name")
            expected_version = _locked_text(raw_version, f"runtime.packages.{name}")
            try:
                observed_version = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError as exc:
                raise ValueError(f"missing locked PT runtime package: {name}") from exc
            if observed_version != expected_version:
                raise ValueError(f"PT runtime package drift for {name}: {observed_version} != {expected_version}")
            observed_packages[name] = observed_version
        runtime_report = {"python": observed_python, "packages": observed_packages}

    return {
        "schema_version": 1,
        "asset_root": str(asset_root),
        "lock_path": str(lock_path.resolve(strict=True)),
        "lock_sha256": _sha256_file(lock_path),
        "assets": reports,
        "runtime": runtime_report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--asset-lock", type=Path, required=True)
    parser.add_argument("--skip-runtime", action="store_true", help="only for inspecting assets before creating the runtime")
    args = parser.parse_args()
    report = verify_asset_lock(args.asset_root, args.asset_lock, verify_runtime=not args.skip_runtime)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
