#!/usr/bin/env python3
"""从固定公开来源准备 PT regenerated release 的四项资产。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from scripts.data.pt_synthesis.pt_runtime import verify_asset_lock

PT_ROOT = Path(__file__).resolve().parent
DEFAULT_LOCK = PT_ROOT / "assets.public.lock.json"
REQUIRED_SOURCE_IDS = {
    "pubchem_archive",
    "dejavu_sans_archive",
    "reaction_conditions",
    "inorganic_formulae",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_relative(raw: Any, field: str) -> Path:
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"missing public PT lock field: {field}")
    path = Path(raw)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != raw:
        raise ValueError(f"unsafe public PT path in {field}: {raw!r}")
    return path


def _verify_file(path: Path, spec: dict[str, Any], label: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or unsafe {label}: {path}")
    expected_bytes = spec.get("bytes")
    expected_sha = spec.get("sha256")
    if not isinstance(expected_bytes, int) or expected_bytes < 1:
        raise ValueError(f"invalid byte lock for {label}")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise ValueError(f"invalid SHA256 lock for {label}")
    observed = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
    if observed["bytes"] != expected_bytes:
        raise ValueError(f"{label} byte drift: {observed['bytes']} != {expected_bytes}")
    if observed["sha256"] != expected_sha:
        raise ValueError(f"{label} SHA256 drift: {observed['sha256']} != {expected_sha}")
    return observed


def _download(url: str, destination: Path) -> None:
    if not isinstance(url, str) or not url.startswith("https://"):
        raise ValueError(f"public PT source URL must use HTTPS: {url!r}")
    request = urllib.request.Request(url, headers={"User-Agent": "A3RP-public-asset-preparer/1"})
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("xb") as output:
        shutil.copyfileobj(response, output, length=8 * 1024 * 1024)


def _obtain_archive(
    spec: dict[str, Any], override: Path | None, download_dir: Path
) -> tuple[Path, dict[str, Any]]:
    source_id = str(spec["id"])
    if override is None:
        archive = download_dir / f"{source_id}.zip"
        _download(str(spec.get("url")), archive)
        origin = str(spec["url"])
    else:
        archive = override.resolve(strict=True)
        origin = str(archive)
    report = _verify_file(archive, spec, f"{source_id} archive")
    return archive, {"id": source_id, "origin": origin, **report}


def _copy_locked_zip_member(
    archive: Path, spec: dict[str, Any], destination: Path
) -> dict[str, Any]:
    member_spec = spec.get("member")
    if not isinstance(member_spec, dict):
        raise ValueError(f"archive source has no member lock: {spec.get('id')}")
    member_name = _safe_relative(member_spec.get("path"), f"{spec.get('id')}.member.path").as_posix()
    with zipfile.ZipFile(archive) as bundle:
        if bundle.namelist().count(member_name) != 1:
            raise ValueError(f"archive must contain exactly one locked member: {member_name}")
        info = bundle.getinfo(member_name)
        member_type = (info.external_attr >> 16) & 0o170000
        if info.is_dir() or stat.S_ISLNK(member_type) or member_type in {stat.S_IFCHR, stat.S_IFBLK}:
            raise ValueError(f"locked archive member is not a regular file: {member_name}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with bundle.open(info) as source, destination.open("xb") as output:
            shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
    report = _verify_file(destination, member_spec, f"{spec.get('id')} member")
    return {"member": member_name, **report}


def _load_lock(lock_path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    document = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise ValueError("public PT asset lock must be a schema-v1 object")
    sources = document.get("sources")
    if not isinstance(sources, list):
        raise ValueError("public PT asset lock must contain sources")
    by_id: dict[str, dict[str, Any]] = {}
    for source in sources:
        if not isinstance(source, dict) or not isinstance(source.get("id"), str):
            raise ValueError("public PT source entries must be objects with string ids")
        source_id = source["id"]
        if source_id in by_id:
            raise ValueError(f"duplicate public PT source id: {source_id}")
        by_id[source_id] = source
    missing = REQUIRED_SOURCE_IDS - set(by_id)
    if missing:
        raise ValueError(f"public PT lock is missing sources: {sorted(missing)}")
    return document, by_id


def prepare_public_assets(
    output_root: Path,
    lock_path: Path = DEFAULT_LOCK,
    *,
    pubchem_archive: Path | None = None,
    font_archive: Path | None = None,
) -> dict[str, Any]:
    """Build an immutable asset root; publish only after every hash gate passes."""

    lock_path = lock_path.resolve(strict=True)
    output_root = output_root.resolve()
    if output_root.exists():
        raise ValueError(f"public PT output root must not already exist: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    document, sources = _load_lock(lock_path)

    with tempfile.TemporaryDirectory(prefix=".a3rp-pt-assets-", dir=output_root.parent) as temporary:
        temporary_root = Path(temporary)
        staging = temporary_root / "asset-root"
        downloads = temporary_root / "downloads"
        staging.mkdir()
        downloads.mkdir()

        source_reports: list[dict[str, Any]] = []
        pubchem, pubchem_report = _obtain_archive(
            sources["pubchem_archive"], pubchem_archive, downloads
        )
        pubchem_report["member"] = _copy_locked_zip_member(
            pubchem,
            sources["pubchem_archive"],
            staging / "pubchem" / "train_1m.csv",
        )
        source_reports.append(pubchem_report)

        font, font_report = _obtain_archive(
            sources["dejavu_sans_archive"], font_archive, downloads
        )
        font_report["member"] = _copy_locked_zip_member(
            font,
            sources["dejavu_sans_archive"],
            staging / "ttf-ms-win10-1" / "arial.ttf",
        )
        source_reports.append(font_report)

        for source_id, target in (
            ("reaction_conditions", "conditions.txt"),
            ("inorganic_formulae", "inorganic.html"),
        ):
            spec = sources[source_id]
            relative = _safe_relative(spec.get("path"), f"{source_id}.path")
            source = lock_path.parent / relative
            report = _verify_file(source, spec, source_id)
            shutil.copyfile(source, staging / target)
            source_reports.append({"id": source_id, "origin": str(source), **report})

        asset_report = verify_asset_lock(staging, lock_path, verify_runtime=False)
        expected_files = {
            "conditions.txt",
            "inorganic.html",
            "pubchem/train_1m.csv",
            "ttf-ms-win10-1/arial.ttf",
        }
        observed_files = {
            path.relative_to(staging).as_posix()
            for path in staging.rglob("*")
            if path.is_file()
        }
        if observed_files != expected_files:
            raise ValueError(
                f"public PT asset closure drift: {sorted(observed_files)} != {sorted(expected_files)}"
            )
        os.replace(staging, output_root)

    return {
        "schema_version": 1,
        "release_id": document.get("release_id"),
        "asset_root": str(output_root),
        "lock": str(lock_path),
        "lock_sha256": _sha256(lock_path),
        "sources": source_reports,
        "assets": asset_report["assets"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--asset-lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--pubchem-archive", type=Path)
    parser.add_argument("--font-archive", type=Path)
    args = parser.parse_args()
    report = prepare_public_assets(
        args.output_root,
        args.asset_lock,
        pubchem_archive=args.pubchem_archive,
        font_archive=args.font_archive,
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
