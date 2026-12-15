#!/usr/bin/env python3
"""Render synthetic diagrams from a versioned asset collection."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from scripts.data.io_utils import dump_json, sha256
from scripts.data.pt_synthesis.pt_runtime import verify_asset_lock

PT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PT_ROOT.parents[2]
CATEGORY_CONFIG = {
    "cycle": {"module": "gen_cycle", "count": 40_000, "prefix": "cycle_{}"},
    "branch": {"module": "gen_branch", "count": 40_000, "prefix": "branch_{}"},
    "multi_line": {"module": "gen_multi_line", "count": 10_000, "prefix": "multi_line_{}"},
    "single_line": {"module": "gen_single_line", "count": 10_000, "prefix": "single_line_{}"},
}


def _positive(value: int, name: str) -> int:
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def prepare_empty_output_root(path: Path) -> Path:
    """Resolve a fresh output directory; resume/overwrite is intentionally unsupported."""

    output_root = path.resolve()
    if output_root.exists() and (output_root.is_symlink() or not output_root.is_dir()):
        raise ValueError(f"output root is not a directory: {output_root}")
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(
            "PT output root must be new or empty; this entrypoint does not implement "
            f"a resume/overwrite contract: {output_root}"
        )
    output_root.mkdir(parents=True, exist_ok=True)
    return output_root


def generator_output_path(path: Path, workspace_root: Path = PT_ROOT) -> str:
    """Preserve the original relative image paths inside a selected workspace."""

    try:
        return path.relative_to(workspace_root).as_posix()
    except ValueError:
        return str(path)


def prepare_postprocess_layout(output_root: Path, work_root: Path | None) -> tuple[Path, Path]:
    """Validate an external legacy-compatible workspace for the migrated postprocessors."""

    if work_root is None:
        raise ValueError("--postprocess requires an explicit --work-root outside the repository")
    resolved_work_root = work_root.resolve()
    resolved_output_root = output_root.resolve()
    if resolved_work_root == REPO_ROOT or REPO_ROOT in resolved_work_root.parents:
        raise ValueError(f"PT postprocess work root must be outside the repository: {REPO_ROOT}")
    expected_output_root = resolved_work_root / "stage_1" / "images"
    if resolved_output_root != expected_output_root:
        raise ValueError(
            "--postprocess requires --output-root to equal "
            f"<work-root>/stage_1/images: {expected_output_root}"
        )
    prepare_empty_output_root(resolved_work_root)
    return resolved_work_root, expected_output_root


def install_generator_import_paths() -> tuple[Path, Path, Path]:
    """Expose the three legacy bare-import roots without editing the migrated generators."""

    paths = (PT_ROOT, PT_ROOT / "stage_1", PT_ROOT / "data_utils")
    for path in paths:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return paths


def require_complete_category(
    rows: list[Any], output_dir: Path, requested_rows: int, category: str
) -> int:
    """Reject partial generator output before a complete manifest can be written."""

    successful_rows = sum(row is not None for row in rows)
    if len(rows) != requested_rows or successful_rows != requested_rows:
        raise RuntimeError(
            f"PT category {category} is incomplete: "
            f"returned={len(rows)}, successful={successful_rows}, requested={requested_rows}"
        )
    images = sorted(output_dir.glob("*.png"))
    if len(images) != requested_rows or any(path.is_symlink() or not path.is_file() for path in images):
        raise RuntimeError(
            f"PT category {category} image closure is incomplete: "
            f"images={len(images)}, requested={requested_rows}"
        )
    return successful_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--asset-lock", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--work-root",
        type=Path,
        help=(
            "new empty repository-external workspace required by --postprocess; "
            "--output-root must be <work-root>/stage_1/images"
        ),
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--categories", nargs="+", choices=tuple(CATEGORY_CONFIG), default=list(CATEGORY_CONFIG))
    parser.add_argument("--cycle-count", type=int, default=40_000)
    parser.add_argument("--branch-count", type=int, default=40_000)
    parser.add_argument("--multi-line-count", type=int, default=10_000)
    parser.add_argument("--single-line-count", type=int, default=10_000)
    parser.add_argument("--smoke-count", type=int, help="override every selected category without editing source")
    parser.add_argument(
        "--postprocess",
        action="store_true",
        help="also run the two migrated post-processing steps and emit pt_data.json",
    )
    parser.add_argument("--postprocess-workers", type=int, default=16)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.seed < 0:
        raise ValueError("seed must be non-negative")
    workers = _positive(args.workers, "workers")
    batch_size = _positive(args.batch_size, "batch-size")
    postprocess_workers = _positive(args.postprocess_workers, "postprocess-workers")
    preflight = verify_asset_lock(args.asset_root, args.asset_lock)
    if args.preflight_only:
        print(json.dumps(preflight, ensure_ascii=False, sort_keys=True))
        return 0

    counts = {
        "cycle": args.cycle_count,
        "branch": args.branch_count,
        "multi_line": args.multi_line_count,
        "single_line": args.single_line_count,
    }
    if args.smoke_count is not None:
        smoke_count = _positive(args.smoke_count, "smoke-count")
        counts = {name: smoke_count for name in counts}
    for category in args.categories:
        _positive(counts[category], f"{category}-count")

    generator_cwd = PT_ROOT
    if args.postprocess:
        if set(args.categories) != set(CATEGORY_CONFIG) or len(args.categories) != len(
            CATEGORY_CONFIG
        ):
            raise ValueError("--postprocess requires all four PT categories exactly once")
        generator_cwd, expected_output_root = prepare_postprocess_layout(
            args.output_root, args.work_root
        )
        args.output_root = expected_output_root
    elif args.work_root is not None:
        raise ValueError("--work-root is only valid together with --postprocess")

    output_root = prepare_empty_output_root(args.output_root)
    os.environ["A3RP_PT_ASSET_ROOT"] = str(args.asset_root.resolve(strict=True))
    install_generator_import_paths()
    previous_cwd = Path.cwd()
    category_reports: list[dict[str, Any]] = []
    try:
        os.chdir(generator_cwd)
        for category in args.categories:
            config = CATEGORY_CONFIG[category]
            module = importlib.import_module(str(config["module"]))
            output_dir = output_root / category
            output_dir.mkdir(parents=True, exist_ok=True)
            generator_output_dir = generator_output_path(output_dir, generator_cwd)
            rows = module.run_parallel_generation(
                module.generate_image_and_json,
                counts[category],
                generator_output_dir,
                str(config["prefix"]),
                max_workers=workers,
                batch_size=batch_size,
                seed=args.seed,
                seed_namespace=category,
            )
            successful_rows = require_complete_category(
                rows, output_dir, counts[category], category
            )
            json_path = Path(f"{output_dir}.json")
            category_reports.append(
                {
                    "category": category,
                    "requested_rows": counts[category],
                    "successful_rows": successful_rows,
                    "json": str(json_path),
                    "json_sha256": sha256(json_path),
                }
            )
    finally:
        os.chdir(previous_cwd)

    postprocess_report = None
    if args.postprocess:
        from scripts.data.pt_synthesis.stage_1.post_process import process_category
        from scripts.data.pt_synthesis.stage_1.post_process2 import (
            CATEGORIES,
            merge_pretrain,
        )

        pretrain_root = generator_cwd / "stage_1" / "pretrain"
        for category in CATEGORIES:
            process_category(
                category,
                max_workers=postprocess_workers,
                workspace_dir=generator_cwd,
                images_dir=output_root,
                pretrain_dir=pretrain_root,
            )
        pt_data = pretrain_root / "pt_data.json"
        merged = merge_pretrain(pretrain_root, pt_data, args.seed)
        expected_rows = sum(counts.values())
        if len(merged) != expected_rows:
            raise RuntimeError(
                f"PT postprocess row closure is incomplete: {len(merged)} != {expected_rows}"
            )
        for category in CATEGORIES:
            images = list((pretrain_root / category).glob("*.png"))
            if len(images) != counts[category] or any(
                path.is_symlink() or not path.is_file() for path in images
            ):
                raise RuntimeError(
                    f"PT postprocess image closure is incomplete for {category}: "
                    f"{len(images)} != {counts[category]}"
                )
        postprocess_report = {
            "workers": postprocess_workers,
            "rows": len(merged),
            "work_root": str(generator_cwd),
            "images_dir": str(output_root),
            "pretrain_dir": str(pretrain_root),
            "pt_data": str(pt_data),
            "pt_data_sha256": sha256(pt_data),
        }

    manifest = {
        "schema_version": 1,
        "status": "complete",
        "seed": args.seed,
        "sample_seed_algorithm": "sha256(global_seed:category:index)-first-64-bits",
        "workers": workers,
        "batch_size": batch_size,
        "asset_preflight": preflight,
        "categories": category_reports,
        "postprocess": postprocess_report,
    }
    manifest_path = output_root / "PT_SYNTHESIS_MANIFEST.json"
    dump_json(manifest_path, manifest, indent=2)
    print(json.dumps({**manifest, "manifest": str(manifest_path)}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
