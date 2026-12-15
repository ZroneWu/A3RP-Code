from __future__ import annotations

import hashlib
import json
import platform
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

import scripts.data.pt_synthesis.run as pt_run
from scripts.data.pt_synthesis.pt_runtime import seed_for_sample, verify_asset_lock
from scripts.data.pt_synthesis.run import (
    PT_ROOT,
    generator_output_path,
    install_generator_import_paths,
    prepare_empty_output_root,
    prepare_postprocess_layout,
    require_complete_category,
)
from scripts.data.pt_synthesis.stage_1.post_process import process_category
from scripts.data.pt_synthesis.stage_1.post_process2 import CATEGORIES, merge_pretrain

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = REPO_ROOT / "scripts/data/pt_synthesis/assets.lock.template.json"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_report(path: Path) -> tuple[int, int, str]:
    digest = hashlib.sha256()
    files = 0
    size = 0
    for member in sorted(path.rglob("*"), key=lambda item: item.relative_to(path).as_posix()):
        if not member.is_file():
            continue
        raw = member.read_bytes()
        digest.update(member.relative_to(path).as_posix().encode())
        digest.update(b"\0")
        digest.update(raw)
        digest.update(b"\0")
        files += 1
        size += len(raw)
    return files, size, digest.hexdigest()


def _asset_item(asset_id: str, path: Path, root: Path) -> dict[str, object]:
    relative = path.relative_to(root).as_posix()
    base: dict[str, object] = {
        "id": asset_id,
        "path": relative,
        "source_reference": f"owner-inventory:{asset_id}",
        "license_reference": f"owner-license-record:{asset_id}",
    }
    if path.is_dir():
        files, size, digest = _tree_report(path)
        return {
            **base,
            "kind": "directory",
            "files": files,
            "bytes": size,
            "sha256": digest,
            "required_members": ["arial.ttf"],
        }
    return {
        **base,
        "kind": "file",
        "bytes": path.stat().st_size,
        "sha256": _file_sha256(path),
    }


def test_pt_asset_lock_preflight_gates_files_tree_and_placeholders(tmp_path: Path) -> None:
    root = tmp_path / "assets"
    (root / "pubchem").mkdir(parents=True)
    (root / "pubchem/train_1m.csv").write_text("SMILES\nCC\n", encoding="utf-8")
    (root / "conditions.txt").write_text("['heat']\n", encoding="utf-8")
    (root / "inorganic.html").write_text("H<sub>2</sub>O\n", encoding="utf-8")
    fonts = root / "ttf-ms-win10-1"
    fonts.mkdir()
    (fonts / "arial.ttf").write_bytes(b"test-font")
    assets = [
        _asset_item("pubchem", root / "pubchem/train_1m.csv", root),
        _asset_item("conditions", root / "conditions.txt", root),
        _asset_item("inorganic", root / "inorganic.html", root),
        _asset_item("fonts", fonts, root),
    ]
    lock = tmp_path / "assets.lock.json"
    lock.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "assets": assets,
                "runtime": {"python": platform.python_version(), "packages": {"pytest": pytest.__version__}},
            }
        ),
        encoding="utf-8",
    )
    report = verify_asset_lock(root, lock)
    assert len(report["assets"]) == 4
    assert report["runtime"]["packages"]["pytest"] == pytest.__version__

    (root / "conditions.txt").write_text("['changed']\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bytes drift|sha256 drift"):
        verify_asset_lock(root, lock)
    with pytest.raises(ValueError, match="unresolved"):
        verify_asset_lock(root, TEMPLATE, verify_runtime=False)


def test_pt_sample_seed_is_stable_and_namespace_separated() -> None:
    assert seed_for_sample(42, "cycle:0") == seed_for_sample(42, "cycle:0")
    assert seed_for_sample(42, "cycle:0") != seed_for_sample(42, "branch:0")
    assert seed_for_sample(42, "cycle:0") != seed_for_sample(42, "cycle:1")
    with pytest.raises(ValueError, match="non-negative"):
        seed_for_sample(-1, "cycle:0")


def test_pt_output_root_is_fail_closed_and_canonical_paths_stay_relative(tmp_path: Path) -> None:
    output = prepare_empty_output_root(tmp_path / "new")
    assert output.is_dir()
    (output / "old.png").write_bytes(b"old")
    with pytest.raises(ValueError, match="new or empty"):
        prepare_empty_output_root(output)
    assert generator_output_path(PT_ROOT / "stage_1/images/cycle") == "stage_1/images/cycle"
    assert generator_output_path(tmp_path / "external") == str(tmp_path / "external")


def test_pt_postprocess_requires_an_external_legacy_workspace(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="explicit --work-root"):
        prepare_postprocess_layout(tmp_path / "stage_1/images", None)
    with pytest.raises(ValueError, match="outside the repository"):
        prepare_postprocess_layout(PT_ROOT / "forbidden/stage_1/images", PT_ROOT / "forbidden")
    with pytest.raises(ValueError, match="<work-root>/stage_1/images"):
        prepare_postprocess_layout(tmp_path / "wrong-images", tmp_path / "work")

    work_root = tmp_path / "work"
    expected_images = work_root / "stage_1" / "images"
    resolved_work, resolved_images = prepare_postprocess_layout(expected_images, work_root)
    assert resolved_work == work_root.resolve()
    assert resolved_images == expected_images.resolve()
    assert work_root.is_dir() and not any(work_root.iterdir())


def test_pt_postprocess_can_read_and_write_entirely_outside_source_tree(tmp_path: Path) -> None:
    work_root = tmp_path / "work"
    images_root = work_root / "stage_1" / "images"
    source_images = images_root / "single_line"
    source_images.mkdir(parents=True)
    source_image = source_images / "single_line_0.png"
    Image.new("RGB", (29, 30), "white").save(source_image)
    rows = [
        {
            "messages": [
                {"role": "user", "content": "<image>legacy"},
                {"role": "assistant", "content": "0 0 1000 1000<mol>"},
            ],
            "images": ["stage_1/images/single_line/single_line_0.png"],
        }
    ]
    (images_root / "single_line.json").write_text(json.dumps(rows), encoding="utf-8")
    pretrain_root = work_root / "stage_1" / "pretrain"
    source_pretrain_existed = (PT_ROOT / "stage_1" / "pretrain").exists()

    process_category(
        "single_line",
        max_workers=1,
        workspace_dir=work_root,
        images_dir=images_root,
        pretrain_dir=pretrain_root,
    )

    output_image = pretrain_root / "single_line" / "single_line_0.png"
    with Image.open(output_image) as image:
        assert image.size == (56, 56)
    converted = json.loads((pretrain_root / "single_line.json").read_text(encoding="utf-8"))
    assert converted[0]["images"] == ["stage_1/pretrain/single_line/single_line_0.png"]
    assert converted[0]["messages"][1]["content"] == "0 0 29 30<mol>"
    assert (PT_ROOT / "stage_1" / "pretrain").exists() == source_pretrain_existed


def test_pt_run_postprocess_keeps_all_generated_files_in_external_work_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset_root = tmp_path / "assets"
    asset_root.mkdir()
    asset_lock = tmp_path / "asset-lock.json"
    asset_lock.write_text("{}", encoding="utf-8")
    work_root = tmp_path / "pt-work"
    output_root = work_root / "stage_1" / "images"
    source_pretrain_existed = (PT_ROOT / "stage_1" / "pretrain").exists()

    def fake_parallel_generation(
        _generate_func: object,
        image_num: int,
        output_dir: str,
        prefix: str,
        **_kwargs: object,
    ) -> list[dict[str, object]]:
        assert image_num == 1
        relative_output = Path(output_dir)
        actual_output = relative_output if relative_output.is_absolute() else Path.cwd() / relative_output
        actual_output.mkdir(parents=True, exist_ok=True)
        image_name = f"{prefix.format(0)}.png"
        Image.new("RGB", (28, 28), "white").save(actual_output / image_name)
        rows: list[dict[str, object]] = [
            {
                "messages": [
                    {"role": "user", "content": "<image>legacy"},
                    {"role": "assistant", "content": "0 0 1000 1000<mol>"},
                ],
                "images": [(relative_output / image_name).as_posix()],
            }
        ]
        Path(f"{actual_output}.json").write_text(json.dumps(rows), encoding="utf-8")
        return rows

    fake_module = types.SimpleNamespace(
        generate_image_and_json=object(), run_parallel_generation=fake_parallel_generation
    )
    monkeypatch.setattr(pt_run, "verify_asset_lock", lambda *_args, **_kwargs: {"ok": True})
    monkeypatch.setattr(pt_run.importlib, "import_module", lambda _name: fake_module)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pt-run",
            "--asset-root",
            str(asset_root),
            "--asset-lock",
            str(asset_lock),
            "--work-root",
            str(work_root),
            "--output-root",
            str(output_root),
            "--seed",
            "42",
            "--smoke-count",
            "1",
            "--workers",
            "1",
            "--batch-size",
            "1",
            "--postprocess",
            "--postprocess-workers",
            "1",
        ],
    )

    assert pt_run.main() == 0
    pretrain_root = work_root / "stage_1" / "pretrain"
    merged = json.loads((pretrain_root / "pt_data.json").read_text(encoding="utf-8"))
    assert len(merged) == 4
    assert all(Path(row["images"][0]).parts[0] in CATEGORIES for row in merged)
    manifest = json.loads(
        (output_root / "PT_SYNTHESIS_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert manifest["postprocess"]["work_root"] == str(work_root.resolve())
    assert (PT_ROOT / "stage_1" / "pretrain").exists() == source_pretrain_existed


def test_pt_thin_wrapper_exposes_runtime_to_migrated_bare_imports() -> None:
    generator_paths = install_generator_import_paths()
    assert generator_paths == (PT_ROOT, PT_ROOT / "stage_1", PT_ROOT / "data_utils")
    assert all(str(path) in sys.path for path in generator_paths)
    from pt_runtime import seed_for_sample as migrated_seed_for_sample

    assert migrated_seed_for_sample(42, "cycle:0") == seed_for_sample(42, "cycle:0")


def test_pt_category_manifest_refuses_partial_generation(tmp_path: Path) -> None:
    output = tmp_path / "cycle"
    output.mkdir()
    (output / "cycle_0.png").write_bytes(b"image")
    assert require_complete_category([{"images": ["cycle_0.png"]}], output, 1, "cycle") == 1

    with pytest.raises(RuntimeError, match="incomplete"):
        require_complete_category([None], output, 1, "cycle")
    with pytest.raises(RuntimeError, match="image closure"):
        require_complete_category(
            [{"images": ["cycle_0.png"]}, {"images": ["cycle_1.png"]}],
            output,
            2,
            "cycle",
        )


def test_pt_merge_is_repeatable_for_fixed_seed(tmp_path: Path) -> None:
    pretrain = tmp_path / "pretrain"
    pretrain.mkdir()
    for category in CATEGORIES:
        rows = [
            {
                "messages": [{"role": "user", "content": "<image>"}],
                "images": [f"stage_1/pretrain/{category}/{category}-{index}.png"],
            }
            for index in range(3)
        ]
        (pretrain / f"{category}.json").write_text(json.dumps(rows), encoding="utf-8")
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    merge_pretrain(pretrain, first, 20260725)
    merge_pretrain(pretrain, second, 20260725)
    assert first.read_bytes() == second.read_bytes()
    merged = json.loads(first.read_text(encoding="utf-8"))
    assert len(merged) == 12
    assert all(Path(row["images"][0]).parts[0] in CATEGORIES for row in merged)
