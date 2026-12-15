#!/usr/bin/env python3
"""Create a Transformers-4.56-compatible view of an ASP checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

OPTIONAL_TOKENIZER_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "merges.txt",
    "special_tokens_map.json",
    "video_preprocessor_config.json",
    "vocab.json",
)


def read_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"required checkpoint file is missing: {path.name}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"checkpoint JSON must contain an object: {path.name}")
    return value


def normalized_config(checkpoint: Path) -> dict[str, Any]:
    config = read_object(checkpoint / "config.json")
    text_config = config.get("text_config")
    if config.get("model_type") != "qwen2_5_vl" or not isinstance(text_config, dict):
        raise ValueError("checkpoint must use the Qwen2.5-VL architecture")
    parameters = text_config.get("rope_parameters")
    if isinstance(parameters, dict):
        section = parameters.get("mrope_section")
        theta = parameters.get("rope_theta")
        rope_type = parameters.get("type")
        if (
            not isinstance(section, list)
            or not all(isinstance(value, int) and value > 0 for value in section)
            or not isinstance(theta, int | float)
            or theta <= 0
            or not isinstance(rope_type, str)
        ):
            raise ValueError("checkpoint has invalid Qwen2.5-VL RoPE parameters")
        text_config["rope_scaling"] = {
            "type": rope_type,
            "mrope_section": section,
        }
        text_config["rope_theta"] = float(theta)
    elif "rope_scaling" not in text_config or "rope_theta" not in text_config:
        raise ValueError("checkpoint does not contain compatible RoPE metadata")
    return config


def normalized_tokenizer_config(checkpoint: Path) -> dict[str, Any]:
    config = read_object(checkpoint / "tokenizer_config.json")
    config.pop("extra_special_tokens", None)
    return config


def normalized_preprocessor_config(checkpoint: Path) -> dict[str, Any]:
    legacy = checkpoint / "preprocessor_config.json"
    if legacy.is_file():
        config = read_object(legacy)
    else:
        processor = read_object(checkpoint / "processor_config.json")
        image_processor = processor.get("image_processor")
        if not isinstance(image_processor, dict):
            raise ValueError("processor_config.json has no image_processor object")
        config = dict(image_processor)
    if config.get("image_processor_type") == "Qwen2VLImageProcessorFast":
        config["image_processor_type"] = "Qwen2VLImageProcessor"
    size = config.get("size")
    if isinstance(size, dict):
        config.setdefault("max_pixels", size.get("longest_edge"))
        config.setdefault("min_pixels", size.get("shortest_edge"))
    return config


def weight_files(checkpoint: Path) -> list[Path]:
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        weight_map = read_object(index).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("model.safetensors.index.json has no weight map")
        names = sorted(set(weight_map.values()))
        if not all(isinstance(name, str) and Path(name).name == name for name in names):
            raise ValueError("model index contains an unsafe shard path")
        files = [checkpoint / name for name in names]
        if not all(path.is_file() for path in files):
            raise ValueError("model index references a missing shard")
        return [index, *files]
    model = checkpoint / "model.safetensors"
    if not model.is_file():
        raise ValueError("checkpoint has no safetensors model weights")
    return [model]


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def build_model_view(checkpoint: Path, output: Path) -> dict[str, Any]:
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_dir():
        raise ValueError(f"checkpoint is not a directory: {checkpoint}")
    output = Path(os.path.abspath(output))
    if os.path.lexists(output):
        raise ValueError(f"refusing existing RL model view: {output}")
    config = normalized_config(checkpoint)
    tokenizer_config = normalized_tokenizer_config(checkpoint)
    preprocessor_config = normalized_preprocessor_config(checkpoint)
    weights = weight_files(checkpoint)
    for name in ("tokenizer.json", "generation_config.json"):
        if not (checkpoint / name).is_file():
            raise ValueError(f"required checkpoint file is missing: {name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.stage-", dir=output.parent))
    try:
        for name in ("tokenizer.json", "generation_config.json", *OPTIONAL_TOKENIZER_FILES):
            source = checkpoint / name
            if source.is_file():
                shutil.copyfile(source, stage / name)
        write_json(stage / "config.json", config)
        write_json(stage / "tokenizer_config.json", tokenizer_config)
        write_json(stage / "preprocessor_config.json", preprocessor_config)
        for source in weights:
            destination = stage / source.name
            if source.name == "model.safetensors.index.json":
                shutil.copyfile(source, destination)
            else:
                destination.symlink_to(source)

        from transformers import AutoConfig, AutoProcessor, AutoTokenizer

        loaded = AutoConfig.from_pretrained(stage, trust_remote_code=True)
        if loaded.text_config.rope_theta != config["text_config"]["rope_theta"]:
            raise ValueError("normalized rope_theta differs")
        AutoTokenizer.from_pretrained(stage, trust_remote_code=True)
        AutoProcessor.from_pretrained(stage, trust_remote_code=True)

        summary = {
            "schema_version": 1,
            "source_checkpoint": str(checkpoint),
            "model_type": config["model_type"],
            "weight_files": [path.name for path in weights],
            "transformers_compatibility": "4.56",
        }
        os.rename(stage, output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only == (args.output is not None):
        parser.error("choose exactly one of --check-only or --output")
    if args.check_only:
        with tempfile.TemporaryDirectory(prefix="a3rp-rl-model-view-check-") as temporary:
            summary = build_model_view(args.checkpoint, Path(temporary) / "model-view")
    else:
        summary = build_model_view(args.checkpoint, args.output)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
