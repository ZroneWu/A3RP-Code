"""Compose, rotate and mirror diagrams with their boxes and alignment maps."""

import copy
import random
from typing import Any

from PIL import Image

from .validate import validate_annotation


def _xyxy(box: dict[str, Any]) -> list[float]:
    x, y, width, height = box["bbox"]
    return [float(x), float(y), float(x + width), float(y + height)]


def _set_xyxy(box: dict[str, Any], values: list[float]) -> None:
    x1, y1, x2, y2 = values
    box["bbox"] = [x1, y1, x2 - x1, y2 - y1]


def _translate(annotation: dict[str, Any], dx: int, dy: int) -> None:
    for box in annotation["bboxes"]:
        x1, y1, x2, y2 = _xyxy(box)
        _set_xyxy(box, [x1 + dx, y1 + dy, x2 + dx, y2 + dy])


def _offset_annotation(annotation: dict[str, Any], bbox_offset: int) -> None:
    for box in annotation["bboxes"]:
        box["id"] = int(box["id"]) + bbox_offset
    for reaction in annotation["reactions"]:
        for role in ("reactants", "conditions", "products"):
            reaction[role] = [int(value) + bbox_offset for value in reaction.get(role, [])]
    annotation["arrows"] = [int(value) + bbox_offset for value in annotation.get("arrows", [])]


def _int_list(value: Any) -> list[int]:
    if value is None:
        return []
    if not isinstance(value, list):
        value = [value]
    return [int(item) for item in value]


def normalize_align(raw: dict[str, Any]) -> dict[str, Any]:
    inverse = raw.get("reaction_to_arrows", raw.get("reaction_to_arrow", {}))
    return {
        "arrow_to_reactions": {
            str(int(key)): _int_list(value)
            for key, value in raw.get("arrow_to_reactions", {}).items()
        },
        "reaction_to_arrows": {str(int(key)): _int_list(value) for key, value in inverse.items()},
        "non_reactive_arrows": _int_list(raw.get("non_reactive_arrows", [])),
        "abnormal_unmatched_arrows": _int_list(raw.get("abnormal_unmatched_arrows", [])),
        "unmatched_reactions": _int_list(raw.get("unmatched_reactions", [])),
        "need_check": bool(raw.get("need_check", False)),
    }


def _offset_align(raw: dict[str, Any], bbox_offset: int, reaction_offset: int) -> dict[str, Any]:
    align = normalize_align(raw)
    return {
        "arrow_to_reactions": {
            str(int(arrow_id) + bbox_offset): [value + reaction_offset for value in reaction_ids]
            for arrow_id, reaction_ids in align["arrow_to_reactions"].items()
        },
        "reaction_to_arrows": {
            str(int(reaction_id) + reaction_offset): [value + bbox_offset for value in arrow_ids]
            for reaction_id, arrow_ids in align["reaction_to_arrows"].items()
        },
        "non_reactive_arrows": [value + bbox_offset for value in align["non_reactive_arrows"]],
        "abnormal_unmatched_arrows": [
            value + bbox_offset for value in align["abnormal_unmatched_arrows"]
        ],
        "unmatched_reactions": [value + reaction_offset for value in align["unmatched_reactions"]],
        "need_check": align["need_check"],
    }


def _merge_align(
    parts: list[dict[str, Any]],
    source_names: list[str],
    partition: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "arrow_to_reactions": {},
        "reaction_to_arrows": {},
        "non_reactive_arrows": [],
        "abnormal_unmatched_arrows": [],
        "unmatched_reactions": [],
        "origin_images": source_names,
    }
    for part in parts:
        result["arrow_to_reactions"].update(part["arrow_to_reactions"])
        result["reaction_to_arrows"].update(part["reaction_to_arrows"])
        for key in ("non_reactive_arrows", "abnormal_unmatched_arrows", "unmatched_reactions"):
            result[key].extend(part[key])
    result["need_check"] = any(part.get("need_check") for part in parts) or bool(
        result["abnormal_unmatched_arrows"] or result["unmatched_reactions"]
    )
    if partition is not None:
        result["source_partition"] = partition
    return result


def _rotate90(annotation: dict[str, Any], old_width: int) -> None:
    for box in annotation["bboxes"]:
        x1, y1, x2, y2 = _xyxy(box)
        _set_xyxy(box, [y1, old_width - x2, y2, old_width - x1])


def _hflip(annotation: dict[str, Any], width: int) -> None:
    for box in annotation["bboxes"]:
        x1, y1, x2, y2 = _xyxy(box)
        _set_xyxy(box, [width - x2, y1, width - x1, y2])


def _select_sources(rng: random.Random, source_index: int, count: int, max_parts: int) -> list[int]:
    selected = [source_index]
    while len(selected) < max_parts and source_index % 2 == rng.randrange(2):
        selected.append((source_index + rng.randrange(count)) % count)
    return selected


def augment(images, aligns, image_root, source_index, seed, max_parts=4):
    rng = random.Random(seed)
    selected = _select_sources(rng, source_index, len(images), max_parts)
    source_names = [images[index]["file_name"] for index in selected]
    pil_parts: list[Image.Image] = []
    try:
        for name in source_names:
            pil_parts.append(Image.open(image_root / name).convert("RGB"))
        annotation = copy.deepcopy(images[selected[0]])
        align_parts = [_offset_align(aligns[source_names[0]], 0, 0)]
        canvas = pil_parts[0]
        for selected_index, next_image in zip(selected[1:], pil_parts[1:], strict=True):
            next_annotation = copy.deepcopy(images[selected_index])
            current_width, current_height = canvas.size
            merged_width = max(current_width, next_image.width)
            if current_width > next_image.width:
                current_x, next_x = 0, rng.randint(0, current_width - next_image.width)
            else:
                current_x, next_x = rng.randint(0, next_image.width - current_width), 0
            _translate(annotation, current_x, 0)
            _translate(next_annotation, next_x, current_height)
            bbox_offset = len(annotation["bboxes"])
            reaction_offset = len(annotation["reactions"])
            _offset_annotation(next_annotation, bbox_offset)
            align_parts.append(
                _offset_align(aligns[next_annotation["file_name"]], bbox_offset, reaction_offset)
            )
            merged = Image.new("RGB", (merged_width, current_height + next_image.height), "white")
            merged.paste(canvas, (current_x, 0))
            merged.paste(next_image, (next_x, current_height))
            canvas = merged
            annotation["bboxes"].extend(next_annotation["bboxes"])
            annotation["reactions"].extend(next_annotation["reactions"])
            annotation["arrows"].extend(next_annotation["arrows"])

        rotate = rng.random() < 0.5
        flip = rng.random() < 0.5
        if rotate:
            old_width = canvas.width
            canvas = canvas.transpose(Image.Transpose.ROTATE_90)
            _rotate90(annotation, old_width)
        if flip:
            canvas = canvas.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            _hflip(annotation, canvas.width)

        annotation["width"], annotation["height"] = canvas.size
        align = _merge_align(align_parts, source_names)
        validate_annotation(annotation, align)
        return canvas.copy(), annotation, align
    finally:
        for im in pil_parts:
            im.close()
