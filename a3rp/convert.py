"""Convert arrow and reaction sequences to normalized RxnScribe predictions."""

import argparse
import json
import math
import re
from pathlib import Path

ARROW_IDS = {"<sin>": 2, "<bid>": 3, "<m21>": 4, "<12m>": 5, "<m2m>": 6, "<nor>": 8}
ROLES = (
    ("reactants", "<rct>", "<cnd>"),
    ("conditions", "<cnd>", "<prd>"),
    ("products", "<prd>", None),
)
COORDS = r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*"
ARROW = re.compile(r"<arw>\s*" + COORDS + "(" + "|".join(ARROW_IDS) + ")")
ENTITY = re.compile(COORDS + "(<mol>|<txt>)")
CHAT = re.compile(r"<\|(?:im_end|im_start|endoftext|end|start)\|>")


def parse(text, width, height):
    """Preserve partial reactions. A missing section contributes an empty list."""
    if not isinstance(text, str) or width <= 0 or height <= 0:
        raise ValueError("Expected text and positive image dimensions")

    def boxes(pattern, part):
        for match in pattern.finditer(part):
            try:
                bbox = [
                    float(a) / b for a, b in zip(match.groups()[:4], (width, height, width, height))
                ]
            except ValueError:
                continue
            if all(map(math.isfinite, bbox)):
                yield bbox, match[5]

    text = CHAT.sub("", text).strip()
    arrows = [dict(bbox=b, category_id=ARROW_IDS[t], type=t) for b, t in boxes(ARROW, text)]
    reactions = []
    for part in text.split("<rxn>")[1:]:
        reaction = {}
        for role, start, end in ROLES:
            section = part.partition(start)[2]
            if end:
                section = section.partition(end)[0]
            reaction[role] = [
                dict(
                    category="[Mol]" if t == "<mol>" else "[Txt]",
                    bbox=b,
                    category_id=1 if t == "<mol>" else 2,
                )
                for b, t in boxes(ENTITY, section)
            ]
        reactions.append(reaction)
    return dict(arrows=arrows, reactions=reactions)


def index(rows):
    mapping = {r["file_name"]: r for r in rows}
    if len(mapping) != len(rows):
        raise ValueError("Duplicate file_name")
    return mapping


def convert(raw, references=()):
    by_name = index(references)
    output = []
    for name, row in index(raw).items():
        dims = row if "width" in row and "height" in row else by_name.get(name)
        if not dims:
            raise ValueError(
                f"Missing dimensions for {name}. Provide --annotations or include width and height."
            )
        output.append(dict(file_name=name, **parse(row["raw_text"], dims["width"], dims["height"])))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument(
        "--annotations",
        type=Path,
        help="Use GT dimensions for raw records without width and height",
    )
    p.add_argument("--output", type=Path, default=Path("predictions.json"))
    a = p.parse_args()
    raw = json.loads(a.input.read_text())["raw"]
    refs = json.loads(a.annotations.read_text())["images"] if a.annotations else []
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"predictions": convert(raw, refs)}, indent=2) + "\n")


if __name__ == "__main__":
    main()
