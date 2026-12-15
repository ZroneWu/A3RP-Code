"""Ground truth to DA, AR, APP and ASP sequences."""

from . import prompts
from .convert import ARROW_IDS, ROLES

ARROW_TAGS = {v: k for k, v in ARROW_IDS.items()}
OPERATORS = ("drop_prefix", "drop_suffix", "drop_center", "drop_edges")


def subset(ids, rng, operator=None):
    """Select an ordered subsequence for the privileged APP prompt."""
    n = len(ids)
    if n < 2:
        return ids
    if operator is None:
        choices = OPERATORS if n >= 3 else OPERATORS[:2]
        operator = rng.choices(choices, weights=(4, 4, 1, 1)[: len(choices)])[0]
    if operator == "drop_prefix":
        return ids[rng.randrange(1, n) :]
    if operator == "drop_suffix":
        return ids[: rng.randrange(1, n)]
    if n < 3 or operator not in OPERATORS:
        raise ValueError("Interior spans require at least three arrows and a known operator")
    left, right = sorted(rng.sample(range(1, n), 2))
    return ids[left:right] if operator == "drop_edges" else ids[:left] + ids[right:]


def coords(box):
    x, y, w, h = box["bbox"]
    return f"{x} {y} {x + w} {y + h}"


def reaction_text(reactions, boxes=None):
    lines = []
    for reaction in reactions:
        parts = ["<rxn>"]
        for role, tag, _ in ROLES:
            parts.append(tag)
            for item in reaction[role]:
                box = boxes[item] if boxes is not None else item
                parts.append(coords(box) + ("<mol>" if box["category_id"] == 1 else "<txt>"))
        lines.append("".join(parts))
    return "\n".join(lines)


def record(prompt, answer, image):
    return {
        "images": [str(image)],
        "messages": [
            {"role": "user", "content": "<image>" + prompt},
            {"role": "assistant", "content": answer},
        ],
    }


def targets(annotation, align, path, rng, subset_prob=0.25):
    boxes = annotation["bboxes"]
    ids = sorted(annotation["arrows"])

    def arrows(kept):
        return "\n".join(
            f"<arw> {coords(boxes[i])} {ARROW_TAGS[boxes[i]['category_id']]}" for i in kept
        )

    def reactions(kept):
        linked = dict.fromkeys(j for i in kept for j in align["arrow_to_reactions"][str(i)])
        return reaction_text((annotation["reactions"][j] for j in linked), boxes)

    arrow = arrows(ids)
    full = reactions(ids)
    selected = subset(ids, rng) if rng.random() < subset_prob else ids
    prompt = prompts.APP.format(
        arrow_recognition=arrows(selected) or "No arrow annotations are provided for this image."
    )
    return {
        "ar": record(" " + prompts.AR, arrow, path),
        "app": record(" " + prompt, reactions(selected), path),
        "asp": record(" " + prompts.ASP, arrow + "\n" + full, path),
    }
