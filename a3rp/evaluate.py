"""Evaluate normalized predictions with the RxnScribe protocol and typed arrow IoU."""

import argparse
import json
import math
from contextlib import contextmanager
from pathlib import Path

from evaluation.official_rxnscribe import data as rxn

from .convert import index


@contextmanager
def safe_boxes():
    """Give malformed boxes zero overlap while keeping them in the denominator."""

    def valid(b):
        return (
            b.x1 < b.x2 and b.y1 < b.y2 and all(math.isfinite(v) for v in (b.x1, b.y1, b.x2, b.y2))
        )

    iou, empty = rxn.get_iou, rxn.BBox.is_empty
    try:
        rxn.get_iou = lambda a, b: iou(a, b) if valid(a) and valid(b) else 0.0
        rxn.BBox.is_empty = property(lambda b: valid(b) and empty.fget(b))
        yield
    finally:
        rxn.get_iou, rxn.BBox.is_empty = iou, empty


def reaction_counts(image, soft):
    gold, pred = image.evaluate(mol_only=soft, merge_condition=soft)
    return sum(gold), len(gold), sum(pred), len(pred)


def metrics(counts):
    gh, ng, ph, np = counts
    r = gh / ng if ng else 0.0
    p = ph / np if np else 0.0
    return dict(
        precision=p,
        recall=r,
        f1=2 * p * r / (p + r) if p + r else 0.0,
        gold_hits=gh,
        gold_total=ng,
        pred_hits=ph,
        pred_total=np,
    )


def overlap(a, b):
    x, y, u, v = a
    X, Y, U, V = b
    inter = max(0, min(u, U) - max(x, X)) * max(0, min(v, V) - max(y, Y))
    union = (u - x) * (v - y) + (U - X) * (V - Y) - inter
    return inter / union if union > 0 else 0.0


def arrow_matches(gold, arrows, threshold=0.4):
    """Greedily match like classes by descending IoU, breaking ties in row order."""
    possible = []
    boxes = {b["id"]: b for b in gold["bboxes"]}
    for i in gold["arrows"]:
        box = boxes[i]
        x, y, w, h = box["bbox"]
        W, H = gold["width"], gold["height"]
        coords = (x / W, y / H, (x + w) / W, (y + h) / H)
        for j, arrow in enumerate(arrows):
            if arrow["category_id"] == box["category_id"]:
                score = overlap(coords, arrow["bbox"])
                if score >= threshold:
                    possible.append((score, i, j))
    seen = set()
    matches = {}
    for _, i, j in sorted(possible, key=lambda pair: -pair[0]):
        if i not in seen and j not in matches:
            matches[j] = i
            seen.add(i)
    return [matches[j] for j in sorted(matches)]


def evaluate(images, predictions):
    refs = index(images)
    rows = index(predictions)
    if not refs or refs.keys() != rows.keys():
        raise ValueError(
            f"Expected one prediction per reference. Missing {len(refs.keys() - rows.keys())}, extra {len(rows.keys() - refs.keys())}."
        )
    counts = {"hard": [], "mol_only": [], "arrows": []}
    with safe_boxes():
        for name, gold in refs.items():
            row = rows[name]
            image = rxn.ReactionImageData(gold, row["reactions"])
            for key in ("hard", "mol_only"):
                counts[key].append(reaction_counts(image, key == "mol_only"))
            hits = len(arrow_matches(gold, row["arrows"]))
            counts["arrows"].append((hits, len(gold["arrows"]), hits, len(row["arrows"])))
    return {key: metrics(list(map(sum, zip(*values)))) for key, values in counts.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    scores = evaluate(
        json.loads(args.annotations.read_text())["images"],
        json.loads(args.predictions.read_text())["predictions"],
    )
    result = json.dumps(scores, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
