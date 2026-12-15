"""Batch reward for EasyR1. See equations 2–4 of the paper."""

import json
import re
from collections import Counter

from a3rp.convert import ARROW_IDS, CHAT, parse
from a3rp.evaluate import arrow_matches, metrics, reaction_counts, rxn, safe_boxes

REWARD_NAME = "a3rp"
REWARD_TYPE = "batch"

BOX = r"(?:\d+(?:\.\d+)?\s+){3}\d+(?:\.\d+)?\s*"
TAGGED = r"(?:" + BOX + r"<(?:mol|txt)>\s*)"
ARROW = r"(?:<arw>\s*" + BOX + "(?:" + "|".join(ARROW_IDS) + r")\s*)"
REACTION = r"(?:<rxn>\s*<rct>\s*" + TAGGED + r"+<cnd>\s*" + TAGGED + r"*<prd>\s*" + TAGGED + r"+)"
GRAMMAR = re.compile(ARROW + "+" + REACTION + "+")


def ranked(ids):
    seen = Counter()
    for value in ids:
        seen[value] += 1
        yield value, seen[value]


def consistency(arrows, reactions):
    """Fraction of concordant pairs in the shared, occurrence-indexed sequences."""
    a, b = list(ranked(arrows)), list(ranked(reactions))
    positions = {key: i for i, key in enumerate(a)}
    indices = [positions[key] for key in b if key in positions]
    length = len(indices)
    if length < 2:
        return 1.0
    inversions = sum(x > y for i, x in enumerate(indices) for y in indices[i + 1 :])
    return 1 - 2 * inversions / (length * (length - 1))


def matched_anchors(image, inverse):
    """Map predictions to as-yet unmatched Soft Match references in diagram order."""
    used = set()
    for pred in image.pred_reactions:
        for i, gold in enumerate(image.gold_reactions):
            if i not in used and gold.compare(pred, mol_only=True, merge_condition=True):
                used.add(i)
                yield from inverse[str(i)]
                break


def score(text, gold, format_weight, f1_weight, order_weight):
    text = CHAT.sub("", text).strip()
    fmt = float(GRAMMAR.fullmatch(text) is not None)
    pred = parse(text, gold["width"], gold["height"])
    ids = arrow_matches(gold, pred["arrows"])
    with safe_boxes():
        image = rxn.ReactionImageData(gold, pred["reactions"])
        result = metrics(reaction_counts(image, True))
        order = consistency(ids, matched_anchors(image, gold["reaction_to_arrows"]))
    return dict(
        **result,
        format=fmt,
        order=order,
        overall=format_weight * fmt + f1_weight * result["f1"] + order_weight * order,
    )


def compute_score(reward_inputs, format_weight=0.1, f1_weight=0.7, order_weight=0.2):
    results = []
    for row in reward_inputs:
        gold = row["ground_truth"]
        if isinstance(gold, str):
            gold = json.loads(gold)
        results.append(score(row["response"], gold, format_weight, f1_weight, order_weight))
    return results
