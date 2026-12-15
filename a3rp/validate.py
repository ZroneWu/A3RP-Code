from typing import Any


def validate_annotation_structure(annotation: dict[str, Any]) -> None:
    """Check local box, reaction and arrow references."""
    boxes = annotation.get("bboxes")
    reactions = annotation.get("reactions")
    arrows = annotation.get("arrows")
    if (
        not isinstance(boxes, list)
        or not isinstance(reactions, list)
        or not isinstance(arrows, list)
    ):
        raise ValueError("annotation requires bboxes, reactions and arrows lists")
    ids = [int(box["id"]) for box in boxes]
    if ids != list(range(len(boxes))):
        raise ValueError("bbox ids must follow array order")
    id_set = set(ids)
    arrow_set = set(map(int, arrows))
    if not arrow_set <= id_set:
        raise ValueError("arrow references an unknown bbox")
    for reaction in reactions:
        for role in ("reactants", "conditions", "products"):
            if not set(map(int, reaction.get(role, []))) <= id_set:
                raise ValueError(f"reaction.{role} references an unknown bbox")


def validate_annotation(annotation: dict[str, Any], align: dict[str, Any]) -> None:
    validate_annotation_structure(annotation)
    reactions = annotation["reactions"]
    arrow_set = set(map(int, annotation["arrows"]))

    forward = {
        int(key): [int(v) for v in values]
        for key, values in align.get("arrow_to_reactions", {}).items()
    }
    inverse = {
        int(key): [int(v) for v in values]
        for key, values in align.get("reaction_to_arrows", {}).items()
    }
    if set(forward) != arrow_set:
        raise ValueError("align.arrow_to_reactions must contain every annotation arrow")
    special_arrows = set(map(int, align.get("non_reactive_arrows", []))) | set(
        map(int, align.get("abnormal_unmatched_arrows", []))
    )
    if not special_arrows <= arrow_set:
        raise ValueError("align special-arrow lists reference an unknown arrow")
    rebuilt = {index: [] for index in range(len(reactions))}
    for arrow_id, reaction_ids in forward.items():
        for reaction_id in reaction_ids:
            if reaction_id not in rebuilt:
                raise ValueError("align references an unknown reaction")
            rebuilt[reaction_id].append(arrow_id)
    if set(inverse) != set(rebuilt):
        raise ValueError("align.reaction_to_arrows must contain every reaction")
    for reaction_id, arrow_ids in inverse.items():
        if sorted(arrow_ids) != sorted(rebuilt[reaction_id]):
            raise ValueError("align forward/inverse mappings disagree")
    mapped_reactions = {reaction_id for reaction_id, arrow_ids in rebuilt.items() if arrow_ids}
    unmatched_reactions = set(map(int, align.get("unmatched_reactions", [])))
    if mapped_reactions & unmatched_reactions or mapped_reactions | unmatched_reactions != set(
        rebuilt
    ):
        raise ValueError("align must cover every reaction as mapped or unmatched")
