"""Small diagram fixtures exercise the same interfaces as the public splits."""

import json
import random
import zipfile
from pathlib import Path

import pytest
import yaml
from PIL import Image

from a3rp.augment import augment
from a3rp.convert import convert, parse
from a3rp.download import extract
from a3rp.evaluate import evaluate
from a3rp.prepare import fit, rollout
from a3rp.targets import OPERATORS, subset, targets
from train.easyr1.reward import compute_score, consistency


def diagram():
    boxes = [
        {"id": i, "bbox": bbox, "category_id": category}
        for i, (bbox, category) in enumerate(
            [
                ([5, 12, 25, 22], 1),
                ([80, 12, 25, 22], 1),
                ([35, 20, 40, 5], 3),
                ([40, 40, 20, 5], 8),
            ]
        )
    ]
    rows = [
        {"reactants": [0], "conditions": [], "products": [1]},
        {"reactants": [1], "conditions": [], "products": [0]},
    ]
    annotation = dict(
        id=1, file_name="a.png", width=112, height=56, bboxes=boxes, arrows=[2, 3], reactions=rows
    )
    links = dict(
        arrow_to_reactions={"2": [0, 1], "3": []},
        reaction_to_arrows={"0": [2], "1": [2]},
        non_reactive_arrows=[3],
        unmatched_reactions=[],
    )
    return annotation, links


def test_targets_and_rewards():
    a, links = diagram()
    rows = targets(a, links, "a.png", random.Random(0), 0)
    text = rows["asp"]["messages"][1]["content"]
    assert text.count("<rxn>") == 2 and "<bid>" in text and "<nor>" in text
    assert "<arw>" not in rows["app"]["messages"][1]["content"]
    assert "<rxn>" not in rows["ar"]["messages"][1]["content"]
    pred = convert([{"file_name": "a.png", "raw_text": text}], [a])
    assert all(scores["f1"] == 1 for scores in evaluate([a], pred).values())
    item = rollout(Path("a.png"), a, links)
    scores = compute_score([{"response": text, "ground_truth": item["answer"]}])[0]
    assert scores["overall"] == pytest.approx(1)
    assert consistency([5, 7], [7, 5]) == 0
    assert consistency([5, 7], [5, 5, 7]) == 1
    assert consistency([5, 7], [8]) == 1


def test_partial_sequence_coverage_and_roles():
    a, _ = diagram()
    pred = parse("<|im_start|><rxn><rct>5 12 30 34<mol><cnd><|image_pad|>", 112, 56)
    assert pred["reactions"][0]["products"] == []
    assert len(pred["reactions"][0]["reactants"]) == 1
    changed = "<rxn><rct>5 12 30 34<mol><cnd>30 34 40 44<txt><prd>80 12 105 34<mol>"
    result = evaluate([a], [dict(file_name="a.png", **parse(changed, 112, 56))])
    assert result["hard"]["gold_hits"] == 0 and result["mol_only"]["gold_hits"] == 1
    with pytest.raises(ValueError):
        evaluate([a], [])
    with pytest.raises(ValueError):
        evaluate([a, a], [])


@pytest.mark.parametrize("mode", OPERATORS)
def test_subset_keeps_order(mode):
    ids = list(range(6))
    kept = subset(ids, random.Random(1), mode)
    assert 0 < len(kept) < 6 and kept == sorted(kept)
    assert (0 in kept) == (mode in ("drop_center", "drop_suffix"))
    assert (5 in kept) == (mode in ("drop_center", "drop_prefix"))


def test_augmented_geometry_and_links(tmp_path):
    a, links = diagram()
    Image.new("RGB", (112, 56), "white").save(tmp_path / "a.png")
    image, aug, align = augment([a], {"a.png": links}, tmp_path, 0, 1, max_parts=2)
    assert len(aug["arrows"]) == 4
    assert align["arrow_to_reactions"]["6"] == [2, 3]
    w, h = fit(image, aug["bboxes"], tmp_path / "out.png", max_side=84)
    assert w % 28 == h % 28 == 0
    for box in aug["bboxes"]:
        x, y, u, v = box["bbox"]
        assert 0 <= x < x + u <= w and 0 <= y < y + v <= h


def test_archive_paths(tmp_path):
    root = tmp_path / "rxnscribe/test"
    root.mkdir(parents=True)
    (root / "annotations.json").write_text(json.dumps({"images": [diagram()[0]]}))
    with zipfile.ZipFile(root / "images.zip", "w") as z:
        z.writestr("images/../a.png", b"")
    with pytest.raises(ValueError):
        extract(tmp_path, "test")


def test_training_schedule():
    root = Path(__file__).resolve().parents[1] / "train"
    for stage, lr, batch in [
        ("da", 1e-5, 64),
        ("ar", 1e-5, 64),
        ("app", 2e-5, 32),
        ("asp", 1e-5, 32),
    ]:
        conf = yaml.safe_load((root / "llamafactory" / (stage + ".yaml")).read_text())
        assert conf["learning_rate"] == lr and conf["warmup_ratio"] == 0.03
        assert (
            conf["per_device_train_batch_size"] * 8 * conf["gradient_accumulation_steps"] == batch
        )
        assert (
            conf["freeze_vision_tower"] == conf["freeze_multi_modal_projector"] == (stage == "asp")
        )
    cfg = yaml.safe_load((root / "easyr1/grpo.yaml").read_text())
    actor = cfg["worker"]["actor"]
    assert actor["clip_ratio_high"] == 0.2 and actor["clip_ratio_low"] == 0.15
    assert cfg["worker"]["rollout"]["n"] == 10 and cfg["worker"]["rollout"]["top_p"] == 0.97
    assert actor["optim"]["lr"] == 1.5e-5 and cfg["data"]["rollout_batch_size"] == 128
