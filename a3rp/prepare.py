"""Prepare synthetic or real diagrams for LLaMA-Factory and EasyR1."""

import argparse
import json
import random
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

from PIL import Image

from . import prompts
from .augment import augment
from .convert import parse
from .download import SPLITS
from .targets import reaction_text, record, targets
from .validate import validate_annotation


def fit(image, boxes, output, max_side=1000):
    """Use the same 28-pixel grid for the saved PNG and all target coordinates."""
    w, h = image.size
    scale = min(1, (max_side // 28 * 28) / max(w, h))
    W, H = [max(28, round(x * scale / 28) * 28) for x in (w, h)]
    output.parent.mkdir(parents=True, exist_ok=True)
    if image.size != (W, H):
        image = image.resize((W, H), Image.Resampling.LANCZOS)
    image.save(output, compress_level=2)
    for box in boxes:
        x, y, bw, bh = box["bbox"]
        x1, y1 = max(0, min(W - 1, round(x * W / w))), max(0, min(H - 1, round(y * H / h)))
        x2, y2 = min(W, round((x + bw) * W / w)), min(H, round((y + bh) * H / h))
        box["bbox"] = [x1, y1, max(1, x2 - x1), max(1, y2 - y1)]
    return W, H


def write(stream, row):
    stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def diagrams(src, generated):
    if generated is None:
        with (src / "annotations.jsonl").open() as f:
            yield from map(json.loads, f)
        return
    for entry in json.loads((generated / "pt_data.json").read_text()):
        name = entry["images"][0].removeprefix("../data/pt_image/")
        # A unit canvas keeps the original pixel coordinates during parsing.
        reactions = parse(entry["messages"][1]["content"], 1, 1)["reactions"]
        for reaction in reactions:
            for boxes in reaction.values():
                for box in boxes:
                    x, y, u, v = map(round, box["bbox"])
                    box["bbox"] = [x, y, u - x, v - y]
        yield {"file_name": name, "reactions": reactions}


def synthetic(args):
    src = args.root / "synthetic"
    image_dir = args.generated or src / "images"
    with (args.output / "da.jsonl").open("w") as stream:
        for row in islice(diagrams(src, args.generated), args.limit):
            name = row["file_name"]
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"Expected relative image path, got {name}")
            original = image_dir / name
            target = args.output / "images" / "da" / name
            with Image.open(original) as im:
                if max(im.size) <= 1000 and all(x % 28 == 0 for x in im.size):
                    target = original
                else:
                    boxes = (b for r in row["reactions"] for role in r.values() for b in role)
                    fit(im, boxes, target)
            write(stream, record(prompts.DA, reaction_text(row["reactions"]), target.resolve()))


def load(src):
    images = json.loads((src / "annotations.json").read_text())["images"]
    aligns = json.loads((src / "align.json").read_text())
    for a in images:
        validate_annotation(a, aligns[a["file_name"]])
    return images, aligns


def rollout(path, annotation, align):
    answer = {**annotation, "reaction_to_arrows": align["reaction_to_arrows"]}
    return {
        "prompt": "<image>",
        "images": [str(path.resolve())],
        "answer": json.dumps(answer, separators=(",", ":")),
    }


def real(args):
    with ExitStack() as stack:
        files = {
            k: stack.enter_context((args.output / (k + ".jsonl")).open("w"))
            for k in ("ar", "app", "asp", "rl", "val")
        }
        for partition, split in enumerate(
            ["rxnscribe", "robustrdp"] if args.robustrdp else ["rxnscribe"]
        ):
            src = args.root / SPLITS[split]
            images, aligns = load(src)
            if args.limit:
                images = images[: args.limit]
            for i in range(args.factor * len(images)):
                seed = args.seed + partition * 100000000 + i
                im, a, link = augment(images, aligns, src / "images", i % len(images), seed)
                path = args.output / "images" / split / f"{i:07}.png"
                with im:
                    a["width"], a["height"] = fit(im, a["bboxes"], path)
                a["file_name"] = path.name
                rows = targets(
                    a, link, path.resolve(), random.Random(seed + 1000000), args.subset_prob
                )
                for key, row in rows.items():
                    if row["messages"][1]["content"].strip():
                        write(files[key], row)
                if args.rl_min <= len(a["reactions"]) <= args.rl_max:
                    write(files["rl"], rollout(path, a, link))
        src = args.root / SPLITS["test"]
        images, aligns = load(src)
        for a in images:
            name = a["file_name"]
            write(files["val"], rollout(src / "images" / name, a, aligns[name]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["da", "real"])
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--output", type=Path, default=Path("prepared"))
    p.add_argument(
        "--generated", type=Path, help="Use stage_1/pretrain from a generator run for DA"
    )
    p.add_argument("--robustrdp", action="store_true")
    p.add_argument("--factor", type=int, default=60)
    p.add_argument("--subset-prob", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, help="Limit training images per source for a small run")
    p.add_argument("--rl-min", type=int, default=2)
    p.add_argument("--rl-max", type=int, default=12)
    args = p.parse_args()
    if not (
        0 <= args.subset_prob <= 1
        and args.factor > 0
        and 0 <= args.rl_min <= args.rl_max
        and (args.limit is None or args.limit > 0)
    ):
        p.error(
            "Check the subset probability, augmentation factor, reaction range and sample limit"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "da":
        synthetic(args)
    else:
        real(args)
    config = Path(__file__).resolve().parents[1] / "train" / "llamafactory" / "dataset_info.json"
    (args.output / "dataset_info.json").write_bytes(config.read_bytes())


if __name__ == "__main__":
    main()
