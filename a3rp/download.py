"""Download one or more A³RP splits and extract their images."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath

DATASET = "zrone/A3RP"
SPLITS = {
    "test": "rxnscribe/test",
    "rxnscribe": "rxnscribe/train",
    "robustrdp": "robustrdp/train",
    "synthetic": "synthetic",
}


def extract(root, split):
    directory = root / SPLITS[split]
    synthetic = split == "synthetic"
    if synthetic:
        with (directory / "files.jsonl").open() as f:
            expected = {row["file_name"]: row for row in map(json.loads, f)}
        archives = sorted({v["archive"] for v in expected.values()})
        prefix = "sft/data/pt_image/"
    else:
        expected = {
            item["file_name"]: {}
            for item in json.loads((directory / "annotations.json").read_text())["images"]
        }
        archives = ["images.zip"]
        prefix = "images/"
    images = directory / "images"
    for name in archives:
        if Path(name).name != name:
            raise ValueError(name)
        with zipfile.ZipFile(directory / name) as z:
            for info in z.infolist():
                key = info.filename.removeprefix(prefix)
                if (
                    not info.filename.startswith(prefix)
                    or key not in expected
                    or PurePosixPath(key).is_absolute()
                    or ".." in PurePosixPath(key).parts
                    or "\\" in key
                ):
                    raise ValueError(f"Unexpected image {info.filename}")
                record = expected.pop(key)
                content = z.read(info)
                if synthetic and (
                    name != record["archive"]
                    or len(content) != record["bytes"]
                    or hashlib.sha256(content).hexdigest() != record["sha256"]
                ):
                    raise ValueError(f"Checksum failed for {key}")
                destination = images / key
                if not destination.resolve().is_relative_to(images.resolve()):
                    raise ValueError(key)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(content)
    if expected:
        raise ValueError(f"{len(expected)} images missing from {directory}")


def verify(root, split):
    directory = SPLITS[split] + "/"
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if not name.startswith(directory):
            continue
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(name)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum failed for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", choices=list(SPLITS))
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--local", action="store_true", help="Extract an existing snapshot")
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    if not args.local:
        from huggingface_hub import snapshot_download

        snapshot_download(
            DATASET,
            repo_type="dataset",
            revision=args.revision,
            local_dir=args.root,
            allow_patterns=["SHA256SUMS"] + [SPLITS[s] + "/*" for s in args.splits],
        )
    for split in args.splits:
        verify(args.root, split)
        extract(args.root, split)
        print(args.root / SPLITS[split])


if __name__ == "__main__":
    main()
