"""Run A³RP one image at a time with the published processor and tokenizer."""

import argparse
import json
from pathlib import Path

from PIL import Image

from .convert import CHAT
from .prompts import EVAL


def generate(model, processor, path, args):
    with Image.open(path) as im:
        image = im.convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": EVAL}],
        }
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[image], padding=True, return_tensors="pt").to(
        model.device
    )
    # Qwen2.5-VL emits coordinates on the resized input grid.
    _, gh, gw = inputs.image_grid_thw[0].tolist()
    patch = processor.image_processor.patch_size
    options = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.temperature > 0,
        "num_beams": 1,
        "use_cache": True,
    }
    if args.temperature > 0:
        options.update(temperature=args.temperature, top_p=args.top_p)
    sequence = model.generate(**inputs, **options)
    text = processor.batch_decode(
        sequence[:, inputs.input_ids.shape[1] :],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )[0]
    return {
        "file_name": path.name,
        "width": gw * patch,
        "height": gh * patch,
        "raw_text": CHAT.sub("", text).strip(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="zrone/A3RP-7B-Extended")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--images", type=Path, help="Directory of diagrams")
    p.add_argument("--output", type=Path, default=Path("raw.json"))
    p.add_argument("--max-pixels", type=int, default=1000000)
    p.add_argument("--max-new-tokens", type=int, default=1800)
    p.add_argument("--temperature", type=float, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    paths = (
        [args.image]
        if args.image
        else sorted(
            f
            for f in args.images.iterdir()
            if f.suffix.lower() in {".png", ".jpeg", ".jpg", ".webp"}
        )
    )
    if not paths or not all(f.is_file() for f in paths):
        p.error("No images found")
    import torch
    from tqdm import tqdm
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(args.model, max_pixels=args.max_pixels)
    model = (
        Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model, torch_dtype=torch.float32 if args.device == "cpu" else torch.bfloat16
        )
        .to(args.device)
        .eval()
    )
    with torch.inference_mode():
        rows = [generate(model, processor, f, args) for f in tqdm(paths)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"raw": rows, "settings": vars(args)}, default=str, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
