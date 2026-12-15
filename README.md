<h1 align="center">Arrow as Anchor: Inductive-Bias Guided<br>Reaction Parsing for Chemical Diagrams</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.09038"><img src="https://img.shields.io/badge/arXiv-2612.09038-b31b1b?style=flat-square" alt="Paper"></a>
  <a href="https://huggingface.co/zrone/A3RP-7B"><img src="https://img.shields.io/badge/🤗%20Model-A3RP--7B-ffcb05?style=flat-square" alt="A3RP-7B"></a>
  <a href="https://huggingface.co/zrone/A3RP-7B-Extended"><img src="https://img.shields.io/badge/🤗%20Model-A3RP--7B--Extended-ffcb05?style=flat-square" alt="A3RP-7B-Extended"></a>
  <a href="https://huggingface.co/datasets/zrone/A3RP"><img src="https://img.shields.io/badge/🤗%20Dataset-A³RP-ffcb05?style=flat-square" alt="Dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3f875d?style=flat-square" alt="MIT License"></a>
</p>

<p align="center">
  <img src="assets/framework.png" alt="A³RP adapts to synthetic diagrams, learns to recognize arrows and parse reactions, then optimizes complete sequences." width="900">
</p>

This repository contains the official implementation of **A³RP (Arrow as Anchor Reaction Parsing)**.
Given a chemical diagram, the model first locates and classifies the arrows. It then uses the predicted arrows to group molecules and text into reactants, conditions and products for each reaction.

[Quick Start](#quick-start) · [Models and Data](#models-and-data) · [Evaluation](#evaluation) · [Training](#training) · [Synthetic Data Generation](#synthetic-data-generation) · [Citation](#citation)

## Quick Start

Clone the repository and create the inference environment. The environment files target Linux with CUDA 12.8.

```bash
git clone https://github.com/ZroneWu/A3RP-Code.git
cd A3RP-Code
conda env create -f environments/eval.conda.yml
conda activate a3rp-eval
```

Parse a diagram with either Hugging Face model ID or a local checkpoint directory.

```bash
python -m a3rp.predict --model zrone/A3RP-7B-Extended --image diagram.png --output raw.json
python -m a3rp.convert --input raw.json --output predictions.json
```

`raw.json` stores the generated text and the input dimensions for each image. `predictions.json` contains separate `arrows` and `reactions` lists. Prediction boxes are normalized `[x1, y1, x2, y2]` coordinates. Multiply them by the original image width and height to draw them on the input diagram.

## Models and Data

Both checkpoints use [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) and synthetic domain adaptation. The Extended checkpoint includes additional real diagrams from RobustRDP.

| Checkpoint | Real training diagrams |
| --- | --- |
| [zrone/A3RP-7B](https://huggingface.co/zrone/A3RP-7B) | RxnScribe |
| [zrone/A3RP-7B-Extended](https://huggingface.co/zrone/A3RP-7B-Extended) | RxnScribe + RobustRDP |

The [A³RP dataset on Hugging Face](https://huggingface.co/datasets/zrone/A3RP/tree/main) is organized by source and split.

| Directory | Images | Download argument |
| --- | ---: | --- |
| [synthetic/](https://huggingface.co/datasets/zrone/A3RP/tree/main/synthetic) | 100,000 | `synthetic` |
| [rxnscribe/train/](https://huggingface.co/datasets/zrone/A3RP/tree/main/rxnscribe/train) | 1,222 | `rxnscribe` |
| [rxnscribe/test/](https://huggingface.co/datasets/zrone/A3RP/tree/main/rxnscribe/test) | 138 | `test` |
| [robustrdp/train/](https://huggingface.co/datasets/zrone/A3RP/tree/main/robustrdp/train) | 3,441 | `robustrdp` |

For each real split, `images.zip` contains the PNG files, `annotations.json` contains the entity and arrow boxes with reaction roles, and `align.json` links arrows to reactions in both directions. Ground-truth boxes use pixel `[x, y, width, height]` coordinates. The [dataset card](https://huggingface.co/datasets/zrone/A3RP) shows how to follow a link from an arrow to its reactions.

## Evaluation

Download the RxnScribe test split, run inference and score the predictions.

```bash
python -m a3rp.download test
split=data/rxnscribe/test
python -m a3rp.predict --model zrone/A3RP-7B --images "$split/images" \
    --max-pixels 1000000 --max-new-tokens 1800 --temperature 0 --output raw.json
python -m a3rp.convert --input raw.json --output predictions.json
python -m a3rp.evaluate --annotations "$split/annotations.json" \
    --predictions predictions.json --output scores.json
```

Inference uses the [ASP evaluation prompt](a3rp/prompts.py), one image per batch and one greedy sequence per image. To score saved generations, supply `{"raw": [{"file_name": "...", "raw_text": "..."}]}` and pass `--annotations "$split/annotations.json"` to the converter when the generations use the test image dimensions.

The [evaluator](a3rp/evaluate.py) joins predictions and references by filename and reports micro precision, recall and F1. It uses the [RxnScribe protocol](evaluation/official_rxnscribe) with a box IoU threshold of 0.5.

- **Hard Match** compares the complete reactant, condition and product sets by role.
- **Soft Match** uses `mol_only=True` and `merge_condition=True`. It combines molecular reactants and conditions on the input side and compares products separately.
- **Arrow recognition** matches arrows of the same type in decreasing IoU order, with a minimum IoU of 0.4.

## Training

### 1. Prepare the diagrams

Run these commands in the evaluation environment. The download utility checks the archives and extracts each split under `data/`.

```bash
python -m a3rp.download synthetic rxnscribe test
python -m a3rp.prepare da
python -m a3rp.prepare real
```

For the setting with additional RobustRDP diagrams, use the following commands for real data.

```bash
python -m a3rp.download robustrdp
python -m a3rp.prepare real --robustrdp
```

[Augmentation](a3rp/augment.py) combines diagrams, rotates them by 90° and flips them horizontally. The default expansion factor is 60. All three supervised stages share the same augmented images. [Target construction](a3rp/targets.py) follows arrow order and preserves both reactions of a bidirectional arrow. APP samples full and subset prompts in a 3:1 ratio. The four subset operators remove a prefix, a suffix, the center or both edges with relative weights 4:4:1:1.

### 2. Domain adaptation and supervised fine-tuning

The [LLaMA-Factory configurations](train/llamafactory) follow the paper's eight-GPU setup. Training uses AdamW, a cosine schedule, 3% warmup and one epoch per stage.

| Stage | Target | Global batch | Learning rate | Trainable components |
| --- | --- | ---: | ---: | --- |
| DA | Reactions in synthetic diagrams | 64 | 1e-5 | Vision encoder, projector and language model |
| AR | Arrow boxes and types | 64 | 1e-5 | Vision encoder, projector and language model |
| APP | Reactions given ground-truth arrows | 32 | 2e-5 | Vision encoder, projector and language model |
| ASP | Arrows followed by reactions | 32 | 1e-5 | Language model |

```bash
conda env create -f environments/sft.conda.yml
conda activate a3rp-sft
bash scripts/train/setup.sh sft
python -m pip install flash-attn==2.8.3 --no-build-isolation
for stage in da ar app asp; do
    bash train/llamafactory/run.sh "$stage"
done
```

Each stage loads the preceding output directory. To start from another checkpoint, pass `model_name_or_path=/path/to/checkpoint` to the stage launcher.

### 3. Sequence-level optimization

[EasyR1](https://github.com/hiyouga/EasyR1) trains the language model on ASP rollouts. The [reward](train/easyr1/reward.py) combines format validity (0.1), reaction Soft Match F1 (0.7) and Kendall order consistency (0.2). The [configuration](train/easyr1/grpo.yaml) sets a rollout batch of 128, global batch of 32, ten samples per prompt, temperature 0.8, top-p 0.97, clipping ratios 0.15 and 0.20, and learning rate 1.5e-5. The data preparation script uses `--rl-min 2 --rl-max 12` as adjustable reaction-count cutoffs.

```bash
conda env create -f environments/rl.conda.yml
conda activate a3rp-rl
bash scripts/train/setup.sh rl
python -m pip install flash-attn==2.8.3 --no-build-isolation
bash train/easyr1/run.sh
```

## Synthetic Data Generation

The [generator](scripts/data/pt_synthesis) renders four layout families using Indigo, condition text and arrow primitives. The full set contains 40,000 branching, 40,000 graph-like, 10,000 single-row and 10,000 multi-row diagrams. See the [generation guide](scripts/data/pt_synthesis/README.md) to prepare the assets, render a small batch or run the full pipeline.

## Citation

```bibtex
@article{wu2026arrow,
  title={Arrow as Anchor: Inductive-Bias Guided Reaction Parsing for Chemical Diagrams},
  author={Wu, Zezhong and Deng, Ruochen and Tang, Jianting and Ding, Zewen and Hou, Shizhuo and Wang, Shida and Cao, Haoyu and Xu, Linli},
  journal={arXiv preprint arXiv:2612.09038},
  year={2026}
}
```

## Acknowledgments and License

We thank the authors of [RxnScribe](https://github.com/thomas0809/RxnScribe), [RobustRDP](https://github.com/jaydetang/RobustRDP), [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) and [EasyR1](https://github.com/hiyouga/EasyR1).

The A³RP code is released under the [MIT License](LICENSE). See the [RxnScribe license](evaluation/official_rxnscribe/LICENSE), [EasyR1 license](train/easyr1/LICENSE) and [rendering asset licenses](scripts/data/pt_synthesis/public_assets) for the respective components.
