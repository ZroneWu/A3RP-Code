# Synthetic diagram generation

This directory generates the 100,000-image domain adaptation dataset in four layouts:
`cycle` (40k), `branch` (40k), `multi_line` (10k) and `single_line` (10k).

## Environment and assets

```bash
conda env create -f scripts/data/pt_synthesis/environment.public.yml
conda activate a3rp-pt-public
python -m scripts.data.pt_synthesis.prepare_public_assets \
  --output-root /path/to/new-asset-root
```

The public asset lock uses MolScribe's pinned PubChem archive, DejaVu Sans and the small
CC0 condition/inorganic vocabularies stored in `public_assets/`. To use alternative
assets, copy `assets.lock.template.json`, fill every field and pass the new lock
explicitly.

## Smoke generation

```bash
bash scripts/data/pt_synthesis/run_stage1_all.sh \
  --asset-root /path/to/new-asset-root \
  --asset-lock scripts/data/pt_synthesis/assets.public.lock.json \
  --output-root /path/to/new-smoke-output \
  --seed 0 --smoke-count 1 --workers 1 --batch-size 1
```

## Full generation

```bash
bash scripts/data/pt_synthesis/run_stage1_all.sh \
  --asset-root /path/to/new-asset-root \
  --asset-lock scripts/data/pt_synthesis/assets.public.lock.json \
  --work-root /path/to/new-work-root \
  --output-root /path/to/new-work-root/stage_1/images \
  --seed 42 --workers 128 --batch-size 1000 \
  --postprocess --postprocess-workers 16
```

The output and work roots must be new. Each sample receives a random stream derived from
`SHA256(seed:category:index)`, so worker scheduling does not change the sample sequence.
`--postprocess` converts coordinates, pads images to multiples of 28 and creates the final
`stage_1/pretrain/pt_data.json` ShareGPT dataset.

The [A³RP dataset](https://huggingface.co/datasets/zrone/A3RP/tree/main/synthetic)
contains the rendered diagrams and their reaction annotations.

To train on a newly rendered set, run the following command from the repository root.
It rescales the images and their bounding boxes together and writes `prepared/da.jsonl`.

```bash
python -m a3rp.prepare da --generated /path/to/new-work-root/stage_1/pretrain
```

The molecule rendering utilities build on [MolScribe](https://github.com/thomas0809/MolScribe)
([MIT](data_utils/LICENSE.MolScribe)).
