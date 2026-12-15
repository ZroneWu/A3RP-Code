#!/usr/bin/env python3
"""Merge and shuffle the four layout families using images relative to the output file."""

import argparse
import json
import os
import random
from pathlib import Path

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PRETRAIN_DIR = os.path.join(SCRIPT_DIR, 'pretrain')
OUT_JSON     = os.path.join(PRETRAIN_DIR, 'pt_data.json')

CATEGORIES = ['single_line', 'multi_line', 'branch', 'cycle']
OLD_PREFIX = 'stage_1/pretrain/'
NEW_PREFIX = ''


def replace_image_prefix(entry, old_prefix=OLD_PREFIX, new_prefix=NEW_PREFIX):
    """将单条样本的 images[0] 前缀替换，并返回该条（不修改原对象则需深拷贝）"""
    if entry is None:
        return entry
    new_entry = {
        'messages': list(entry['messages']),
        'images': list(entry['images']),
    }
    path = new_entry['images'][0]
    if path.startswith(old_prefix):
        new_entry['images'][0] = new_prefix + path[len(old_prefix):]
    return new_entry


def merge_pretrain(pretrain_dir, output_json, seed, old_prefix=OLD_PREFIX, new_prefix=NEW_PREFIX):
    pretrain_dir = Path(pretrain_dir)
    output_json = Path(output_json)
    rng = random.Random(seed)
    merged = []

    for cat in CATEGORIES:
        path = pretrain_dir / f'{cat}.json'
        if not path.exists():
            raise FileNotFoundError(f'未找到: {path}')

        with path.open('r', encoding='utf-8') as f:
            data = json.load(f)

        # 只处理非 None 的条目，并替换路径前缀
        entries = [replace_image_prefix(x, old_prefix, new_prefix) for x in data if x is not None]
        rng.shuffle(entries)
        merged.extend(entries)
        print(f'[{cat}] 共 {len(entries)} 条，已打乱并加入合并列表')

    rng.shuffle(merged)
    print(f'合并后共 {len(merged)} 条，已再次打乱')

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open('w', encoding='utf-8') as f:
        json.dump(merged, f, ensure_ascii=False, indent=4)

    print(f'已保存: {output_json}')
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pretrain-dir', type=Path, default=Path(PRETRAIN_DIR))
    parser.add_argument('--output', type=Path, default=Path(OUT_JSON))
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--old-prefix', default=OLD_PREFIX)
    parser.add_argument('--new-prefix', default=NEW_PREFIX)
    args = parser.parse_args()
    if args.seed < 0:
        raise ValueError('seed must be non-negative')
    merge_pretrain(args.pretrain_dir, args.output, args.seed, args.old_prefix, args.new_prefix)


if __name__ == '__main__':
    main()
