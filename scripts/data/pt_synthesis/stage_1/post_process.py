#!/usr/bin/env python3
"""
post_process.py
---------------
步骤1：将四类 JSON 中 bbox 的 0-999 归一化坐标转换为绝对像素坐标（int），
       更新后的 JSON 保存到 stage_1/pretrain/{cat}.json。
步骤2：将四类图片的宽/高向上填补到 28 的倍数（右/下补白），
       保存到 stage_1/pretrain/{cat}/ 目录，图片路径同步写入新 JSON。

用法（在 synthesize/ 目录下运行）:
    python stage_1/post_process.py [--workers N]
"""

import argparse
import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed

from PIL import Image
from tqdm import tqdm

# ---------- 路径常量 ----------
SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))   # stage_1/
WORKSPACE_DIR = os.path.dirname(SCRIPT_DIR)                   # synthesize/
PRETRAIN_DIR  = os.path.join(SCRIPT_DIR, 'pretrain')          # stage_1/pretrain/

CATEGORIES = ['single_line', 'multi_line', 'branch', 'cycle']

_ENTITY_RE = re.compile(r'(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*<(mol|txt)>')

# ---------- 更新后的 user 指令文本（坐标改为整型绝对像素） ----------
NEW_INSTRUCT = """
Each image contains one or more chemical reaction flowcharts.
Your task is to identify and extract the structured information of each reaction, including reactants, products, and reaction conditions.

Output Format:
The chemical reaction flowchart contains multiple reaction equations. Please output the bounding box coordinates and content of all reactants, conditions, and products in each equation using the following special token format:
<rxn><rct>x1 y1 x2 y2<mol>x1 y1 x2 y2<txt><cnd>x1 y1 x2 y2<txt><prd>x1 y1 x2 y2<mol>

Format specifications:
- Each reaction starts with <rxn> token
- Reactants section starts with <rct> token
- Conditions section starts with <cnd> token\x20\x20
- Products section starts with <prd> token
- Each chemical entity is represented by: x1 y1 x2 y2 <type>
  - x1, y1: top-left corner coordinates (integer pixel coordinates)
  - x2, y2: bottom-right corner coordinates (integer pixel coordinates)
  - <type>: either <mol> for molecular structures or <txt> for text blocks
- Multiple reactions should be output sequentially using the same format
- The reactions should be organized in the order they appear in the image, from left to right and top to bottom
- If a section (reactants/conditions/products) has no entities, the section token should still be included

Example for multiple reactions:
<rxn><rct>10 20 50 60 <mol><cnd>70 25 120 45 <txt><prd>140 22 180 62 <mol>
<rxn><rct>200 30 240 70 <mol><cnd><prd>280 28 320 68 <mol>
"""


# ============================================================
#  图片处理：填补到 28 倍数，保存到 pretrain
# ============================================================
def _pad_one_image(args):
    """
    子进程任务：打开图片、填补、保存，返回 (rel_path, new_rel_path, orig_w, orig_h)。
    rel_path 形如 'stage_1/images/single_line/single_line_0.png'
    """
    rel_path, workspace_dir = args

    src = os.path.join(workspace_dir, rel_path)
    if not os.path.exists(src):
        return rel_path, None, None, None

    img = Image.open(src).convert('RGB')
    orig_w, orig_h = img.size

    new_w = math.ceil(orig_w / 28) * 28
    new_h = math.ceil(orig_h / 28) * 28

    # stage_1/images/xxx/yyy.png  ->  stage_1/pretrain/xxx/yyy.png
    new_rel = rel_path.replace('stage_1/images/', 'stage_1/pretrain/', 1)
    dst = os.path.join(workspace_dir, new_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)

    if new_w != orig_w or new_h != orig_h:
        padded = Image.new('RGB', (new_w, new_h), (255, 255, 255))
        padded.paste(img, (0, 0))
        padded.save(dst)
    else:
        img.save(dst)

    return rel_path, new_rel, orig_w, orig_h


# ============================================================
#  JSON 坐标转换
# ============================================================
def _convert_content(content: str, img_w: int, img_h: int) -> str:
    """将 content 中所有 'x1 y1 x2 y2<mol|txt>' 的归一化坐标转为绝对像素坐标。"""
    if not content:
        return content

    def _replace(m):
        x1 = int(round(int(m.group(1)) / 1000 * img_w))
        y1 = int(round(int(m.group(2)) / 1000 * img_h))
        x2 = int(round(int(m.group(3)) / 1000 * img_w))
        y2 = int(round(int(m.group(4)) / 1000 * img_h))
        return f"{x1} {y1} {x2} {y2}<{m.group(5)}>"

    return _ENTITY_RE.sub(_replace, content)


# ============================================================
#  处理单个类别
# ============================================================
def process_category(
    cat: str,
    max_workers: int = 64,
    *,
    workspace_dir=None,
    images_dir=None,
    pretrain_dir=None,
):
    workspace_dir = os.path.abspath(workspace_dir or WORKSPACE_DIR)
    images_dir = os.path.abspath(images_dir or os.path.join(SCRIPT_DIR, 'images'))
    pretrain_dir = os.path.abspath(pretrain_dir or PRETRAIN_DIR)
    print(f"\n{'='*50}")
    print(f"[{cat}] 开始处理")

    json_path = os.path.join(images_dir, f'{cat}.json')
    print(f"[{cat}] 读取 JSON: {json_path}")
    with open(json_path, encoding='utf-8') as f:
        data = json.load(f)

    total  = len(data)
    valid  = sum(1 for x in data if x is not None)
    print(f"[{cat}] 总条数={total}, 有效={valid}")

    # ---- 1. 收集所有唯一图片路径 ----
    unique_paths = list({entry["images"][0] for entry in data if entry is not None})
    print(f"[{cat}] 唯一图片数={len(unique_paths)}, 启动并行 padding (workers={max_workers})...")

    # ---- 2. 并行填补图片，收集尺寸信息 ----
    path_info: dict[str, tuple] = {}   # rel_path -> (new_rel, orig_w, orig_h)

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_pad_one_image, (p, workspace_dir)): p
            for p in unique_paths
        }
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc=f"[{cat}] padding", unit="img"):
            rel, new_rel, orig_w, orig_h = fut.result()
            if new_rel is not None:
                path_info[rel] = (new_rel, orig_w, orig_h)
            else:
                print(f"  警告: 图片不存在 {rel}")

    # ---- 3. 更新 JSON：坐标转换 + 路径替换 + 指令文本更新 ----
    print(f"[{cat}] 更新 JSON 中的坐标和路径...")
    for entry in tqdm(data, desc=f"[{cat}] json", unit="entry"):
        if entry is None:
            continue

        rel_path = entry["images"][0]
        info = path_info.get(rel_path)
        if info is None:
            continue
        new_rel, orig_w, orig_h = info

        # 更新图片路径
        entry["images"][0] = new_rel

        # 更新 user 指令文本（保留 <image> 前缀）
        user_content = entry["messages"][0]["content"]
        if user_content.startswith("<image>"):
            entry["messages"][0]["content"] = f"<image>{NEW_INSTRUCT}"

        # 更新 assistant bbox 坐标
        asst_content = entry["messages"][1]["content"]
        entry["messages"][1]["content"] = _convert_content(asst_content, orig_w, orig_h)

    # ---- 4. 保存新 JSON ----
    out_json = os.path.join(pretrain_dir, f'{cat}.json')
    os.makedirs(pretrain_dir, exist_ok=True)
    print(f"[{cat}] 保存新 JSON → {out_json}")
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

    print(f"[{cat}] 完成 ✓")


# ============================================================
#  主入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='后处理：绝对坐标 + 图片 padding 到 28 倍数')
    parser.add_argument('--workers', type=int, default=64, help='并行进程数（默认 64）')
    parser.add_argument('--cats', nargs='+', default=CATEGORIES,
                        choices=CATEGORIES, help='指定处理的类别（默认全部）')
    parser.add_argument('--workspace-dir', help='包含 stage_1/ 的工作根目录')
    parser.add_argument('--images-dir', help='四类 Stage 1 JSON 所在目录')
    parser.add_argument('--pretrain-dir', help='后处理 JSON 与图片输出目录')
    args = parser.parse_args()

    resolved_pretrain_dir = os.path.abspath(args.pretrain_dir or PRETRAIN_DIR)
    print(f"输出目录: {resolved_pretrain_dir}")
    print(f"并行进程: {args.workers}")
    print(f"处理类别: {args.cats}")

    for cat in args.cats:
        process_category(
            cat,
            max_workers=args.workers,
            workspace_dir=args.workspace_dir,
            images_dir=args.images_dir,
            pretrain_dir=args.pretrain_dir,
        )

    print(f"\n{'='*50}")
    print("全部处理完成！")
    print(f"图片保存在: {resolved_pretrain_dir}/<类别>/")
    print(f"JSON 保存在: {resolved_pretrain_dir}/<类别>.json")


if __name__ == '__main__':
    main()
