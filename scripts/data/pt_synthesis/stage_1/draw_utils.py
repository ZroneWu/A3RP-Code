"""
化学反应流程图生成的公共模块
包含四类生成脚本（single_line, multi_line, branch, cycle）的共用代码
"""
import sys
sys.path.append('data_utils')

import pandas as pd
import random
import json
import string
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
import os
import math
import shutil
from tqdm import tqdm

from indigo import Indigo
from utils import generate_indigo_image
from gen_object_detect import draw_cond_img, get_fonts
from concurrent.futures import ProcessPoolExecutor, as_completed
from pt_runtime import seed_for_sample

reaction_parsing_instruct = """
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
  - x1, y1: top-left corner coordinates (floating point numbers)
  - x2, y2: bottom-right corner coordinates (floating point numbers)
  - <type>: either <mol> for molecular structures or <txt> for text blocks
- Multiple reactions should be output sequentially using the same format
- The reactions should be organized in the order they appear in the image, from left to right and top to bottom
- If a section (reactants/conditions/products) has no entities, the section token should still be included

Example for multiple reactions:
<rxn><rct>10 20 50 60 <mol><cnd>70 25 120 45 <txt><prd>140 22 180 62 <mol>
<rxn><rct>200 30 240 70 <mol><cnd><prd>280 28 320 68 <mol>
"""

def convert_to_special_token_format(reactions_data):
    """
    将反应数据转换为精简的特殊token格式
    """
    output_parts = []

    for reaction in reactions_data:
        reaction_parts = ["<rxn>"]

        # 处理反应物
        reaction_parts.append("<rct>")
        for item in reaction["reactants"]:
            bbox = item["bbox"]
            content_type = "<mol>" if item["content"] == "molecule" else "<txt>"
            reaction_parts.append(f"{bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}{content_type}")

        # 处理条件
        reaction_parts.append("<cnd>")
        for item in reaction["conditions"]:
            bbox = item["bbox"]
            content_type = "<mol>" if item["content"] == "molecule" else "<txt>"
            reaction_parts.append(f"{bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}{content_type}")

        # 处理产物
        reaction_parts.append("<prd>")
        for item in reaction["products"]:
            bbox = item["bbox"]
            content_type = "<mol>" if item["content"] == "molecule" else "<txt>"
            reaction_parts.append(f"{bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}{content_type}")

        output_parts.append("".join(reaction_parts))

    return "\n".join(output_parts)


# ============ 布局参数 ============
COND_GAP_RANGE = (10, 12)  # 条件（文本/分子）与箭头之间的间距范围
OR_PROB = 0.6              # 头/尾分子组使用 "or" 连接的概率

# ============ 数据加载 ============
# 初始化 Indigo
indigo = Indigo()

_STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_STAGE_DIR)
asset_root = os.path.abspath(
    os.environ.get("A3RP_PT_ASSET_ROOT", os.path.join(_REPO_ROOT, "data_utils", "raw_data"))
)

# 读取CSV - SMILES 分子数据
df = pd.read_csv(os.path.join(asset_root, 'pubchem', 'train_1m.csv'), on_bad_lines='skip')
smiles_list = df['SMILES'].dropna().tolist()

# 读取TXT - 反应条件数据
cond_list = []
with open(os.path.join(asset_root, 'conditions.txt'), 'r', encoding='utf-8') as file:
    for line in file:
        try:
            line_content = eval(line.strip())
            joined_string = ' '.join(line_content).split(' ')[: 15]
            joined_string = ' '.join(joined_string)
            cond_list.append(joined_string)
        except (SyntaxError, ValueError):
            continue  # 跳过格式有问题的行

# 读取MD - 无机物分子式（带 <sub>/<sup> HTML 标签）
inorganic_list = []
with open(os.path.join(asset_root, 'inorganic.html'), 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip().rstrip('】')
        if line and not line.startswith('#'):
            inorganic_list.append(line)

# 字体库由通过 hash 门禁的外部资产根提供。
font_dir = os.path.join(asset_root, 'ttf-ms-win10-1')
font_path_list = get_fonts(font_dir)
ARIAL_FONT_PATH = os.path.join(font_dir, 'arial.ttf')


# ============ 工具函数 ============
def get_random_smiles(n):
    """随机抽取N个分子SMILES"""
    return random.sample(smiles_list, n)


def generate_identifier():
    """生成随机标识符（数字 0-19、单个字母、或数字+字母组合）"""
    style = random.choice(['number', 'letter', 'combo'])
    if style == 'number':
        return str(random.randint(0, 19))
    elif style == 'letter':
        return random.choice(string.ascii_lowercase)
    else:
        return str(random.randint(0, 19)) + random.choice(string.ascii_lowercase)


def draw_identifier(identifier_text):
    """将标识符文本渲染为图像
\x20\x20\x20\x20
    Args:
        identifier_text: 标识符字符串，如 "1", "a", "1a"
\x20\x20\x20\x20
    Returns:
        PIL.Image: 白底黑字的标识符图像
    """
    font_path = random.choice(font_path_list)
    font_size = random.randint(16, 24)
    font = ImageFont.truetype(font_path, font_size)

    # 计算文本尺寸
    tmp_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    bbox = tmp_draw.textbbox((0, 0), identifier_text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    padding = random.randint(8, 20)
    img = Image.new("RGB", (text_w + 2 * padding, text_h + 2 * padding), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # 使用 bold 效果（stroke_width）增加辨识度
    stroke_w = random.choice([0, 0, 1, 1, 1])
    draw.text((padding - bbox[0], padding - bbox[1]), identifier_text,
              fill=(0, 0, 0), font=font, stroke_width=stroke_w)

    return img


import re

def _parse_formula(formula_html):
    """将 HTML 分子式解析为 [(text, type), ...] 序列，type 为 'normal'/'sub'/'sup'"""
    segments = []
    pattern = re.compile(r'<(sub|sup)>(.*?)</\1>|([^<]+)')
    for m in pattern.finditer(formula_html):
        if m.group(1):          # <sub>...</sub> 或 <sup>...</sup>
            segments.append((m.group(2), m.group(1)))
        elif m.group(3):        # 普通文本
            segments.append((m.group(3), 'normal'))
    return segments


def draw_inorganic(formula_html, target_height=70):
    """将无机物 HTML 分子式渲染为图像（带下标/上标），高度固定为 target_height"""
    segments = _parse_formula(formula_html)

    font_path = random.choice(font_path_list)
    main_font_size = random.randint(20, 28)
    sub_font_size = int(main_font_size * 0.65)
    main_font = ImageFont.truetype(font_path, main_font_size)
    sub_font = ImageFont.truetype(font_path, sub_font_size)

    tmp_img = Image.new("RGB", (1, 1))
    tmp_draw = ImageDraw.Draw(tmp_img)

    # 计算总宽度
    total_width = 0
    for text, seg_type in segments:
        font = main_font if seg_type == 'normal' else sub_font
        bbox = tmp_draw.textbbox((0, 0), text, font=font)
        total_width += bbox[2] - bbox[0]

    padding = 6
    img_width = total_width + 2 * padding
    img_height = target_height
    img = Image.new("RGB", (img_width, img_height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # 主字体基线高度信息
    main_bbox = tmp_draw.textbbox((0, 0), "Ag", font=main_font)
    main_h = main_bbox[3] - main_bbox[1]
    sub_bbox_ref = tmp_draw.textbbox((0, 0), "2", font=sub_font)
    sub_h = sub_bbox_ref[3] - sub_bbox_ref[1]

    # 垂直居中
    main_y = (img_height - main_h) // 2
    sub_y = main_y + main_h - sub_h      # 下标：底部对齐主文字底部
    sup_y = main_y - sub_h + 4           # 上标：顶部高于主文字顶部

    x = padding
    for text, seg_type in segments:
        if seg_type == 'normal':
            font = main_font
            y = main_y
        elif seg_type == 'sub':
            font = sub_font
            y = sub_y
        else:  # sup
            font = sub_font
            y = sup_y
        bbox = tmp_draw.textbbox((0, 0), text, font=font)
        draw.text((x - bbox[0], y - bbox[1]), text, fill=(0, 0, 0), font=font)
        x += bbox[2] - bbox[0]

    return img


def get_random_inorganic():
    """随机获取一个无机物 HTML 分子式"""
    return random.choice(inorganic_list)


def calc_mol_size(smiles, min_size=120, max_size=300):
    """根据 SMILES 字符串长度启发式计算分子图像大小
\x20\x20\x20\x20
    短 SMILES（简单分子）→ 小图；长 SMILES（复杂分子）→ 大图
    线性映射: [min_len, max_len] → [min_size, max_size]
    """
    smi_len = len(smiles)
    min_len = 5
    max_len = 100
    if smi_len <= min_len:
        return min_size
    if smi_len >= max_len:
        return max_size
    size = min_size + (max_size - min_size) * (smi_len - min_len) / (max_len - min_len)
    return int(size) + random.randint(-20, 20)


def draw_molecule(smiles, mol_size):
    """用Indigo生成分子图"""
    max_iterations = 30
    while max_iterations > 0:
        image, smiles, graph, success = generate_indigo_image(
            smiles, mol_augment=True, default_option=False,
            shuffle_nodes=False, pseudo_coords=False, include_condensed=True,
            image_width=mol_size)
        if success:
            break
        max_iterations -= 1

    if not success:
        print('draw mol fail')
        for i in range(10):
            image, smiles, graph, success = generate_indigo_image(
                "CC(C1CC2CCC1C2)N3C(=NN=C3SCC(=O)N4CCN(CC4)C5=CC=CC=C5)C6=CC=CS6",
                mol_augment=True, default_option=False,
                shuffle_nodes=False, pseudo_coords=False, include_condensed=True,
                image_width=mol_size)
            if success:
                break

    image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return image


def draw_arrow_type1(draw, start, end, color=(0, 0, 0)):
    """绘制单线箭头（原始样式）"""
    draw.line([start, end], fill=color, width=random.randint(2, 3))
    arrow_length = 10
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    p1 = (end[0] - arrow_length * math.cos(angle - math.pi/6),
          end[1] - arrow_length * math.sin(angle - math.pi/6))
    p2 = (end[0] - arrow_length * math.cos(angle + math.pi/6),
          end[1] - arrow_length * math.sin(angle + math.pi/6))
    draw.polygon([end, p1, p2], fill=color)


def draw_arrow_type1_no_rxn(draw, start, end, color=(0, 0, 0)):
    """绘制无法进行反应的箭头（type1 + ×或// 标记）"""
    line_w = random.randint(2, 3)
    # 画箭头主体（同 type1）
    draw.line([start, end], fill=color, width=line_w)
    arrow_length = 10
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    p1 = (end[0] - arrow_length * math.cos(angle - math.pi / 6),
          end[1] - arrow_length * math.sin(angle - math.pi / 6))
    p2 = (end[0] - arrow_length * math.cos(angle + math.pi / 6),
          end[1] - arrow_length * math.sin(angle + math.pi / 6))
    draw.polygon([end, p1, p2], fill=color)

    # 在箭头方向 50%~70% 位置放置标记
    t = random.uniform(0.5, 0.7)
    mid_x = start[0] + (end[0] - start[0]) * t
    mid_y = start[1] + (end[1] - start[1]) * t
    arm_size = random.randint(8, 12)

    style = random.choice(['cross', 'double_slash'])

    if style == 'cross':
        # × 号：两条交叉线，分别与箭头方向成 45° 和 135°
        a1 = angle + math.pi / 4
        a2 = angle + 3 * math.pi / 4
        draw.line([(mid_x - arm_size * math.cos(a1), mid_y - arm_size * math.sin(a1)),
                   (mid_x + arm_size * math.cos(a1), mid_y + arm_size * math.sin(a1))],
                  fill=color, width=line_w)
        draw.line([(mid_x - arm_size * math.cos(a2), mid_y - arm_size * math.sin(a2)),
                   (mid_x + arm_size * math.cos(a2), mid_y + arm_size * math.sin(a2))],
                  fill=color, width=line_w)
    else:
        # // 号：两条平行斜线，与箭头方向成 60°
        slash_angle = angle + math.pi / 3
        spacing = random.randint(4, 6)
        for offset in [-spacing, spacing]:
            cx = mid_x + math.cos(angle) * offset
            cy = mid_y + math.sin(angle) * offset
            draw.line([(cx - arm_size * math.cos(slash_angle), cy - arm_size * math.sin(slash_angle)),
                       (cx + arm_size * math.cos(slash_angle), cy + arm_size * math.sin(slash_angle))],
                      fill=color, width=line_w)


def draw_arrow_type2(canvas, start, end, color=(0, 0, 0)):
    """绘制双线箭头（双平行线 + 开放 V 形箭头），使用超采样实现抗锯齿"""
    scale = 25                                   # 超采样倍率
    line_width = random.randint(2, 3)
    gap = random.randint(7, 9)                  # 两条平行线之间的间距
    arrow_head_length = gap * 2 + line_width * 2   # V 形箭头长度，由 gap 和 line_width 决定
    arrow_head_width = gap + line_width * 2        # V 形箭头半宽，由 gap 和 line_width 决定

    # 方向单位向量 & 法向量
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux

    # 计算包围盒（含足够 padding）
    padding = max(arrow_head_width, gap) + line_width + 10
    corners_x = [start[0], end[0],
                 end[0] - arrow_head_length * ux + nx * arrow_head_width,
                 end[0] - arrow_head_length * ux - nx * arrow_head_width,
                 start[0] + nx * gap, start[0] - nx * gap]
    corners_y = [start[1], end[1],
                 end[1] - arrow_head_length * uy + ny * arrow_head_width,
                 end[1] - arrow_head_length * uy - ny * arrow_head_width,
                 start[1] + ny * gap, start[1] - ny * gap]

    min_x = int(min(corners_x) - padding)
    min_y = int(min(corners_y) - padding)
    max_x = int(max(corners_x) + padding)
    max_y = int(max(corners_y) + padding)
    w, h = max_x - min_x, max_y - min_y
    if w <= 0 or h <= 0:
        return

    # 创建高分辨率临时图像（透明背景）
    tmp = Image.new('RGBA', (w * scale, h * scale), (255, 255, 255, 0))
    tmp_draw = ImageDraw.Draw(tmp)

    # 坐标转换到临时图像空间并放大
    sx = (start[0] - min_x) * scale
    sy = (start[1] - min_y) * scale
    ex = (end[0] - min_x) * scale
    ey = (end[1] - min_y) * scale

    s_gap   = gap * scale
    s_lw    = line_width * scale
    s_hl    = arrow_head_length * scale
    s_hw    = arrow_head_width * scale
    half_gap = s_gap / 2
    rgba_color = color + (255,) if len(color) == 3 else color

    # 上平行线
    tmp_draw.line(
        [(sx + nx * half_gap, sy + ny * half_gap),
         (ex + nx * half_gap, ey + ny * half_gap)],
        fill=rgba_color, width=s_lw)
    # 下平行线
    tmp_draw.line(
        [(sx - nx * half_gap, sy - ny * half_gap),
         (ex - nx * half_gap, ey - ny * half_gap)],
        fill=rgba_color, width=s_lw)

    # 开放 V 形箭头（向外偏移 1/20 箭头长度）
    s_shift = length * scale / 35
    shift_x = s_shift * ux
    shift_y = s_shift * uy
    tip   = (ex + shift_x, ey + shift_y)
    v_top = (ex - s_hl * ux + nx * s_hw + shift_x, ey - s_hl * uy + ny * s_hw + shift_y)
    v_bot = (ex - s_hl * ux - nx * s_hw + shift_x, ey - s_hl * uy - ny * s_hw + shift_y)
    head_lw = s_lw
    tmp_draw.line([v_top, tip], fill=rgba_color, width=head_lw)
    tmp_draw.line([v_bot, tip], fill=rgba_color, width=head_lw)

    # 缩放回原始尺寸（LANCZOS 抗锯齿）
    tmp = tmp.resize((w, h), Image.LANCZOS)

    # 粘贴到主画布（用 alpha 通道做蒙版）
    canvas.paste(tmp, (min_x, min_y), tmp)


def draw_arrow_bidir1(draw, start, end, color=(0, 0, 0), forward_is_above=True):
    """绘制双向箭头样式1：上下两个单线反向箭头
\x20\x20\x20\x20
    Args:
        forward_is_above: 正向箭头是否在上方
    """
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux  # 法向量（对于水平右向箭头：nx=0, ny=1，即 +n 指向屏幕下方）
    offset = random.randint(4, 6)

    # 确定"屏幕上方"对应 +n 还是 -n 方向
    # ny = ux，对于右向箭头 ny>0 → +n 指向下方，-n 指向上方
    above_sign = -1 if ny >= 0 else 1
    fwd_sign = above_sign if forward_is_above else -above_sign

    # 正向箭头
    s1 = (start[0] + nx * offset * fwd_sign, start[1] + ny * offset * fwd_sign)
    e1 = (end[0] + nx * offset * fwd_sign, end[1] + ny * offset * fwd_sign)
    # 有30%的概率画出长度较短的箭头

    draw_arrow_type1(draw, s1, e1, color)

    # 反向箭头
    s2 = (start[0] - nx * offset * fwd_sign, start[1] - ny * offset * fwd_sign)
    e2 = (end[0] - nx * offset * fwd_sign, end[1] - ny * offset * fwd_sign)
    draw_arrow_type1(draw, e2, s2, color)


def draw_arrow_bidir2(canvas, start, end, color=(0, 0, 0)):
    """绘制双向箭头样式2：双平行线 + 两端 V 形箭头，使用超采样抗锯齿"""
    scale = 25
    line_width = random.randint(2, 3)
    gap = random.randint(7, 9)
    arrow_head_length = gap * 2 + line_width * 2
    arrow_head_width = gap + line_width * 2

    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux

    # 计算包围盒（需要考虑两端箭头）
    padding = max(arrow_head_width, gap) + line_width + 10
    corners_x = [start[0], end[0],
                 end[0] - arrow_head_length * ux + nx * arrow_head_width,
                 end[0] - arrow_head_length * ux - nx * arrow_head_width,
                 start[0] + arrow_head_length * ux + nx * arrow_head_width,
                 start[0] + arrow_head_length * ux - nx * arrow_head_width]
    corners_y = [start[1], end[1],
                 end[1] - arrow_head_length * uy + ny * arrow_head_width,
                 end[1] - arrow_head_length * uy - ny * arrow_head_width,
                 start[1] + arrow_head_length * uy + ny * arrow_head_width,
                 start[1] + arrow_head_length * uy - ny * arrow_head_width]

    min_x = int(min(corners_x) - padding)
    min_y = int(min(corners_y) - padding)
    max_x = int(max(corners_x) + padding)
    max_y = int(max(corners_y) + padding)
    w, h = max_x - min_x, max_y - min_y
    if w <= 0 or h <= 0:
        return

    tmp = Image.new('RGBA', (w * scale, h * scale), (255, 255, 255, 0))
    tmp_draw = ImageDraw.Draw(tmp)

    sx = (start[0] - min_x) * scale
    sy = (start[1] - min_y) * scale
    ex = (end[0] - min_x) * scale
    ey = (end[1] - min_y) * scale

    s_gap   = gap * scale
    s_lw    = line_width * scale
    s_hl    = arrow_head_length * scale
    s_hw    = arrow_head_width * scale
    half_gap = s_gap / 2
    rgba_color = color + (255,) if len(color) == 3 else color

    # 双平行线
    tmp_draw.line(
        [(sx + nx * half_gap, sy + ny * half_gap),
         (ex + nx * half_gap, ey + ny * half_gap)],
        fill=rgba_color, width=s_lw)
    tmp_draw.line(
        [(sx - nx * half_gap, sy - ny * half_gap),
         (ex - nx * half_gap, ey - ny * half_gap)],
        fill=rgba_color, width=s_lw)

    head_lw = s_lw + scale

    # V 形箭头向外偏移 1/20 箭头长度
    s_shift = length * scale / 35
    shift_x = s_shift * ux
    shift_y = s_shift * uy

    # 右端 V 形箭头（正向，向右外偏移）
    tip_r   = (ex + shift_x, ey + shift_y)
    vr_top  = (ex - s_hl * ux + nx * s_hw + shift_x, ey - s_hl * uy + ny * s_hw + shift_y)
    vr_bot  = (ex - s_hl * ux - nx * s_hw + shift_x, ey - s_hl * uy - ny * s_hw + shift_y)
    tmp_draw.line([vr_top, tip_r], fill=rgba_color, width=head_lw)
    tmp_draw.line([vr_bot, tip_r], fill=rgba_color, width=head_lw)

    # 左端 V 形箭头（反向，向左外偏移）
    tip_l   = (sx - shift_x, sy - shift_y)
    vl_top  = (sx + s_hl * ux + nx * s_hw - shift_x, sy + s_hl * uy + ny * s_hw - shift_y)
    vl_bot  = (sx + s_hl * ux - nx * s_hw - shift_x, sy + s_hl * uy - ny * s_hw - shift_y)
    tmp_draw.line([vl_top, tip_l], fill=rgba_color, width=head_lw)
    tmp_draw.line([vl_bot, tip_l], fill=rgba_color, width=head_lw)

    tmp = tmp.resize((w, h), Image.LANCZOS)
    canvas.paste(tmp, (min_x, min_y), tmp)


def draw_arrow(draw, start, end, color=(0, 0, 0), arrow_type=1, canvas=None, bidir_prob=0.3, no_rxn_prob=0.1):
    """绘制箭头（统一入口）
\x20\x20\x20\x20
    Returns:
        tuple: (is_bidir, forward_is_above, no_reaction, bidir_style)
            is_bidir: 是否绘制了双向箭头
            forward_is_above: 正向反应是否对应箭头上方（仅 bidir style1 时有意义）
            no_reaction: 是否为无法进行的反应（True 时不应将该反应加入 JSON）
            bidir_style: 双向箭头样式（0=非双向, 1=上下两条反向箭头, 2=双平行线两端V形）
    """

    is_bidir = random.random() < bidir_prob
    if is_bidir:
        forward_is_above = random.choice([True, False])
        bidir_style = random.choice([1, 2])
        if bidir_style == 1:
            draw_arrow_bidir1(draw, start, end, color, forward_is_above=forward_is_above)
        elif bidir_style == 2:
            draw_arrow_bidir2(canvas, start, end, color)
        return True, forward_is_above, False, bidir_style
    else:
        if arrow_type == 1:
            if random.random() < no_rxn_prob:
                draw_arrow_type1_no_rxn(draw, start, end, color)
                return False, None, True, 0
            else:
                draw_arrow_type1(draw, start, end, color)
        else:
            draw_arrow_type2(canvas, start, end, color)
        return False, None, False, 0


def check_bounds(layout_json, canvas_width, canvas_height):
    """检查所有 bbox 是否在画布范围内
\x20\x20\x20\x20
    Args:
        layout_json: 布局 JSON 列表
        canvas_width: 画布宽度
        canvas_height: 画布高度
\x20\x20\x20\x20
    Returns:
        bool: 所有 bbox 都在画布内返回 True，否则返回 False
    """
    for reaction in layout_json:
        if reaction is None:
            continue
        for role in ['reactants', 'conditions', 'products']:
            for item in reaction[role]:
                x1, y1, x2, y2 = item['bbox']
                if x1 < 0 or y1 < 0 or x2 > canvas_width or y2 > canvas_height:
                    return False
    return True


def random_condition_text():
    """随机生成反应条件文本"""
    return random.sample(cond_list, 1)


def crop(canvas, layout_json=None):
    """裁剪画布，去除四边多余白边，并同步偏移 layout_json 中的 bbox 坐标"""
    canvas_width, canvas_height = canvas.size

    # 左边界
    min_x = 0
    for x in range(canvas_width):
        if any(canvas.getpixel((x, y)) != (255, 255, 255) for y in range(canvas_height)):
            min_x = x
            break

    # 上边界
    min_y = 0
    for y in range(canvas_height):
        if any(canvas.getpixel((x, y)) != (255, 255, 255) for x in range(canvas_width)):
            min_y = y
            break

    # 右边界
    max_x = canvas_width
    for x in range(canvas_width - 1, -1, -1):
        if any(canvas.getpixel((x, y)) != (255, 255, 255) for y in range(canvas_height)):
            max_x = x + 1
            break

    # 下边界
    max_y = canvas_height
    for y in range(canvas_height - 1, -1, -1):
        if any(canvas.getpixel((x, y)) != (255, 255, 255) for x in range(canvas_width)):
            max_y = y + 1
            break

    pad = random.randint(30, 50)
    left = max(0, min_x - pad)
    top = max(0, min_y - pad)
    right = min(canvas_width, max_x + pad)
    bottom = min(canvas_height, max_y + pad)

    canvas = canvas.crop((left, top, right, bottom))

    # 同步偏移所有 bbox 坐标（用 id() 去重，避免共享引用被多次修改）
    if layout_json is not None:
        processed = set()
        for reaction in layout_json:
            if reaction is None:
                continue
            for role in ('reactants', 'conditions', 'products'):
                for item in reaction[role]:
                    if id(item) in processed:
                        continue
                    processed.add(id(item))
                    bbox = item['bbox']
                    item['bbox'] = [bbox[0] - left, bbox[1] - top,
                                    bbox[2] - left, bbox[3] - top]

    return canvas


def process_label(canvas, layout_json):
    """坐标归一化到 0-999"""
    canvas_width, canvas_height = canvas.size

    roles = ['reactants', 'conditions', 'products']
    for reaction in layout_json:
        for role in roles:
            new_items = []
            for item in reaction[role]:
                x1 = max(0, min(int(item['bbox'][0] / canvas_width * 1000), 999))
                y1 = max(0, min(int(item['bbox'][1] / canvas_height * 1000), 999))
                x2 = max(0, min(int(item['bbox'][2] / canvas_width * 1000), 999))
                y2 = max(0, min(int(item['bbox'][3] / canvas_height * 1000), 999))
                # 跳过完全退化的 bbox（宽或高为 0）
                if x2 <= x1 or y2 <= y1:
                    continue
                new_item = {'bbox': [x1, y1, x2, y2], 'content': item['content']}
                new_items.append(new_item)
            reaction[role] = new_items


def generate_reaction(num_mols_range=(1, 2), num_conds_range=(0, 2), text_prob=0.7,
                      identifier_prob=0.1, inorganic_prob=0.1):
    """
    生成单个反应方程
\x20\x20\x20\x20
    Args:
        num_mols_range: 分子数量范围，可以是 tuple 或 list
        num_conds_range: 条件数量范围
        text_prob: 条件为文本的概率
        identifier_prob: 每个分子位置被替换为标识符的概率
        inorganic_prob: 每个分子位置被替换为无机物公式的概率
\x20\x20\x20\x20
    Returns:
        mols: list of (value, mol_type)
            - value: SMILES 字符串、标识符文本或无机物 HTML 公式
            - mol_type: "molecule" / "identifier" / "inorganic"
        conds: list of (condition, condition_is_text)
    """
    if isinstance(num_mols_range, (list, tuple)) and len(num_mols_range) == 2:
        num_mols = random.randint(num_mols_range[0], num_mols_range[1])
    elif isinstance(num_mols_range, list):
        num_mols = random.choice(num_mols_range)
    else:
        num_mols = num_mols_range

    smiles = get_random_smiles(num_mols)

    # 每个分子位置有 identifier_prob 概率替换为标识符，inorganic_prob 概率替换为无机物
    mols = []
    for smi in smiles:
        r = random.random()
        if r < identifier_prob:
            mols.append((generate_identifier(), "identifier"))
        elif r < identifier_prob + inorganic_prob:
            mols.append((get_random_inorganic(), "inorganic"))
        else:
            mols.append((smi, "molecule"))

    if isinstance(num_conds_range, (list, tuple)) and len(num_conds_range) == 2:
        num_conds = random.randint(num_conds_range[0], num_conds_range[1])
    else:
        num_conds = num_conds_range

    conds = []
    has_mol_cond = False  # 已有分子条件标记，防止两个条件都是分子
    for i in range(num_conds):
        if has_mol_cond or random.random() < text_prob:
            condition = random_condition_text()[0]
            condition_is_text = True
        else:
            condition = get_random_smiles(1)[0]
            condition_is_text = False
            has_mol_cond = True
        conds.append((condition, condition_is_text))

    return mols, conds


def build_result(img_path, layout_json):
    """构建最终的 JSON 结果"""
    return {
        "messages": [
            {
                "content": f"<image> {reaction_parsing_instruct}",
                "role": "user"
            },
            {
                "content": convert_to_special_token_format(layout_json),
                "role": "assistant"
            },
        ],
        "images": [
            img_path
        ]
    }


def _seeded_generate(generate_func, output_dir, output_prefix, sample_seed):
    """Make one sample independent of worker scheduling and process inheritance."""
    random.seed(sample_seed)
    np.random.seed(sample_seed % (2 ** 32))
    cv2.setRNGSeed(sample_seed % 2_147_483_647)
    return generate_func(output_dir, output_prefix)


def run_parallel_generation(generate_func, image_num, output_dir, prefix,
                            max_workers=128, batch_size=1000, seed=None,
                            seed_namespace="stage1"):
    """
    分 batch 并行运行图像生成，每完成一个 batch 保存临时 JSON，最后合并。
\x20\x20\x20\x20
    Args:
        generate_func: 生成单张图像的函数，签名为 (output_dir, output_prefix) -> result
        image_num: 生成图像数量
        output_dir: 输出目录
        prefix: 文件名前缀模板，如 'single_line_{}'
        max_workers: 最大工作进程数
        batch_size: 每个 batch 的样本数量
        seed: 全局确定性 seed；正式复现入口必须显式传入
        seed_namespace: 类别命名空间，避免不同类别使用相同样本 seed
    """
    from tqdm import tqdm
    import os

    tmp_dir = output_dir + '_tmp_json'
    os.makedirs(tmp_dir, exist_ok=True)

    num_batches = (image_num + batch_size - 1) // batch_size
    all_json = [None] * image_num

    for batch_idx in tqdm(range(num_batches), desc="Batch progress", unit="batch"):
        start = batch_idx * batch_size
        end = min(start + batch_size, image_num)
        batch_len = end - start
        batch_results = [None] * batch_len

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            if seed is None:
                future_to_offset = {
                    executor.submit(generate_func, output_dir, prefix.format(i)): i - start
                    for i in range(start, end)
                }
            else:
                future_to_offset = {
                    executor.submit(
                        _seeded_generate,
                        generate_func,
                        output_dir,
                        prefix.format(i),
                        seed_for_sample(int(seed), f"{seed_namespace}:{i}"),
                    ): i - start
                    for i in range(start, end)
                }

            for future in as_completed(future_to_offset):
                offset = future_to_offset[future]
                try:
                    batch_results[offset] = future.result()
                except Exception as e:
                    print(f"[batch {batch_idx}] task {start + offset} failed: {e}")

        all_json[start:end] = batch_results

        tmp_path = os.path.join(tmp_dir, f'batch_{batch_idx}.json')
        with open(tmp_path, 'w') as f:
            json.dump(batch_results, f, indent=4)
        print(f"Batch {batch_idx}/{num_batches} saved to {tmp_path} "
              f"({sum(1 for r in batch_results if r is not None)}/{batch_len} succeeded)")

    final_path = output_dir + '.json'
    with open(final_path, 'w') as f:
        json.dump(all_json, f, indent=4)

    print(f"All {image_num} samples merged to {final_path}, "
          f"success: {sum(1 for r in all_json if r is not None)}/{image_num}")

    if os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir)
        print(f"Temp dir removed: {tmp_dir}")

    return all_json
