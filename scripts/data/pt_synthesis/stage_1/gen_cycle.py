"""环状反应流程图生成"""
import math
import os
import random
import sys
from PIL import Image, ImageDraw, ImageFont
from draw_utils import (
    font_path_list, get_random_smiles, draw_molecule, calc_mol_size,
    draw_arrow, random_condition_text, crop, process_label,
    build_result, run_parallel_generation,
    draw_identifier, draw_inorganic, generate_identifier, get_random_inorganic
)
from gen_object_detect import draw_cond_img


MOL_SIZE_RANGE = (100, 300)


def generate_reaction(identifier_prob=0.1, inorganic_prob=0.1):
    """生成单个反应方程 - 环状专用
\x20\x20\x20\x20
    Returns:
        mols: list of (value, mol_type)
        conds: list of (condition, condition_is_text)
    """
    num_mols = 1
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

    num_conds = 1
    conds = []
    for i in range(num_conds):
        if random.random() < 0.5:
            condition = random_condition_text()[0]
            condition_is_text = True
        else:
            condition = get_random_smiles(1)[0]
            condition_is_text = False
        conds.append((condition, condition_is_text))

    return mols, conds


def draw_curve_arrow(draw, start, end, color=(0,0,0), width=3, arrow_length=15, curvature=-0.2, bidir=False):
    """绘制弯曲箭头（支持双向）"""
    x0, y0 = start
    x1, y1 = end

    # 计算中点
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2

    # 计算法向量（垂直方向）
    dx = x1 - x0
    dy = y1 - y0
    length = math.hypot(dx, dy)
    if length == 0:
        length = 1e-8  # 防止除0
    ndx = -dy / length
    ndy = dx / length

    # 计算控制点（中点沿法向量偏移）
    control_x = mx + ndx * length * curvature
    control_y = my + ndy * length * curvature

    # 采样贝塞尔曲线的点
    points = []
    for t in [i/20 for i in range(21)]:  # 0到1，取21个点
        xt = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * control_x + t ** 2 * x1
        yt = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * control_y + t ** 2 * y1
        points.append((xt, yt))

    # 画曲线（PIL不支持真正的曲线，只能用多段线逼近）
    draw.line(points, fill=color, width=width)

    # 算箭头展开角度
    arrow_angle = math.radians(20)
    sin_a = math.sin(arrow_angle)
    cos_a = math.cos(arrow_angle)

    # ---- 终点箭头（正向） ----
    (x_prev, y_prev), (x_last, y_last) = points[-2], points[-1]
    dx = x_last - x_prev
    dy = y_last - y_prev
    length = math.hypot(dx, dy)
    if length == 0:
        length = 1e-8
    dx /= length
    dy /= length

    lx = cos_a * dx - sin_a * dy
    ly = sin_a * dx + cos_a * dy
    rx = cos_a * dx + sin_a * dy
    ry = -sin_a * dx + cos_a * dy

    left_point = (x_last - arrow_length * lx, y_last - arrow_length * ly)
    right_point = (x_last - arrow_length * rx, y_last - arrow_length * ry)

    draw.line([left_point, (x_last, y_last)], fill=color, width=width)
    draw.line([right_point, (x_last, y_last)], fill=color, width=width)

    # ---- 起点箭头（反向，仅双向时绘制） ----
    if bidir:
        (x_first, y_first), (x_next, y_next) = points[0], points[1]
        rdx = x_first - x_next
        rdy = y_first - y_next
        rl = math.hypot(rdx, rdy)
        if rl == 0:
            rl = 1e-8
        rdx /= rl
        rdy /= rl

        rlx = cos_a * rdx - sin_a * rdy
        rly = sin_a * rdx + cos_a * rdy
        rrx = cos_a * rdx + sin_a * rdy
        rry = -sin_a * rdx + cos_a * rdy

        left_pt = (x_first - arrow_length * rlx, y_first - arrow_length * rly)
        right_pt = (x_first - arrow_length * rrx, y_first - arrow_length * rry)

        draw.line([left_pt, (x_first, y_first)], fill=color, width=width)
        draw.line([right_pt, (x_first, y_first)], fill=color, width=width)


def draw_curve_arrow_bidir2(draw, start, end, color=(0,0,0), width=3, arrow_length=15, curvature=-0.2):
    """双向弯曲箭头样式2：两条平行贝塞尔曲线，箭头方向相反
\x20\x20\x20\x20
    两条曲线形状相同（相同 curvature），沿法向量方向各偏移 offset 像素，
    一条在终点画正向箭头，另一条在起点画反向箭头。
    """
    x0, y0 = start
    x1, y1 = end

    adx = x1 - x0
    ady = y1 - y0
    length = math.hypot(adx, ady)
    if length < 1e-8:
        return

    # 法向量（垂直于起止连线）
    ndx = -ady / length
    ndy = adx / length
    offset = random.randint(4, 6)

    arrow_angle = math.radians(20)
    sin_a = math.sin(arrow_angle)
    cos_a = math.cos(arrow_angle)

    for sign, arrow_at_end in [(1, True), (-1, False)]:
        # 沿法向量偏移起止点
        ox, oy = ndx * offset * sign, ndy * offset * sign
        sx, sy = x0 + ox, y0 + oy
        ex, ey = x1 + ox, y1 + oy

        # 贝塞尔控制点
        mx, my = (sx + ex) / 2, (sy + ey) / 2
        ctrl_x = mx + ndx * length * curvature
        ctrl_y = my + ndy * length * curvature

        # 采样曲线
        points = []
        for t in [i / 20 for i in range(21)]:
            xt = (1 - t) ** 2 * sx + 2 * (1 - t) * t * ctrl_x + t ** 2 * ex
            yt = (1 - t) ** 2 * sy + 2 * (1 - t) * t * ctrl_y + t ** 2 * ey
            points.append((xt, yt))

        draw.line(points, fill=color, width=width)

        # 箭头方向
        if arrow_at_end:
            (xp, yp), (xl, yl) = points[-2], points[-1]
        else:
            (xl, yl), (xp, yp) = points[0], points[1]
        d_x, d_y = xl - xp, yl - yp
        al = math.hypot(d_x, d_y)
        if al < 1e-8:
            continue
        d_x /= al
        d_y /= al

        lx = cos_a * d_x - sin_a * d_y
        ly = sin_a * d_x + cos_a * d_y
        rx = cos_a * d_x + sin_a * d_y
        ry = -sin_a * d_x + cos_a * d_y

        lp = (xl - arrow_length * lx, yl - arrow_length * ly)
        rp = (xl - arrow_length * rx, yl - arrow_length * ry)
        draw.line([lp, (xl, yl)], fill=color, width=width)
        draw.line([rp, (xl, yl)], fill=color, width=width)


COND_MOL_SIZE = (75, 180)


def _bbox_edge_point(cx, cy, hw, hh, dx, dy, gap=5):
    """从 (cx,cy) 沿 (dx,dy) 方向到达半宽 hw、半高 hh 的矩形边缘 + gap"""
    length = math.hypot(dx, dy)
    if length < 1e-8:
        return cx, cy
    ndx, ndy = dx / length, dy / length
    if abs(ndx) < 1e-8:
        t = hh / abs(ndy)
    elif abs(ndy) < 1e-8:
        t = hw / abs(ndx)
    else:
        t = min(hw / abs(ndx), hh / abs(ndy))
    t += gap
    return int(cx + ndx * t), int(cy + ndy * t)


def _get_all_mol_entries(grid_pos):
    """从 grid_pos 提取所有分子的 {bbox, content} 条目（去重）"""
    mols = []
    seen = set()
    for row in grid_pos:
        for col in row:
            if col is not None:
                for item in col:
                    key = tuple(item['bbox'])
                    if key not in seen:
                        seen.add(key)
                        mols.append(item)
    return mols


def _cross(o, a, b):
    """叉积 (a-o) × (b-o)"""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _segments_intersect(A, B, C, D):
    """判断线段 AB 与线段 CD 是否严格相交（端点不算）"""
    d1 = _cross(C, D, A)
    d2 = _cross(C, D, B)
    d3 = _cross(A, B, C)
    d4 = _cross(A, B, D)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and \
           ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))


def _connect_cycles(canvas, grid_pos1, grid_pos2):
    """在两个环之间画 1-2 个连接箭头，返回对应的 JSON 条目。
\x20\x20\x20\x20
    Returns:
        list of entries, 或 None（箭头交叉，调用方应重试）
    """
    draw = ImageDraw.Draw(canvas)
    arrow_color = (0, 0, 0)

    mols1 = _get_all_mol_entries(grid_pos1)
    mols2 = _get_all_mol_entries(grid_pos2)

    # 计算所有分子对之间的距离
    pairs = []
    for i, m1 in enumerate(mols1):
        b1 = m1['bbox']
        cx1, cy1 = (b1[0] + b1[2]) / 2, (b1[1] + b1[3]) / 2
        for j, m2 in enumerate(mols2):
            b2 = m2['bbox']
            cx2, cy2 = (b2[0] + b2[2]) / 2, (b2[1] + b2[3]) / 2
            dist = math.hypot(cx2 - cx1, cy2 - cy1)
            pairs.append((dist, i, j))
    pairs.sort()

    # 选择 1-2 个最近且不重复的分子对
    num_connect = random.choice([1, 1, 2])
    selected = []
    used_i, used_j = set(), set()
    for dist, i, j in pairs:
        if i not in used_i and j not in used_j:
            selected.append((i, j))
            used_i.add(i)
            used_j.add(j)
        if len(selected) >= num_connect:
            break

    # ---- 第一阶段：预计算所有箭头端点 ----
    arrow_segments = []
    arrow_meta = []
    for idx1, idx2 in selected:
        m1 = mols1[idx1]
        m2 = mols2[idx2]
        b1, b2 = m1['bbox'], m2['bbox']

        cx1, cy1 = (b1[0] + b1[2]) // 2, (b1[1] + b1[3]) // 2
        cx2, cy2 = (b2[0] + b2[2]) // 2, (b2[1] + b2[3]) // 2
        hw1, hh1 = (b1[2] - b1[0]) / 2, (b1[3] - b1[1]) / 2
        hw2, hh2 = (b2[2] - b2[0]) / 2, (b2[3] - b2[1]) / 2
        ddx, ddy = cx2 - cx1, cy2 - cy1

        gap = random.randint(3, 8)
        arrow_start = _bbox_edge_point(cx1, cy1, hw1, hh1, ddx, ddy, gap)
        arrow_end = _bbox_edge_point(cx2, cy2, hw2, hh2, -ddx, -ddy, gap)

        arrow_segments.append((arrow_start, arrow_end))
        arrow_meta.append((m1, m2, ddx, ddy, arrow_start, arrow_end))

    # ---- 交叉检测 ----
    for i in range(len(arrow_segments)):
        for j in range(i + 1, len(arrow_segments)):
            A, B = arrow_segments[i]
            C, D = arrow_segments[j]
            if _segments_intersect(A, B, C, D):
                return None

    # ---- 第二阶段：无交叉，正式绘制 ----
    entries = []
    for m1, m2, ddx, ddy, arrow_start, arrow_end in arrow_meta:
        is_bidir, fwd_above, no_rxn, bstyle = draw_arrow(
            draw, arrow_start, arrow_end, color=arrow_color,
            canvas=canvas, bidir_prob=0.15, no_rxn_prob=0
        )

        # 生成条件
        if random.random() < 0.7:
            cond_text = random_condition_text()[0]
            cond_img = draw_cond_img(cond_text, font_path_list)
            cond_content = "text"
        else:
            cond_smi = get_random_smiles(1)[0]
            cond_img = draw_molecule(cond_smi, calc_mol_size(cond_smi, *COND_MOL_SIZE))
            cond_content = "molecule"

        cond_w, cond_h = cond_img.size
        acx = (arrow_start[0] + arrow_end[0]) // 2
        acy = (arrow_start[1] + arrow_end[1]) // 2

        if abs(ddx) > abs(ddy):
            cond_x = acx - cond_w // 2
            if random.choice([True, False]):
                cond_y = acy - cond_h - random.randint(5, 10)
            else:
                cond_y = acy + random.randint(5, 10)
        else:
            if random.choice([True, False]):
                cond_x = acx - cond_w - random.randint(5, 10)
            else:
                cond_x = acx + random.randint(5, 10)
            cond_y = acy - cond_h // 2

        canvas.paste(cond_img, (cond_x, cond_y))
        cond_bbox = {
            "bbox": [cond_x, cond_y, cond_x + cond_w, cond_y + cond_h],
            "content": cond_content
        }

        if is_bidir:
            # 双向箭头：条件同时视为正逆反应的条件，两条反应共用同一条件
            entries.append({
                "reactants": [m1], "conditions": [cond_bbox], "products": [m2]
            })
            entries.append({
                "reactants": [m2], "conditions": [cond_bbox], "products": [m1]
            })
        else:
            entries.append({
                "reactants": [m1], "conditions": [cond_bbox], "products": [m2]
            })

    return entries


def _build_mols_pos_list(grid_pos, N):
    """根据反应数量 N 从 grid_pos 构建环形遍历顺序列表"""
    if N == 4:
        return [grid_pos[0][0][0], grid_pos[1][1][0], grid_pos[2][0][0], grid_pos[1][0][0]]
    elif N == 5:
        return [grid_pos[0][0][0], grid_pos[1][1][0], grid_pos[2][1][0], grid_pos[2][0][0], grid_pos[1][0][0]]
    elif N == 6:
        return [grid_pos[0][0][0], grid_pos[1][1][0], grid_pos[2][1][0], grid_pos[3][0][0], grid_pos[2][0][0], grid_pos[1][0][0]]
    return []


def _plan_internal_link(N):
    """50% 概率计划一条环内非相邻分子连接，返回 (idx_a, idx_b) 或 None"""
    if random.random() > 0.5:
        return None
    if N < 4:
        return None
    non_adj = []
    for i in range(N):
        for j in range(i + 1, N):
            diff = min(j - i, N - (j - i))
            if diff >= 2:
                non_adj.append((i, j))
    if not non_adj:
        return None
    return random.choice(non_adj)


def _draw_internal_link(canvas, mols_pos_list, idx_a, idx_b):
    """在两个非相邻分子间画无条件直线箭头，返回对应反应 JSON 条目"""
    m_a = mols_pos_list[idx_a]
    m_b = mols_pos_list[idx_b]

    b_a, b_b = m_a['bbox'], m_b['bbox']
    cx_a, cy_a = (b_a[0] + b_a[2]) // 2, (b_a[1] + b_a[3]) // 2
    cx_b, cy_b = (b_b[0] + b_b[2]) // 2, (b_b[1] + b_b[3]) // 2
    hw_a, hh_a = (b_a[2] - b_a[0]) / 2, (b_a[3] - b_a[1]) / 2
    hw_b, hh_b = (b_b[2] - b_b[0]) / 2, (b_b[3] - b_b[1]) / 2

    ddx, ddy = cx_b - cx_a, cy_b - cy_a
    gap = random.randint(3, 8)
    arrow_start = _bbox_edge_point(cx_a, cy_a, hw_a, hh_a, ddx, ddy, gap)
    arrow_end = _bbox_edge_point(cx_b, cy_b, hw_b, hh_b, -ddx, -ddy, gap)

    draw = ImageDraw.Draw(canvas)
    is_bidir, fwd_above, _, _bstyle = draw_arrow(
        draw, arrow_start, arrow_end, color=(0, 0, 0),
        canvas=canvas, bidir_prob=0.3, no_rxn_prob=0
    )

    entries = []
    if is_bidir:
        entries.append({"reactants": [m_a], "conditions": [], "products": [m_b]})
        entries.append({"reactants": [m_b], "conditions": [], "products": [m_a]})
    else:
        entries.append({"reactants": [m_a], "conditions": [], "products": [m_b]})
    return entries


def _make_item_img(item_value, mol_type):
    """根据类型（分子、标识符或无机物）生成对应图像"""
    if mol_type == "identifier":
        return draw_identifier(item_value)
    elif mol_type == "inorganic":
        return draw_inorganic(item_value)
    else:
        return draw_molecule(item_value, calc_mol_size(item_value, *MOL_SIZE_RANGE))


def arrange_mols(canvas, start_x, start_y, reactions):
    """布置分子位置 - 偏移量根据分子大小线性确定"""

    # ---- 预生成所有分子图像并获取尺寸 ----
    mol_imgs = []
    mol_cts = []
    for rxn in reactions:
        item_value, mt = rxn[0][0]
        ct = "text" if mt == "inorganic" else mt
        mol_imgs.append(_make_item_img(item_value, mt))
        mol_cts.append(ct)
    mol_sizes = [img.size for img in mol_imgs]  # [(w, h), ...]

    def paste(idx, x, y):
        """粘贴预生成的分子到画布并返回 bbox 条目"""
        w, h = mol_sizes[idx]
        canvas.paste(mol_imgs[idx], (x, y))
        return [{"bbox": [x, y, x + w, y + h], "content": mol_cts[idx]}]

    def paste_img(img, ct, x, y):
        """直接粘贴图像并返回 bbox 条目（用于重复位置）"""
        w, h = img.size
        canvas.paste(img, (x, y))
        return [{"bbox": [x, y, x + w, y + h], "content": ct}]

    # 间距公式: gap = k * avg(size_a, size_b) + 随机微调
    def h_gap(wa, wb, k=0.52):
        """根据两个分子宽度线性计算水平间距"""
        return int(k * (wa + wb) / 2) + random.randint(13, 33)

    def v_gap(ha, hb, k=0.78):
        """根据两个分子高度线性计算垂直间距"""
        return int(k * (ha + hb) / 2) + random.randint(13, 33)

    w = [s[0] for s in mol_sizes]  # 各分子宽度
    h = [s[1] for s in mol_sizes]  # 各分子高度

    if len(reactions) == 4:
        grid_pos = [[None]*2 for _ in range(3)]

        # Mol0: 顶部 - 初始 x 偏移留出左侧分子空间
        x = start_x + w[1] + h_gap(w[0], w[1]) + random.randint(13, 39)
        y = start_y
        grid_pos[0][0] = paste(0, x, y)

        # Mol1: 左中 - 偏移 = 自身宽度 + 基于双方宽度的间距
        x = grid_pos[0][0][0]["bbox"][0] - w[1] - h_gap(w[0], w[1])
        y = grid_pos[0][0][0]["bbox"][3] + v_gap(h[0], h[1])
        grid_pos[1][0] = paste(1, x, y)

        # Mol2: 右中
        x = grid_pos[0][0][0]["bbox"][2] + h_gap(w[0], w[2])
        y = grid_pos[0][0][0]["bbox"][3] + v_gap(h[0], h[2])
        grid_pos[1][1] = paste(2, x, y)

        # Mol3: 底部 - 基于中间行实际底部
        row1_bottom = max(grid_pos[1][0][0]["bbox"][3], grid_pos[1][1][0]["bbox"][3])
        avg_h_mid = (h[1] + h[2]) / 2
        x = grid_pos[0][0][0]["bbox"][0] + random.randint(-39, 39)
        y = row1_bottom + v_gap(avg_h_mid, h[3])
        grid_pos[2][0] = paste(3, x, y)

    elif len(reactions) == 5:
        grid_pos = [[None]*2 for _ in range(3)]

        # 预生成额外位置的图像（grid_pos[2][1] 使用 reactions[2] 的数据）
        extra_val, extra_mt = reactions[2][0][0]
        extra_ct = "text" if extra_mt == "inorganic" else extra_mt
        extra_img = _make_item_img(extra_val, extra_mt)
        extra_w, extra_h = extra_img.size

        # Mol0: 顶部 - 留出左侧最宽分子的空间
        left_max_w = max(w[1], w[3])
        x = start_x + left_max_w + h_gap(w[0], left_max_w) + random.randint(13, 39)
        y = start_y
        grid_pos[0][0] = paste(0, x, y)

        # Mol1: 左中
        x = grid_pos[0][0][0]["bbox"][0] - w[1] - h_gap(w[0], w[1])
        y = grid_pos[0][0][0]["bbox"][3] + v_gap(h[0], h[1])
        grid_pos[1][0] = paste(1, x, y)

        # Mol2: 右中
        x = grid_pos[0][0][0]["bbox"][2] + h_gap(w[0], w[2])
        y = grid_pos[0][0][0]["bbox"][3] + v_gap(h[0], h[2])
        grid_pos[1][1] = paste(2, x, y)

        # Mol3: 左下 - 基于中间行实际底部
        row1_bottom = max(grid_pos[1][0][0]["bbox"][3], grid_pos[1][1][0]["bbox"][3])
        x = grid_pos[1][0][0]["bbox"][0] + random.randint(-26, 26)
        y = row1_bottom + v_gap(h[1], h[3])
        grid_pos[2][0] = paste(3, x, y)

        # Extra: 右下（reactions[2] 的副本）
        x = grid_pos[1][1][0]["bbox"][0] + random.randint(-26, 26)
        y = row1_bottom + v_gap(h[2], extra_h)
        grid_pos[2][1] = paste_img(extra_img, extra_ct, x, y)

    elif len(reactions) == 6:
        grid_pos = [[None]*2 for _ in range(4)]

        # Mol0: 顶部
        left_max_w = max(w[1], w[3])
        x = start_x + left_max_w + h_gap(w[0], left_max_w) + random.randint(13, 39)
        y = start_y
        grid_pos[0][0] = paste(0, x, y)

        # Mol1: 左中
        x = grid_pos[0][0][0]["bbox"][0] - w[1] - h_gap(w[0], w[1])
        y = grid_pos[0][0][0]["bbox"][3] + v_gap(h[0], h[1])
        grid_pos[1][0] = paste(1, x, y)

        # Mol2: 右中
        x = grid_pos[0][0][0]["bbox"][2] + h_gap(w[0], w[2])
        y = grid_pos[0][0][0]["bbox"][3] + v_gap(h[0], h[2])
        grid_pos[1][1] = paste(2, x, y)

        # Mol3: 左下 - 基于中间行实际底部
        row1_bottom = max(grid_pos[1][0][0]["bbox"][3], grid_pos[1][1][0]["bbox"][3])
        x = grid_pos[1][0][0]["bbox"][0] + random.randint(-26, 26)
        y = row1_bottom + v_gap(h[1], h[3])
        grid_pos[2][0] = paste(3, x, y)

        # Mol4: 右下
        x = grid_pos[1][1][0]["bbox"][0] + random.randint(-26, 26)
        y = row1_bottom + v_gap(h[2], h[4])
        grid_pos[2][1] = paste(4, x, y)

        # Mol5: 底部 - 基于下层行实际底部
        row2_bottom = max(grid_pos[2][0][0]["bbox"][3], grid_pos[2][1][0]["bbox"][3])
        avg_h_mid2 = (h[3] + h[4]) / 2
        x = grid_pos[0][0][0]["bbox"][0] + random.randint(-39, 39)
        y = row2_bottom + v_gap(avg_h_mid2, h[5])
        grid_pos[3][0] = paste(5, x, y)

    return grid_pos


def arrange_arrows(canvas, grid_pos, reactions, draw_internal=True):
    """布置箭头和条件，可选交错生成环内连接反应"""

    def bbox_edge_point(cx, cy, hw, hh, dx, dy, gap=5):
        """从 (cx,cy) 沿 (dx,dy) 方向到达半宽 hw、半高 hh 的矩形边缘 + gap
\x20\x20\x20\x20\x20\x20\x20\x20
        根据分子实际大小计算射线与矩形边界的交点，而非固定比例缩短。
        """
        length = math.hypot(dx, dy)
        if length < 1e-8:
            return cx, cy
        ndx, ndy = dx / length, dy / length
        # 沿方向到矩形边缘的参数 t
        if abs(ndx) < 1e-8:
            t = hh / abs(ndy)
        elif abs(ndy) < 1e-8:
            t = hw / abs(ndx)
        else:
            t = min(hw / abs(ndx), hh / abs(ndy))
        t += gap
        return int(cx + ndx * t), int(cy + ndy * t)

    def get_direc(x1, y1, x2, y2):
        dx = x2 - x1
        dy = y2 - y1

        if dx >= 0 and dy > 0:
            return 0  # 右下
        elif dx < 0 and dy >= 0:
            return 1  # 左下
        elif dx <= 0 and dy < 0:
            return 2  # 左上
        else:
            return 3  # 右上

    draw = ImageDraw.Draw(canvas)
    json_output = []
    arrow_color = (0, 0, 0)
    mols_pos_list = _build_mols_pos_list(grid_pos, len(reactions))
    internal_link = _plan_internal_link(len(reactions)) if draw_internal else None

    for i in range(len(reactions)):
        reaction_entry = {"reactants": [], "conditions": [], "products": []}

        bbox_1 = mols_pos_list[i]['bbox']
        bbox_2 = mols_pos_list[(i+1) % len(reactions)]['bbox']

        center_1 = ((bbox_1[0]+bbox_1[2])//2, (bbox_1[1]+bbox_1[3])//2)
        center_2 = ((bbox_2[0]+bbox_2[2])//2, (bbox_2[1]+bbox_2[3])//2)

        dx = center_2[0] - center_1[0]
        dy = center_2[1] - center_1[1]

        hw_1, hh_1 = (bbox_1[2]-bbox_1[0])/2, (bbox_1[3]-bbox_1[1])/2
        hw_2, hh_2 = (bbox_2[2]-bbox_2[0])/2, (bbox_2[3]-bbox_2[1])/2

        gap = random.randint(3, 8)
        arrow_start = bbox_edge_point(center_1[0], center_1[1], hw_1, hh_1, dx, dy, gap)
        arrow_end = bbox_edge_point(center_2[0], center_2[1], hw_2, hh_2, -dx, -dy, gap)

        arrow_center = ((arrow_start[0]+arrow_end[0])//2, (arrow_start[1]+arrow_end[1])//2)
        arrow_direc = get_direc(arrow_start[0], arrow_start[1], arrow_end[0], arrow_end[1])

        condition, condition_is_text = reactions[i][1][0]
        if condition_is_text:
            cond_img = draw_cond_img(condition, font_path_list)
        else:
            cond_img = draw_molecule(condition, calc_mol_size(condition, *COND_MOL_SIZE))

        cond_w, cond_h = cond_img.size
        if arrow_direc == 0:
            cond_x, cond_y = arrow_center[0], arrow_center[1]-cond_h-random.randint(10, 15)
        elif arrow_direc == 1:
            cond_x, cond_y = arrow_center[0], arrow_center[1]+random.randint(10, 15)
        elif arrow_direc == 2:
            cond_x, cond_y = arrow_center[0]-cond_w-random.randint(10, 15), arrow_center[1]
        elif arrow_direc == 3:
            cond_x, cond_y = arrow_center[0]-cond_w-random.randint(10, 15), arrow_center[1]-cond_h-random.randint(10, 15)
        canvas.paste(cond_img, (cond_x, cond_y))
        cond_bbox = {"bbox": [cond_x, cond_y, cond_x+cond_w, cond_y+cond_h], "content": "text" if condition_is_text else "molecule"}

        # 随机决定是否双向箭头
        is_bidir = random.random() < 0.25
        if is_bidir:
            bidir_style = random.choice([1, 2])
            if bidir_style == 1:
                # 样式1：单条曲线两端箭头
                draw_curve_arrow(draw, arrow_start, arrow_end, color=arrow_color, bidir=True)
            else:
                # 样式2：两条平行曲线，箭头方向相反
                draw_curve_arrow_bidir2(draw, arrow_start, arrow_end, color=arrow_color)
        else:
            draw_curve_arrow(draw, arrow_start, arrow_end, color=arrow_color)

        src_entry = mols_pos_list[i]
        dst_entry = mols_pos_list[(i+1) % len(reactions)]

        if is_bidir:
            json_output.append({
                "reactants": [src_entry],
                "conditions": [cond_bbox],
                "products": [dst_entry]
            })
            json_output.append({
                "reactants": [dst_entry],
                "conditions": [cond_bbox],
                "products": [src_entry]
            })
        else:
            reaction_entry["reactants"] = [src_entry]
            reaction_entry["conditions"] = [cond_bbox]
            reaction_entry["products"] = [dst_entry]
            json_output.append(reaction_entry)

        if internal_link is not None and internal_link[0] == i:
            json_output.extend(
                _draw_internal_link(canvas, mols_pos_list, internal_link[0], internal_link[1])
            )

    return json_output


def arrange_reactions(canvas, start_x, start_y, reactions):
    """布局函数 - 环状布局
\x20\x20\x20\x20
    Returns:
        json_output: 反应解析数据列表
        grid_pos: 分子网格位置（供环内/环间连接使用）
    """
    grid_pos = arrange_mols(canvas, start_x, start_y, reactions)
    json_output = arrange_arrows(canvas, grid_pos, reactions)

    return json_output, grid_pos


def generate_image_and_json(output_dir, output_prefix):
    """主函数 - 50% 概率生成双环"""
    MAX_RETRIES = 5
    canvas_width = 3000
    canvas_height = 3000

    two_cycles = random.random() < 0.5

    for _attempt in range(MAX_RETRIES):
        canvas = Image.new('RGB', (canvas_width, canvas_height), 'white')

        if two_cycles:
            # ---- 双环模式 ----
            n1 = random.randint(4, 6)
            n2 = random.randint(4, 6)
            reactions1 = [generate_reaction() for _ in range(n1)]
            reactions2 = [generate_reaction() for _ in range(n2)]

            horizontal = random.choice([True, False])
            grid_pos1 = arrange_mols(canvas, 500, 500, reactions1)
            all_mols1 = _get_all_mol_entries(grid_pos1)
            if horizontal:
                start_x2 = max(m['bbox'][2] for m in all_mols1) + random.randint(200, 350)
                grid_pos2 = arrange_mols(canvas, start_x2, 500, reactions2)
            else:
                start_y2 = max(m['bbox'][3] for m in all_mols1) + random.randint(200, 350)
                grid_pos2 = arrange_mols(canvas, 500, start_y2, reactions2)

            json1 = arrange_arrows(canvas, grid_pos1, reactions1)
            connect_entries = _connect_cycles(canvas, grid_pos1, grid_pos2)

            if connect_entries is None:
                continue

            json2 = arrange_arrows(canvas, grid_pos2, reactions2)
            layout_json = json1 + connect_entries + json2
        else:
            # ---- 单环模式（环内连接已在 arrange_arrows 中交错生成） ----
            num_equations = random.randint(4, 6)
            reactions = [generate_reaction() for _ in range(num_equations)]
            layout_json, grid_pos = arrange_reactions(canvas, 500, 500, reactions)

        break
    else:
        canvas = Image.new('RGB', (canvas_width, canvas_height), 'white')
        num_equations = random.randint(4, 6)
        reactions = [generate_reaction() for _ in range(num_equations)]
        layout_json, grid_pos = arrange_reactions(canvas, 500, 500, reactions)

    # 保存图像
    img_path = f"{output_dir}/{output_prefix}.png"
    canvas = crop(canvas, layout_json)
    canvas.save(img_path)
    process_label(canvas, layout_json)

    return build_result(img_path, layout_json)


if __name__ == '__main__':
    IMAGE_NUM = 40000
    OUTPUT_DIR = 'stage_1/images/cycle'
    PREFIX = 'cycle_{}'

    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, 'cycle.txt')
    print(f"中间信息输出到: {os.path.abspath(log_path)}", flush=True)
    with open(log_path, 'w', encoding='utf-8') as log_file:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        try:
            sys.stdout = sys.stderr = log_file
            run_parallel_generation(generate_image_and_json, IMAGE_NUM, OUTPUT_DIR, PREFIX)
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr
