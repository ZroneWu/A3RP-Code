"""分支反应流程图生成"""
import os
import random
import sys
from PIL import Image, ImageDraw, ImageFont
from draw_utils import (
    font_path_list, ARIAL_FONT_PATH, get_random_smiles, draw_molecule, calc_mol_size,
    draw_arrow, random_condition_text, crop, process_label, check_bounds,
    build_result, run_parallel_generation, COND_GAP_RANGE,
    draw_identifier, draw_inorganic, generate_identifier, get_random_inorganic, OR_PROB
)
from gen_object_detect import draw_cond_img


COND_MOL_SIZE = (75, 200)  # 条件分子的尺寸范围（较小）


def generate_reaction(identifier_prob=0.05, inorganic_prob=0.1):
    """生成单个反应方程 - 分支专用

    Returns:
        mols: list of (value, mol_type)
        conds: list of (condition, condition_is_text)
    """
    num_mols = random.choice([1,1,1,1,1,1,1,2,2,2])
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

    num_conds = random.randint(0, 2)
    conds = []
    has_mol_cond = False  # 已有分子条件标记，防止两个条件都是分子
    for i in range(num_conds):
        if has_mol_cond or random.random() < 0.7:  # 70%概率条件是文本
            condition = random_condition_text()[0]
            condition_is_text = True
        else:
            condition = get_random_smiles(1)[0]
            condition_is_text = False
            has_mol_cond = True
        conds.append((condition, condition_is_text))

    return mols, conds


def json_insert(json_output, *reaction_entries):
    """添加branch分支（支持一个或多个 reaction_entry）
\x20\x20\x20\x20
    找到 json_output 中第一个 None 占位符，用第一个 entry 替换，
    其余 entry 依次插入其后。
    """
    cur = 0
    while json_output[cur] != None:
        cur += 1
    json_output[cur] = reaction_entries[0]
    for i, entry in enumerate(reaction_entries[1:], 1):
        json_output.insert(cur + i, entry)
    return json_output


def arrange_reactions(canvas, start_x, start_y, reactions, arrow_type=1):
    """布局函数 - 分支布局
\x20\x20\x20\x20
    行内纵坐标对齐逻辑：
        记录行内所有已放置元素（分子/条件文本/条件分子）的最大和最小纵坐标,
        后续元素以 mid_y = (line_min_y + line_max_y) // 2 为轴居中放置。
        箭头和 +/or 连接符也使用 mid_y 作为纵坐标。
    """
    draw = ImageDraw.Draw(canvas)
    json_output = []
    new_reactions = []
    i = 0
    while i<len(reactions):
        line_rxn_num = random.randint(2, 3)
        new_reactions.append(reactions[i:i+line_rxn_num])
        i+=line_rxn_num
    if len(new_reactions[-1]) == 1:
        del new_reactions[-1]
    x = start_x
    y = start_y
    arrow_color = (0, 0, 0)
    grid_pos = [[[] for i in range(3)] for i in range(len(new_reactions))]
    grid_len = [len(item) for item in new_reactions]
    # grid_or[line_idx][rxn_idx] = True 表示该位置的分子用 "or" 连接
    grid_or = [[False for _ in range(3)] for _ in range(len(new_reactions))]
    arrow_direc_list = []
    head_or = False
    tail_or = False

    for line_idx, line_rxns in enumerate(new_reactions):
        line_min_y = float('inf')   # 行内最小纵坐标（y1）
        line_max_y = float('-inf')  # 行内最大纵坐标（y2）
        line_started = False         # 是否已放置行内首个元素

        arrow_direc = random.choice([True, False])  # True向右
        arrow_direc_list.append(arrow_direc)

        # 确定当前行中哪个 rxn_idx 是树的 head / tail
        if line_idx == 0:
            head_rxn_idx = 0 if arrow_direc else len(line_rxns) - 1
            head_mols = line_rxns[head_rxn_idx][0]
            head_or = len(head_mols) >= 2 and random.random() < OR_PROB
        if line_idx == len(new_reactions) - 1:
            tail_rxn_idx = len(line_rxns) - 1 if arrow_direc else 0
            tail_mols = line_rxns[tail_rxn_idx][0]
            tail_or = len(tail_mols) >= 2 and random.random() < OR_PROB

        list_mols, list_conds, list_cond_above = [], [], []
        bidir_flags = []  # None=单向, True/False=双向(forward_is_above)
        bidir_styles = []  # 0=非双向, 1=上下两条反向箭头, 2=双平行线两端V形
        no_rxn_flags = []  # 是否为无反应箭头
        for rxn_idx, (reactants, conditions) in enumerate(line_rxns):
            # 判断当前分子组是否为 head / tail
            is_tree_head = (line_idx == 0 and rxn_idx == (0 if arrow_direc else len(line_rxns) - 1))
            is_tree_tail = (line_idx == len(new_reactions) - 1 and rxn_idx == (len(line_rxns) - 1 if arrow_direc else 0))
            use_or = (is_tree_head and head_or) or (is_tree_tail and tail_or)
            grid_or[line_idx][rxn_idx] = use_or

            # Reactants
            list_mols_cord = []
            for i, (smi, mol_type) in enumerate(reactants):
                if mol_type == "identifier":
                    mol_img = draw_identifier(smi)
                elif mol_type == "inorganic":
                    mol_img = draw_inorganic(smi)
                else:
                    mol_img = draw_molecule(smi, calc_mol_size(smi))
                mol_w, mol_h = mol_img.size

                if not line_started:
                    tmp_y = y + random.randint(25, 30)
                    line_started = True
                else:
                    mid_y = (line_min_y + line_max_y) // 2
                    tmp_y = mid_y - mol_h // 2 + random.randint(-3, 3)

                canvas.paste(mol_img, (x, tmp_y))
                bbox = [x, tmp_y, x+mol_w, tmp_y+mol_h]
                content_type = "text" if mol_type == "inorganic" else mol_type
                line_min_y = min(line_min_y, tmp_y)
                line_max_y = max(line_max_y, tmp_y + mol_h)
                grid_pos[line_idx][rxn_idx].append((bbox, content_type))
                list_mols_cord.append({"bbox": bbox, "content": content_type})
                x += mol_w + random.randint(20, 30)
                # "or" 或 "+"
                if i != len(reactants) - 1:
                    mid_y = (line_min_y + line_max_y) // 2
                    if use_or:
                        or_font_size = random.randint(25, 35)
                        draw.text((x, mid_y - or_font_size // 2), "or", fill='black',
                                  font=ImageFont.truetype(ARIAL_FONT_PATH, or_font_size))
                        x += 50
                    else:
                        plus_font_size = random.randint(25, 35)
                        draw.text((x, mid_y - plus_font_size // 2), "+", fill='black',
                                font=ImageFont.truetype(ARIAL_FONT_PATH,
                                                        plus_font_size))
                        x += 50
            list_mols.append(list_mols_cord)

            if rxn_idx == len(line_rxns)-1:
                continue

            # Arrow - 使用当前行的中点纵坐标
            mid_y = (line_min_y + line_max_y) // 2
            if arrow_direc:
                arrow_start = (x, mid_y)
                arrow_len = random.randint(120, 150)
                x += arrow_len
                arrow_end = (x, mid_y)
                is_bidir, fwd_above, no_rxn, bstyle = draw_arrow(draw, arrow_start, arrow_end, color=arrow_color, arrow_type=arrow_type, canvas=canvas)
                bidir_flags.append(fwd_above if is_bidir else None)
                bidir_styles.append(bstyle)
                no_rxn_flags.append(no_rxn)
            else:
                arrow_end = (x, mid_y)
                arrow_len = random.randint(120, 150)
                x += arrow_len
                arrow_start = (x, mid_y)
                is_bidir, fwd_above, no_rxn, bstyle = draw_arrow(draw, arrow_start, arrow_end, color=arrow_color, arrow_type=arrow_type, canvas=canvas)
                bidir_flags.append(fwd_above if is_bidir else None)
                bidir_styles.append(bstyle)
                no_rxn_flags.append(no_rxn)

            # Condition（无反应箭头不画条件）
            if no_rxn:
                list_conds.append([])
                list_cond_above.append([])
                x += random.randint(20, 30)
                continue

            list_conds_cord = []
            cond_above = []
            above_taken = False
            below_taken = False
            for cond_idx, (condition, condition_is_text) in enumerate(conditions):
                if condition_is_text:
                    text_img = draw_cond_img(condition, font_path_list)
                    text_w, text_h = text_img.size
                    text_x = x - arrow_len//2 - text_w//2
                    if len(conditions)==1:
                        is_above = random.choice([True, False])
                    else:
                        is_above = (cond_idx == 0)
                    # 避免与已放置的条件重叠
                    if is_above and above_taken:
                        is_above = False
                    elif not is_above and below_taken:
                        is_above = True
                    if is_above:
                        text_y = arrow_start[1] - text_h - random.randint(*COND_GAP_RANGE)
                        above_taken = True
                    else:
                        text_y = arrow_start[1] + random.randint(*COND_GAP_RANGE)
                        below_taken = True
                    canvas.paste(text_img, (text_x, text_y))
                    list_conds_cord.append({"bbox": [text_x, text_y, text_x+text_w, text_y+text_h], "content": "text"})
                    line_min_y = min(line_min_y, text_y)
                    line_max_y = max(line_max_y, text_y+text_h)
                    cond_above.append(is_above)
                else:
                    mol_img = draw_molecule(condition, calc_mol_size(condition, *COND_MOL_SIZE))
                    mol_w, mol_h = mol_img.size
                    mol_x = x - arrow_len//2 - mol_w//2
                    if mol_h > 100:
                        is_above = False  # 大分子固定放在箭头下方，防止与上一行重叠
                    elif len(conditions)==1:
                        is_above = random.choice([True, False])
                    else:
                        is_above = (cond_idx == 0)
                    # 避免与已放置的条件重叠
                    if is_above and above_taken:
                        is_above = False
                    elif not is_above and below_taken:
                        is_above = True
                    if is_above:
                        mol_y = arrow_start[1] - mol_h - random.randint(*COND_GAP_RANGE)
                        above_taken = True
                    else:
                        mol_y = arrow_start[1] + random.randint(*COND_GAP_RANGE)
                        below_taken = True
                    canvas.paste(mol_img, (mol_x, mol_y))
                    bbox = [mol_x, mol_y, mol_x+mol_w, mol_y+mol_h]
                    list_conds_cord.append({"bbox": bbox, "content": "molecule"})
                    line_min_y = min(line_min_y, mol_y)
                    line_max_y = max(line_max_y, mol_y+mol_h)
                    cond_above.append(is_above)
            x += random.randint(20, 30)
            list_conds.append(list_conds_cord)
            list_cond_above.append(cond_above)

        if arrow_direc == False:
            list_mols = list_mols[::-1]
            list_conds = list_conds[::-1]
            list_cond_above = list_cond_above[::-1]
            bidir_flags = bidir_flags[::-1]
            bidir_styles = bidir_styles[::-1]
            no_rxn_flags = no_rxn_flags[::-1]

        # 确定该行在反转后 head/tail 对应的 JSON 索引
        line_head_or = (line_idx == 0) and head_or
        line_tail_or = (line_idx == len(new_reactions) - 1) and tail_or

        for i in range(len(list_mols)-1):
            if no_rxn_flags[i]:
                json_output.append(None)  # 占位符，无反应不加入 JSON
                continue

            # 准备条件
            if bidir_flags[i] is not None:
                if bidir_styles[i] == 2:
                    fwd_conds = list_conds[i]
                    rev_conds = list_conds[i]
                else:
                    fwd_above = bidir_flags[i]
                    fwd_conds = [c for c, above in zip(list_conds[i], list_cond_above[i]) if above == fwd_above]
                    rev_conds = [c for c, above in zip(list_conds[i], list_cond_above[i]) if above != fwd_above]
            else:
                fwd_conds = list_conds[i]
                rev_conds = list_conds[i]

            if line_head_or and i == 0:
                # "or" 拆分：链头每个反应物单独参与反应
                for mol in list_mols[0]:
                    json_output.append({"reactants": [mol], "conditions": fwd_conds, "products": list_mols[i+1]})
                if bidir_flags[i] is not None:
                    for mol in list_mols[0]:
                        json_output.append({"reactants": list_mols[i+1], "conditions": rev_conds, "products": [mol]})
            elif line_tail_or and i == len(list_mols)-2:
                # "or" 拆分：链尾每个产物单独成一个反应
                for mol in list_mols[-1]:
                    json_output.append({"reactants": list_mols[i], "conditions": fwd_conds, "products": [mol]})
                if bidir_flags[i] is not None:
                    for mol in list_mols[-1]:
                        json_output.append({"reactants": [mol], "conditions": rev_conds, "products": list_mols[i]})
            else:
                if bidir_flags[i] is not None:
                    json_output.append({"reactants": list_mols[i], "conditions": fwd_conds, "products": list_mols[i+1]})
                    json_output.append({"reactants": list_mols[i+1], "conditions": rev_conds, "products": list_mols[i]})
                else:
                    json_output.append({"reactants": list_mols[i], "conditions": list_conds[i], "products": list_mols[i+1]})

        if line_idx != len(new_reactions)-1:
            json_output.append(None)

        x = start_x + random.randint(-30, 50)
        y = line_max_y + random.randint(50, 70)

    # ---- 垂直连接 ----
    for i in range(len(arrow_direc_list)-1):
        if (arrow_direc_list[i] and arrow_direc_list[i+1]) or (not arrow_direc_list[i] and arrow_direc_list[i+1]):
            src_idx = 0
            dst_idx = 0
        else:
            src_idx = grid_len[i]-1
            dst_idx = grid_len[i+1]-1

        src_items = grid_pos[i][src_idx]
        dst_items = grid_pos[i+1][dst_idx]
        has_or_src = grid_or[i][src_idx]
        has_or_dst = grid_or[i+1][dst_idx]

        # --- 计算箭头起点 ---
        if len(src_items) == 1:
            (x1, y1, x2, y2), ct = src_items[0]
            arrow_start = ((x1+x2)//2, y2+random.randint(2, 5))
        else:
            (x11, y11, x12, y12), ct1 = src_items[0]
            (x21, y21, x22, y22), ct2 = src_items[1]
            # x: 两个分子整体水平中点; y: 两者底部平均值
            arrow_start = ((x11+x22)//2, (y12+y22)//2+random.randint(2, 5))

        # --- 计算箭头终点 ---
        if len(dst_items) == 1:
            (px1, py1, px2, py2), pct = dst_items[0]
        else:
            pick = random.randint(0, 1)
            (px1, py1, px2, py2), pct = dst_items[pick]
        arrow_end = ((px1+px2)//2, py1-random.randint(2, 5))

        # 垂直连接箭头：仅作行间连接，不使用双向箭头，不触发无反应
        draw_arrow(draw, arrow_start, arrow_end, color=arrow_color, arrow_type=arrow_type, canvas=canvas, bidir_prob=0, no_rxn_prob=0)

        # --- 构建反应条目 ---
        entries = []
        if has_or_src and has_or_dst and len(src_items) > 1 and len(dst_items) > 1:
            # 源和汇聚都是 "or"：笛卡尔积拆分
            for (sx, sy, sx2, sy2), sct in src_items:
                for (dx, dy, dx2, dy2), dct in dst_items:
                    entries.append({
                        "reactants": [{"bbox": (sx, sy, sx2, sy2), "content": sct}],
                        "conditions": [],
                        "products": [{"bbox": (dx, dy, dx2, dy2), "content": dct}]
                    })
        elif has_or_src and len(src_items) > 1:
            # 仅源端 "or" 拆分：每个反应物各自生成一个垂直反应
            product_entry = [{"bbox": (px1, py1, px2, py2), "content": pct}]
            for (sx, sy, sx2, sy2), sct in src_items:
                entries.append({
                    "reactants": [{"bbox": (sx, sy, sx2, sy2), "content": sct}],
                    "conditions": [],
                    "products": product_entry
                })
        elif has_or_dst and len(dst_items) > 1:
            # 仅汇聚端 "or" 拆分：每个产物各自生成一个垂直反应
            reactant_entry = [{"bbox": bbox, "content": ct} for (bbox, ct) in src_items]
            for (dx, dy, dx2, dy2), dct in dst_items:
                entries.append({
                    "reactants": reactant_entry,
                    "conditions": [],
                    "products": [{"bbox": (dx, dy, dx2, dy2), "content": dct}]
                })
        else:
            # 普通情况：所有源分子一起作为反应物
            reactant_entry = [{"bbox": bbox, "content": ct} for (bbox, ct) in src_items]
            product_entry = [{"bbox": (px1, py1, px2, py2), "content": pct}]
            entries.append({
                "reactants": reactant_entry,
                "conditions": [],
                "products": product_entry
            })
        json_insert(json_output, *entries)

    return json_output


def generate_image_and_json(output_dir, output_prefix, max_retries=5):
    """主函数（带重试机制）"""
    canvas_width = 3000
    canvas_height =3000

    for attempt in range(max_retries):
        canvas = Image.new('RGB', (canvas_width, canvas_height), 'white')

        num_equations = random.randint(5, 15)
        reactions = [generate_reaction() for _ in range(num_equations)]
        arrow_type = random.choice([1, 2])
        layout_json = arrange_reactions(canvas, random.randint(350, 400), random.randint(350, 400), reactions, arrow_type=arrow_type)

        if check_bounds(layout_json, canvas_width, canvas_height):
            break
        print(f'[branch] {output_prefix} bounds check failed, retry {attempt+1}/{max_retries}')

    # 过滤掉 None 占位符（无反应箭头产生的占位）
    layout_json = [r for r in layout_json if r is not None]

    # 保存图像
    img_path = f"{output_dir}/{output_prefix}.png"
    canvas = crop(canvas, layout_json)
    canvas.save(img_path)
    process_label(canvas, layout_json)

    return build_result(img_path, layout_json)


if __name__ == '__main__':
    IMAGE_NUM = 40000
    OUTPUT_DIR = 'stage_1/images/branch'
    PREFIX = 'branch_{}'

    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, 'branch.txt')
    print(f"中间信息输出到: {os.path.abspath(log_path)}", flush=True)
    with open(log_path, 'w', encoding='utf-8') as log_file:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        try:
            sys.stdout = sys.stderr = log_file
            run_parallel_generation(generate_image_and_json, IMAGE_NUM, OUTPUT_DIR, PREFIX)
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr
