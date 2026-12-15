"""多行反应流程图生成"""
import os
import random
import sys
from PIL import Image, ImageDraw, ImageFont
from draw_utils import (
    font_path_list, ARIAL_FONT_PATH, get_random_smiles, draw_molecule, calc_mol_size,
    draw_arrow, random_condition_text, crop, process_label, check_bounds,
    generate_reaction, build_result, run_parallel_generation, COND_GAP_RANGE,
    draw_identifier, draw_inorganic, OR_PROB
)
from gen_object_detect import draw_cond_img


COND_MOL_SIZE = (75, 250)  # 条件分子的尺寸范围（较小）


def arrange_reactions(canvas, start_x, start_y, reactions, arrow_type=1):
    """布局函数 - 多行布局
\x20\x20\x20\x20
    行内纵坐标对齐逻辑：
        记录行内所有已放置元素（分子/条件文本/条件分子）的最大和最小纵坐标,
        后续元素以 mid_y = (line_min_y + line_max_y) // 2 为轴居中放置。
        箭头和 +/or 连接符也使用 mid_y 作为纵坐标。
    """
    draw = ImageDraw.Draw(canvas)
    json_output = []

    # 判断头尾是否使用 "or"（在 reactions 被按行拆分前计算）
    head_or = len(reactions[0][0]) >= 2 and random.random() < OR_PROB
    tail_or = len(reactions[-1][0]) >= 2 and random.random() < OR_PROB

    new_reactions = []
    i = 0
    while i<len(reactions):
        line_rxn_num = random.randint(2, 3)
        new_reactions.append(reactions[i:i+line_rxn_num])
        i+=line_rxn_num

    x = start_x
    y = start_y
    arrow_color = (0, 0, 0)
    list_mols, list_conds, list_cond_above = [], [], []
    bidir_flags = []  # None=单向, True/False=双向(forward_is_above)
    bidir_styles = []  # 0=非双向, 1=上下两条反向箭头, 2=双平行线两端V形
    no_rxn_flags = []  # 是否为无反应箭头
    arrow_flag = True   # 某行是否以箭头结尾
    # 全局分子组计数器（用于判断 head/tail）
    global_rxn_counter = 0
    total_rxn_groups = sum(len(line) for line in new_reactions)

    for line_idx, line_rxns in enumerate(new_reactions):
        line_min_y = float('inf')   # 行内最小纵坐标（y1）
        line_max_y = float('-inf')  # 行内最大纵坐标（y2）
        line_started = False         # 是否已放置行内首个元素

        for rxn_idx, (reactants, conditions) in enumerate(line_rxns):
            is_head = (global_rxn_counter == 0)
            is_tail = (global_rxn_counter == total_rxn_groups - 1)
            use_or = (is_head and head_or) or (is_tail and tail_or)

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
                    tmp_y = y + random.randint(25, 35)
                    line_started = True
                else:
                    mid_y = (line_min_y + line_max_y) // 2
                    tmp_y = mid_y - mol_h // 2 + random.randint(-3, 3)

                canvas.paste(mol_img, (x, tmp_y))
                bbox = [x, tmp_y, x+mol_w, tmp_y+mol_h]
                content_type = "text" if mol_type == "inorganic" else mol_type
                list_mols_cord.append({"bbox": bbox, "content": content_type})
                line_min_y = min(line_min_y, tmp_y)
                line_max_y = max(line_max_y, tmp_y + mol_h)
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
            global_rxn_counter += 1

            if line_idx == len(new_reactions)-1 and rxn_idx == len(line_rxns)-1:
                continue

            if rxn_idx == len(line_rxns)-1:
                arrow_flag = random.choice([True, False])
            else:
                arrow_flag = True

            # Arrow - 使用当前行的中点纵坐标
            mid_y = (line_min_y + line_max_y) // 2
            if arrow_flag:
                arrow_start = (x, mid_y)
                arrow_len = random.randint(120, 150)
                x += arrow_len
                arrow_end = (x, mid_y)
                is_bidir, fwd_above, no_rxn, bstyle = draw_arrow(draw, arrow_start, arrow_end, color=arrow_color, arrow_type=arrow_type, canvas=canvas)
                bidir_flags.append(fwd_above if is_bidir else None)
                bidir_styles.append(bstyle)
                no_rxn_flags.append(no_rxn)
            else:
                # 换行
                x = start_x + random.randint(-30, 50)
                y = line_max_y + random.randint(40, 60)
                # 重置行内跟踪
                line_min_y = float('inf')
                line_max_y = float('-inf')
                line_started = False
                # 换行箭头：使用上一行最后分子高度的一半作为近似基线
                wrap_arrow_y = y + mol_h // 2
                arrow_start = (x, wrap_arrow_y)
                arrow_len = random.randint(120, 150)
                x += arrow_len
                arrow_end = (x, wrap_arrow_y)
                # 箭头位置作为新子行的初始参考
                line_min_y = wrap_arrow_y
                line_max_y = wrap_arrow_y
                line_started = True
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
                    cond_above.append(is_above)
                    line_min_y = min(line_min_y, text_y)
                    line_max_y = max(line_max_y, text_y + text_h)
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
                    cond_above.append(is_above)
                    line_min_y = min(line_min_y, mol_y)
                    line_max_y = max(line_max_y, mol_y + mol_h)
            x += random.randint(20, 30)
            list_conds.append(list_conds_cord)
            list_cond_above.append(cond_above)

        if arrow_flag == True:
            x = start_x + random.randint(-30, 50)
            y = line_max_y + random.randint(40, 60)

    # JSON 生成
    for i in range(len(list_mols)-1):
        if no_rxn_flags[i]:
            continue  # 无反应箭头：不加入 JSON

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

        if head_or and i == 0:
            # "or" 拆分：头部每个反应物单独参与反应
            for mol in list_mols[0]:
                json_output.append({"reactants": [mol], "conditions": fwd_conds, "products": list_mols[i+1]})
            if bidir_flags[i] is not None:
                for mol in list_mols[0]:
                    json_output.append({"reactants": list_mols[i+1], "conditions": rev_conds, "products": [mol]})
        elif tail_or and i == len(list_mols)-2:
            # "or" 拆分：尾部每个产物单独成一个反应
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

    return json_output


def generate_image_and_json(output_dir, output_prefix, max_retries=5):
    """主函数（带重试机制）"""
    canvas_width = 3000
    canvas_height = 3000

    for attempt in range(max_retries):
        canvas = Image.new('RGB', (canvas_width, canvas_height), 'white')

        num_equations = random.randint(4, 14)
        reactions = [generate_reaction() for _ in range(num_equations)]
        arrow_type = random.choice([1, 2])
        layout_json = arrange_reactions(canvas, random.randint(350, 400), random.randint(350, 400), reactions, arrow_type=arrow_type)

        if check_bounds(layout_json, canvas_width, canvas_height):
            break
        print(f'[multi_line] {output_prefix} bounds check failed, retry {attempt+1}/{max_retries}')

    # 保存图像
    img_path = f"{output_dir}/{output_prefix}.png"
    canvas = crop(canvas, layout_json)
    canvas.save(img_path)
    process_label(canvas, layout_json)

    return build_result(img_path, layout_json)


if __name__ == '__main__':
    IMAGE_NUM = 10000
    OUTPUT_DIR = 'stage_1/images/multi_line'
    PREFIX = 'multi_line_{}'

    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, 'multi_line.txt')
    print(f"中间信息输出到: {os.path.abspath(log_path)}", flush=True)
    with open(log_path, 'w', encoding='utf-8') as log_file:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        try:
            sys.stdout = sys.stderr = log_file
            run_parallel_generation(generate_image_and_json, IMAGE_NUM, OUTPUT_DIR, PREFIX)
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr
