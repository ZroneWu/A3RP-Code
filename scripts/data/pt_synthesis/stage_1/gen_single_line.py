"""单行反应流程图生成"""
import os
import random
import sys
from PIL import Image, ImageDraw, ImageFont
from draw_utils import (
    font_path_list, ARIAL_FONT_PATH, get_random_smiles, draw_molecule, calc_mol_size,
    draw_arrow, random_condition_text, crop, process_label, check_bounds,
    generate_reaction, build_result, run_parallel_generation,
    draw_identifier, draw_inorganic, OR_PROB
)
from gen_object_detect import draw_cond_img


COND_MOL_SIZE = (75, 200)  # 条件分子的尺寸范围（较小）


def arrange_reactions(canvas, start_x, start_y, reactions, arrow_type=1):
    """布局函数 - 单行布局
\x20\x20\x20\x20
    头尾判断：
        Head = reactions[0] 的分子组（链式反应的起始反应物，不作为任何反应的产物）
        Tail = reactions[-1] 的分子组（链式反应的最终产物，不作为任何反应的反应物）
    """
    draw = ImageDraw.Draw(canvas)
    json_output = []

    x = start_x
    y = start_y
    arrow_color = (0, 0, 0)
    list_mols, list_conds, list_cond_above = [], [], []
    bidir_flags = []    # None=单向, True/False=双向(forward_is_above)
    bidir_styles = []   # 0=非双向, 1=bidir1, 2=bidir2
    no_rxn_flags = []

    # 判断头尾是否使用 "or" 连接（仅当头/尾有 ≥2 个分子时）
    head_or = len(reactions[0][0]) >= 2 and random.random() < OR_PROB
    tail_or = len(reactions[-1][0]) >= 2 and random.random() < OR_PROB

    for rxn_idx, (reactants, conditions) in enumerate(reactions):
        is_head = (rxn_idx == 0)
        is_tail = (rxn_idx == len(reactions) - 1)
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
            tmp_y = y+random.randint(5, 10)
            canvas.paste(mol_img, (x, tmp_y))
            bbox = [x, tmp_y, x+mol_w, tmp_y+mol_h]
            content_type = "text" if mol_type == "inorganic" else mol_type
            list_mols_cord.append({"bbox": bbox, "content": content_type})
            x += mol_w + random.randint(20, 30)
            # "or" 或 "+"
            if i != len(reactants) - 1:
                if use_or:
                    or_font_size = random.randint(25, 35)
                    draw.text((x, y + mol_h // 2 - or_font_size // 2), "or", fill='black',
                              font=ImageFont.truetype(ARIAL_FONT_PATH, or_font_size))
                    x += 50
                else:
                    draw.text((x, y + mol_h // 2 - 20), "+", fill='black',
font=ImageFont.truetype(ARIAL_FONT_PATH,
                                                      random.randint(25, 35)))
                    x += 50
        list_mols.append(list_mols_cord)

        if rxn_idx == len(reactions)-1:
            continue

        # Arrow
        arrow_start = (x, y + mol_h // 2)
        arrow_len = random.randint(120, 150)
        x += arrow_len
        arrow_end = (x, y + mol_h // 2)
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
        cond_above_flags = []
        for cond_idx, (condition, condition_is_text) in enumerate(conditions):
            if len(conditions) == 1:
                is_above = random.choice([True, False])
            else:
                is_above = (cond_idx == 0)

            if condition_is_text:
                text_img = draw_cond_img(condition, font_path_list)
                text_w, text_h = text_img.size
                text_x = x - arrow_len//2 - text_w//2
                if is_above:
                    text_y = arrow_start[1] - text_h - random.randint(8, 12)
                else:
                    text_y = arrow_start[1] + random.randint(8, 12)
                canvas.paste(text_img, (text_x, text_y))
                list_conds_cord.append({"bbox": [text_x, text_y, text_x+text_w, text_y+text_h], "content": "text"})
            else:
                mol_img = draw_molecule(condition, calc_mol_size(condition, *COND_MOL_SIZE))
                mol_w, mol_h = mol_img.size
                mol_x = x - arrow_len//2 - mol_w//2
                if is_above:
                    mol_y = arrow_start[1] - mol_h - random.randint(8, 12)
                else:
                    mol_y = arrow_start[1] + random.randint(8, 12)
                canvas.paste(mol_img, (mol_x, mol_y))
                bbox = [mol_x, mol_y, mol_x+mol_w, mol_y+mol_h]
                list_conds_cord.append({"bbox": bbox, "content": "molecule"})
            cond_above_flags.append(is_above)
        x += random.randint(20, 30)
        list_conds.append(list_conds_cord)
        list_cond_above.append(cond_above_flags)

    # JSON 生成
    for i in range(len(list_mols)-1):
        if no_rxn_flags[i]:
            continue

        # 准备正逆反应条件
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
            for mol in list_mols[0]:
                json_output.append({"reactants": [mol], "conditions": fwd_conds, "products": list_mols[i+1]})
            if bidir_flags[i] is not None:
                for mol in list_mols[0]:
                    json_output.append({"reactants": list_mols[i+1], "conditions": rev_conds, "products": [mol]})
        elif tail_or and i == len(list_mols)-2:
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
    canvas_width = 4000
    canvas_height = 2500

    for attempt in range(max_retries):
        canvas = Image.new('RGB', (canvas_width, canvas_height), 'white')

        num_equations = random.randint(2, 4)
        reactions = [generate_reaction() for _ in range(num_equations)]
        arrow_type = random.choice([1, 2])
        layout_json = arrange_reactions(canvas, 350, 350, reactions, arrow_type=arrow_type)

        if check_bounds(layout_json, canvas_width, canvas_height):
            break
        print(f'[single_line] {output_prefix} bounds check failed, retry {attempt+1}/{max_retries}')

    # 保存图像
    img_path = f"{output_dir}/{output_prefix}.png"
    canvas = crop(canvas, layout_json)
    canvas.save(img_path)
    process_label(canvas, layout_json)

    return build_result(img_path, layout_json)


if __name__ == '__main__':
    IMAGE_NUM = 10000
    OUTPUT_DIR = 'stage_1/images/single_line'
    PREFIX = 'single_line_{}'

    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, 'single_line.txt')
    print(f"中间信息输出到: {os.path.abspath(log_path)}", flush=True)
    with open(log_path, 'w', encoding='utf-8') as log_file:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        try:
            sys.stdout = sys.stderr = log_file
            run_parallel_generation(generate_image_and_json, IMAGE_NUM, OUTPUT_DIR, PREFIX)
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr
