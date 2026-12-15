import json
import os
import pandas as pd
import random
import cv2
from PIL import Image, ImageDraw, ImageFont
from concurrent.futures import ProcessPoolExecutor, as_completed
from utils import generate_indigo_image
import numpy as np
import ast

DATA_UTILS_DIR = os.path.dirname(os.path.abspath(__file__))
PT_SYNTHESIS_DIR = os.path.dirname(DATA_UTILS_DIR)
RAW_DATA_DIR = os.path.join(DATA_UTILS_DIR, 'raw_data')
STAGE0_DIR = os.path.join(PT_SYNTHESIS_DIR, 'stage_0')
STAGE0_IMAGE_DIR = os.path.join(STAGE0_DIR, 'images')

RANDOM_MOL_NUM = 10
SMILES_LEN_RANGE = (0, 100)
MOL_SIZE_RANGE = (120, 220)   # (120, 480)
MOL_SIZE_DEV = 20
MEAN_MOL_MARGIN = 0
RANDOM_CANVAS_MARGIN_W = (5, 50)
RANDOM_CANVAS_MARGIN_H = (5, 50)

prompt = """The image contains multiple molecule objects and text block objects. Please output the bounding box coordinates and content of all objects in the following JSON format:
[
    {"bbox": [x1, y1, x2, y2], "content": "molecule"},
    {"bbox": [x1, y1, x2, y2], "content": "text"},
    {"bbox": [x1, y1, x2, y2], "content": "molecule"}
]
The bounding box coordinates are represented as [x1, y1, x2, y2], where (x1, y1) is the top-left corner, and (x2, y2) is the bottom-right corner of the bounding box.
- If an object represents a molecule, the "content" field should be filled with the placeholder string "molecule".\x20\x20
- If an object represents a text block, the "content" field should be filled with the placeholder string "text".
The objects in the JSON should be organized in the order they appear in the image, from left to right and top to bottom.
Directly output the JSON and the JSON should be enclosed within <answer> </answer> tag, i.e., <answer> JSON </answer>."""

def get_fonts(font_dir):
    fonts = []
    for root, dirs, files in os.walk(font_dir):
        dirs.sort()
        for file in sorted(files):
            if file.endswith('.ttf') or file.endswith('.ttc'):
                fonts.append(os.path.join(root, file))

    return fonts


def split_text_into_lines(text):
    words = text.split(' ')
    num_words = len(words)

    lines = []
    start = 0
    while start < num_words:
        words_this_line = random.randint(3, 4)
        line = ' '.join(words[start:start + words_this_line])
        lines.append(line)
        start += words_this_line

    return lines


def draw_cond_img(text, font_path_list):
    text = split_text_into_lines(text)

    font_list = []
    width_list, height_list, line_spacing_list = [], [], []
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    for idx, line in enumerate(text):
        font_path = random.choice(font_path_list)
        font_size = random.randint(9, 12)  # (9, 14)
        font = ImageFont.truetype(font_path, font_size)
        font_list.append(font)
        bbox = draw.textbbox((0, 0), line, font=font)
        width_list.append(bbox[2]-bbox[0])
        height_list.append(bbox[3]-bbox[1])
        if idx != len(text):
            line_spacing = random.randint(1, 5)   # (1, 10)
            line_spacing_list.append(line_spacing)

    padding = 5
    image_width = max(width_list) + 2*padding
    image_height = sum(height_list) + sum(line_spacing_list) + 2*padding
    image = Image.new("RGB", (image_width, image_height), (255, 255, 255))
    draw = ImageDraw.Draw(image)

    y = padding
    align = random.choice(['left', 'center', 'right'])
    text_color = (0, 0, 0) # random.choice([(0, 0, 0), (0, 0, 255), (255, 0, 0), (0, 255, 0)])
    for idx, line in enumerate(text):
        width, height = width_list[idx], height_list[idx]
        if align == 'center':
            x = (image.width - width) / 2
        elif align == 'right':
            x = image.width - width - padding
        else:
            x = padding

        # text_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        draw.text((x, y), line, font=font_list[idx], fill=text_color)
        y += (height + line_spacing_list[idx])

    return image


def is_overlapping(pos1, pos2):
    x1_1, y1_1, x2_1, y2_1 = pos1
    x1_2, y1_2, x2_2, y2_2 = pos2
    return not (x2_1 + MEAN_MOL_MARGIN < x1_2 or
                x2_2 + MEAN_MOL_MARGIN < x1_1 or
                y2_1 + MEAN_MOL_MARGIN < y1_2 or
                y2_2 + MEAN_MOL_MARGIN < y1_1)


def adjust_positions(positions, max_iterations=10000):
    ajust_order = list(range(len(positions)))
    random.shuffle(ajust_order)
    for _ in range(max_iterations):
        has_overlap = False
        for i in range(len(ajust_order)):
            for j in range(i + 1, len(ajust_order)):
                if is_overlapping(positions[ajust_order[i]], positions[ajust_order[j]]):
                    has_overlap = True
                    x1_i, y1_i, x2_i, y2_i = positions[ajust_order[i]]
                    x1_j, y1_j, x2_j, y2_j = positions[ajust_order[j]]
                    dx = (x1_j + x2_j - x1_i - x2_i) / 2 / 8
                    dy = (y1_j + y2_j - y1_i - y2_i) / 2 / 8
                    positions[ajust_order[i]] = (x1_i - dx, y1_i - dy, x2_i - dx, y2_i - dy)
                    positions[ajust_order[j]] = (x1_j + dx, y1_j + dy, x2_j + dx, y2_j + dy)
        if not has_overlap:
            break
    positions = [(int(pos[0]), int(pos[1]), int(pos[2]), int(pos[3])) for pos in positions]
    return positions


def place_obj(image_list):
    positions = []
    for img in image_list:
        img_width, img_height = img.size
        x1 = random.randint(0, 200)
        y1 = random.randint(0, 200)
        x2 = x1 + img_width
        y2 = y1 + img_height
        positions.append((x1, y1, x2, y2))

    positions = adjust_positions(positions)

    min_x = min(x1 for x1, y1, x2, y2 in positions)
    min_y = min(y1 for x1, y1, x2, y2 in positions)
    max_x = max(x2 for x1, y1, x2, y2 in positions)
    max_y = max(y2 for x1, y1, x2, y2 in positions)

    margin_w = random.randint(*RANDOM_CANVAS_MARGIN_W)
    margin_h = random.randint(*RANDOM_CANVAS_MARGIN_H)
    canvas_width = max_x - min_x + margin_w * 2
    canvas_height = max_y - min_y + margin_h * 2
    adjusted_positions = [[x1 - min_x + margin_w, y1 - min_y + margin_h, x2 - min_x + margin_w, y2 - min_y + margin_h]
                          for x1, y1, x2, y2 in positions]

    canvas = Image.new("RGB", (canvas_width, canvas_height), (255, 255, 255))
    for img, (x1, y1, x2, y2) in zip(image_list, adjusted_positions):
        canvas.paste(img, (x1, y1))

    return adjusted_positions, canvas


def sample_mol_size(smiles):
    sample_mean = min(len(smiles)-SMILES_LEN_RANGE[0], SMILES_LEN_RANGE[1]-SMILES_LEN_RANGE[0])
    sample_mean /= (SMILES_LEN_RANGE[1]-SMILES_LEN_RANGE[0])

    sample_mean = (MOL_SIZE_RANGE[1] - MOL_SIZE_RANGE[0]) * sample_mean + MOL_SIZE_RANGE[0]
    sample_mean = int(sample_mean)
    ### sample = np.random.normal(sample_mean, MOL_SIZE_DEV)
    ### sample = np.clip(sample, sample_mean-2*MOL_SIZE_DEV, sample_mean+2*MOL_SIZE_DEV)
    sample = random.randint(sample_mean-2*MOL_SIZE_DEV, sample_mean+2*MOL_SIZE_DEV)

    return int(sample)


def gen_qa(canvas_width, canvas_height, smiles_list, smiles_pos_list, cond_list, cond_pos_list, file_name):
    quant = 999
    smiles_pos_list = [[round(quant*pos_item[0]/canvas_width),
                        round(quant*pos_item[1]/canvas_height),
                        round(quant*pos_item[2]/canvas_width),
                        round(quant*pos_item[3]/canvas_height),] for pos_item in smiles_pos_list]
    cond_pos_list = [[round(quant*pos_item[0]/canvas_width),
                      round(quant*pos_item[1]/canvas_height),
                      round(quant*pos_item[2]/canvas_width),
                      round(quant*pos_item[3]/canvas_height),] for pos_item in cond_pos_list]


    combined = list(zip(smiles_pos_list, smiles_list))
    sorted_combined = sorted(combined, key=lambda item: (item[0][1], item[0][0]))
    smiles_pos_list, smiles_list = zip(*sorted_combined)
    smiles_pos_list, smiles_list = list(smiles_pos_list), list(smiles_list)

    combined = list(zip(cond_pos_list, cond_list))
    sorted_combined = sorted(combined, key=lambda item: (item[0][1], item[0][0]))
    cond_pos_list, cond_list = zip(*sorted_combined)
    cond_pos_list, cond_list = list(cond_pos_list), list(cond_list)

    smiles_pos_list = [(item, 'molecule') for item in smiles_pos_list]
    cond_pos_list = [(item, 'text') for item in cond_pos_list]
    obj_pos_list = sorted(smiles_pos_list+cond_pos_list, key=lambda item: (item[0][1], item[0][0]))
    obj_pos_list = [{"bbox": list(item[0]), "content": item[1]} for item in obj_pos_list]

    qwen2vl_template = {
        "messages": [
                {
                    "content": f"<image>\n {prompt}",
                    "role": "user"
                },
                {
                    "content": '<answer> ' + json.dumps(obj_pos_list) + ' </answer>',
                    "role": "assistant"
                },
                ],
                "images": [
                    os.path.join(STAGE0_IMAGE_DIR, file_name),
                ]
            }

    return qwen2vl_template


def compose_img(img_batch, cond_batch, data_id):

    image_list, smiles_list = [], []
    for i in img_batch:
        smiles = pubchem_df.iloc[i]['SMILES']
        if '.' in smiles:
            smiles = smiles.split('.')
            smiles = max(smiles, key=len)
        image_width = sample_mol_size(smiles)

        max_iterations = 100
        while True:
            while max_iterations > 0:
                image, smiles, graph, success = generate_indigo_image(
                    smiles, mol_augment=True, default_option=False,
                    shuffle_nodes=False, pseudo_coords=False, include_condensed=True,
                    image_width=image_width)
                if success:
                    break
                max_iterations -= 1
            if success:
                break
            max_iterations = 100
            smiles = pubchem_df.iloc[random.randint(0, pubchem_df.shape[0]-1)]['SMILES']
            if '.' in smiles:
                smiles = smiles.split('.')
                smiles = max(smiles, key=len)
            image_width = sample_mol_size(smiles)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
        image_list.append(image)
        smiles_list.append(smiles)


    cond_img_list, cond_list = [], []
    for i in cond_batch:
        condition = condition_list[i]
        cond_img = draw_cond_img(condition, font_path_list)
        cond_img_list.append(cond_img)
        cond_list.append(condition)

    position_list, canvas = place_obj(image_list + cond_img_list)
    smiles_pos_list = position_list[:len(image_list)]
    cond_pos_list = position_list[len(image_list):]

    img_path = os.path.join(STAGE0_IMAGE_DIR, IMAGE_NAME.format(data_id))
    canvas.save(img_path)
    qa_pair = gen_qa(canvas.size[0], canvas.size[1], smiles_list, smiles_pos_list, cond_list, cond_pos_list, IMAGE_NAME.format(data_id))

    # print([{'reactants': position_list}])
    # print(qa_pair['messages'][1]['content'])
    # print(sum([len(msg['role']+msg['content']) for msg in qa_pair['messages']]))
    # print("{} finished!".format(data_id))
    return qa_pair


if __name__ == '__main__':
    IMAGE_NAME = 'mol_text_compose_{}.png'
    random.seed(42)
    os.makedirs(STAGE0_IMAGE_DIR, exist_ok=True)

    compose_num = 1
    base_data_id = 0
    qwen2vl_qa_json = [None]*compose_num*100000
    while compose_num > 0:
        font_dir = os.path.join(RAW_DATA_DIR, 'ttf-ms-win10-1')
        font_path_list = get_fonts(font_dir)

        condition_list = []
        batch_condition_ids = []
        with open(os.path.join(RAW_DATA_DIR, 'conditions.txt'), 'r') as file:
            for line in file:
                condition = ast.literal_eval(line.strip())
                condition = ' '.join(condition)
                condition_list.append(condition)
        condition_list = condition_list*3
        condition_choice_list = list(range(len(condition_list)))
        random.shuffle(condition_choice_list)


        pubchem_df = pd.read_csv(os.path.join(RAW_DATA_DIR, 'pubchem', 'train_1m.csv'))
        data_len = pubchem_df.shape[0]
        mol_choice_list = list(range(data_len))
        random.shuffle(mol_choice_list)
        batch_img_ids = []
        mol_start_pos, condition_start_pos = 0, 0
        while mol_start_pos < data_len:
            max_mol_choose_num = data_len - mol_start_pos
            mol_num = min(max_mol_choose_num, random.randint(1, RANDOM_MOL_NUM))
            batch_img_ids.append(mol_choice_list[mol_start_pos: mol_start_pos+mol_num])
            mol_start_pos += mol_num

            max_cond_choose_num = len(condition_list) - condition_start_pos
            condition_num = min(max_cond_choose_num, random.randint(1, mol_num))
            batch_condition_ids.append(condition_choice_list[condition_start_pos: condition_start_pos+condition_num])
            condition_start_pos += condition_num


        batch_img_ids = batch_img_ids[:50000]
        batch_condition_ids = batch_condition_ids[:50000]
        with ProcessPoolExecutor(max_workers=100) as executor:
            futures = [executor.submit(compose_img, img_batch, cond_batch, base_data_id+idx) for idx, (img_batch, cond_batch)
                    in enumerate(zip(batch_img_ids, batch_condition_ids))]

            for idx, future in enumerate(as_completed(futures)):
                result = future.result()
                qwen2vl_qa_json[base_data_id+idx] = result
            # print(f"Result: {result}")

        compose_num -= 1
        base_data_id += len(futures)


    not_none_cnt = 0
    for i in qwen2vl_qa_json:
        if i is not None:
            not_none_cnt += 1

    ########## save ##############
    qwen2vl_qa_json = qwen2vl_qa_json[:base_data_id]
    with open(os.path.join(STAGE0_DIR, 'stage_0_mol_text_compose.json'), 'w', encoding='utf-8') as json_file:
        json.dump(qwen2vl_qa_json, json_file, ensure_ascii=False, indent=4)

    ######### output statistic ##########
    print("not_none_cnt: ", not_none_cnt)
    print("image_num: ", base_data_id)
    print("qa_pair_num: ", len(qwen2vl_qa_json))
