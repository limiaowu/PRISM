# =============================================================================
# data/prompts.py
# Qwen3-VL-Seg 风格 question / answer 模板.
#
# Answer 必须包含 bbox JSON 前缀 + [SEG] —— 这是 Stage 2 把 bbox 当结构先验
# 的关键: LM 学预测 bbox, 推理时正则提取并喂给 mask decoder.
# =============================================================================

QUESTION_TEMPLATES = [
    "Please segment {description} in the image.",
    "Can you segment {description}?",
    "Please output a segmentation mask for {description}.",
    "Segment {description} in this image.",
    "Where is {description}? Please segment it.",
]

# {bbox_str} 由 base.py 注入 "[x1, y1, x2, y2]" (整数, 范围 [0, 1000]).
ANSWER_TEMPLATES = [
    '{{"bbox_2d": {bbox_str}}}\n[SEG]',
    'Sure, the bounding box is {bbox_str}. [SEG]',
    'It is at {bbox_str}. [SEG]',
]
