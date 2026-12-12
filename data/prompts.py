"""Phrase and sentence instructions with normalized 0-1000 box answers."""

QUESTION_TEMPLATES = [
    "Please segment {description} in the image.",
    "Can you segment {description}?",
    "Can you segment {description} in this image?",
    "Please segment {description} in this image.",
    "Please output a segmentation mask for {description}.",
    "Segment {description} in this image.",
    "Where is {description}? Please segment it.",
    "What is {description} in this image? Please respond with a segmentation mask.",
    "What is {description} in this image? Please output the segmentation mask.",
    "Please find {description} and output its segmentation mask.",
]

SENTENCE_TEMPLATES = [
    "{description} Please respond with a segmentation mask.",
    "{description} Please output the segmentation mask.",
    "{description} Please segment it and output the mask.",
    "{description} Answer by segmenting the corresponding region.",
    "{description} Respond with a segmentation mask of the target.",
]

ANSWER_TEMPLATES = [
    '{{"bbox_2d": {bbox_str}}}\n[SEG]',
    'Sure, the bounding box is {bbox_str}. [SEG]',
    'It is at {bbox_str}. [SEG]',
]
