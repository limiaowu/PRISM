from typing import Optional, Tuple

from PIL import Image, ImageOps

_ORIENTATION_TAG = 0x0112
_SWAP_ORIENTATIONS = frozenset({5, 6, 7, 8})


def load_image(path: str, mode: Optional[str] = "RGB") -> Image.Image:
    """Apply EXIF orientation before aligning pixels with annotations."""
    img = ImageOps.exif_transpose(Image.open(path))
    if mode is not None:
        img = img.convert(mode)
    return img


def exif_size(path: str) -> Tuple[int, int]:
    """Read display dimensions without decoding the full image."""
    with Image.open(path) as img:
        w, h = img.size
        orientation = img.getexif().get(_ORIENTATION_TAG)
    if orientation in _SWAP_ORIENTATIONS:
        return h, w
    return w, h
