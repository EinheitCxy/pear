"""RGB observation order and PNG wire format."""

import base64
from io import BytesIO

import numpy as np
from PIL import Image, ImageChops

CAMERAS = ("front", "left_wrist", "right_wrist")


def png(image, *, compress_level=6):
    buf = BytesIO()
    Image.fromarray(image).save(buf, format="PNG", compress_level=compress_level)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _open_png(url):
    header, data = url.split(",", 1)
    if header != "data:image/png;base64":
        raise ValueError("Expected RGB PNG")
    return Image.open(BytesIO(base64.b64decode(data, validate=True)), formats=["PNG"])


def repeated_rgb(reference, current):
    """Allow up to two RGB levels per channel on at most one pixel in 500 per view."""
    if reference == current:
        return True
    with _open_png(reference) as a, _open_png(current) as b:
        if a.size != b.size:
            return False
        diff = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
        if any(peak > 2 for _, peak in diff.getextrema()):
            return False
        changed = np.count_nonzero(np.asarray(diff).any(axis=2))
        return changed * 500 <= a.width * a.height


def decode(block):
    with _open_png(block["image"]) as im:
        if im.size != (640, 480):
            raise ValueError("Expected 640x480 HEI frame")
        return np.asarray(im.convert("RGB"))
