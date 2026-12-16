"""RGB observation order and PNG wire format."""

import base64
from io import BytesIO

import numpy as np
from PIL import Image

CAMERAS = ("front", "left_wrist", "right_wrist")


def png(image):
    buf = BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def decode(block):
    header, data = block["image"].split(",", 1)
    if header != "data:image/png;base64":
        raise ValueError("Expected RGB PNG")
    with Image.open(BytesIO(base64.b64decode(data, validate=True)), formats=["PNG"]) as im:
        if im.size != (640, 480):
            raise ValueError("Expected 640x480 HEI frame")
        return np.asarray(im.convert("RGB"))
