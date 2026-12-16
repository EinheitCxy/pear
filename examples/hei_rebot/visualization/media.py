import base64
from io import BytesIO


def encode(image):
    buf = BytesIO()
    image.save(buf, "WEBP", quality=86)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()
