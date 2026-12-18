import base64
import json
import unittest
from io import BytesIO

from PIL import Image

from examples.so_arm.serve_qwen_mtp import prepare_request


def camera(value):
    buf = BytesIO()
    Image.new("RGB", (2, 2), (value, 0, 0)).save(buf, "PNG")
    return {"type": "image", "image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}


class CameraRequestTest(unittest.TestCase):
    def setUp(self):
        self.blocks = []
        for i, label in enumerate(("Previous global", "Previous wrist", "Current global", "Current wrist")):
            self.blocks.extend([{"type": "text", "text": label}, camera(i)])
        self.body = {
            "messages": [{"role": "system", "content": "Assess"}, {"role": "user", "content": self.blocks}],
            "response_schema": {"type": "object"},
            "max_tokens": 96,
        }

    def test_previous_and_current_pairs_keep_order(self):
        chat, images, schema, limit = prepare_request(self.body)
        self.assertEqual([im.getpixel((0, 0))[0] for im in images], list(range(4)))
        self.assertEqual(chat[1]["content"][::2], self.blocks[::2])
        self.assertEqual(chat[1]["content"][1::2], [{"type": "image"}] * 4)
        self.assertIn(json.dumps(schema), chat[0]["content"])
        self.assertEqual(self.body["messages"][0]["content"], "Assess")
        self.assertEqual(limit, 96)

    def test_invalid_camera_inputs(self):
        for blocks in ([], [camera(0)] * 5, [{"type": "image", "image": "file:///tmp/frame.png"}]):
            self.blocks[:] = blocks
            with self.assertRaises(ValueError):
                prepare_request(self.body)
