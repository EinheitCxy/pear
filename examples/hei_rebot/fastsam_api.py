"""Loopback FastSAM-x text prompt service. Accept RGB pixels, never file paths or URLs."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
from pydantic import Field

from .ari.schemas import Args
from .carton import WEIGHTS, CartonSegmenter
from .perception.camera import decode


class Query(Args):
    image: str
    prompt: str = Field(min_length=1, max_length=240, pattern=r"\S")


def infer(engine, payload):
    query = Query.model_validate(payload)
    frame = decode({"image": query.image})
    _, masks, _ = engine.segment(frame, prompt=query.prompt)
    outline = []
    if len(masks):
        paths, _ = cv2.findContours(masks[0].astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if paths:
            outline = cv2.approxPolyDP(max(paths, key=cv2.contourArea), 1.25, True)[:, 0].tolist()
    return dict(prompt=query.prompt, outline=outline)


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, data):
        content = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self):
        if self.path != "/v1/segment":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 2 * 1024 * 1024:
                return self.send_error(413)
            result = infer(self.server.engine, json.loads(self.rfile.read(size)))
        except (ValueError, OSError):
            return self.send_json(400, dict(error="Expected HEI PNG and a nonempty prompt"))
        except RuntimeError:
            self.send_json(500, dict(error="FastSAM inference failed"))
            raise
        self.send_json(200, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5598)
    parser.add_argument("--weights", default=WEIGHTS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.engine = CartonSegmenter(args.weights, args.device)
        print(f"FastSAM-x ready on http://127.0.0.1:{args.port}/v1/segment", flush=True)
        server.serve_forever()
