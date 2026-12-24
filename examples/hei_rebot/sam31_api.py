"""Loopback SAM 3.1 detection service. Accept RGB pixels, never file paths or URLs."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Literal

import cv2
from pydantic import Field

from .ari.schemas import Args
from .carton import Sam31Segmenter, add_sam31_arguments
from .perception.camera import decode
from .perception.client import MAX_OBJECT_REGIONS


class Query(Args):
    model: Literal["SAM 3.1"]
    image: str
    prompt: str = Field(min_length=1, max_length=240, pattern=r"\S")


class ObjectQuery(Query):
    limit: int = Field(default=3, ge=1, le=MAX_OBJECT_REGIONS)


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


def infer_objects(engine, payload):
    query = ObjectQuery.model_validate(payload)
    frame = decode({"image": query.image})
    outlines = engine.objects(frame, query.prompt, limit=query.limit)
    return dict(prompt=query.prompt, outlines=outlines)


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, data):
        content = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self):
        predict = {"/v1/segment": infer, "/v1/objects": infer_objects}.get(self.path)
        if predict is None:
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 2 * 1024 * 1024:
                return self.send_error(413)
            result = predict(self.server.engine, json.loads(self.rfile.read(size)))
        except (ValueError, OSError):
            return self.send_json(400, dict(error="Expected HEI PNG and a nonempty prompt"))
        except RuntimeError:
            self.send_json(500, dict(error="Vision inference failed"))
            raise
        self.send_json(200, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5598)
    add_sam31_arguments(parser)
    parser.add_argument("--warmup", action="store_true", help="Run SAM 3.1 before reporting ready")
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.engine = Sam31Segmenter(args.sam31_weights, args.device)
        if args.warmup:
            server.engine.warmup()
        print(f"SAM 3.1 direct text, weights={args.sam31_weights.resolve()} device={server.engine.device}", flush=True)
        print(f"SAM 3.1 ready on http://127.0.0.1:{args.port}/v1/segment and /v1/objects", flush=True)
        server.serve_forever()
