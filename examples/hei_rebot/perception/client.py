import json
from urllib.error import URLError
from urllib.request import Request, urlopen

from .camera import png


class SegmentClient:
    def __init__(self, port=5598):
        self.endpoint = f"http://127.0.0.1:{port}/v1/segment"

    def __call__(self, frame, prompt):
        data = json.dumps(dict(image=png(frame), prompt=prompt)).encode()
        req = Request(self.endpoint, data, {"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=90) as response:
                result = json.load(response)
        except (URLError, TimeoutError) as exc:
            raise ValueError(f"FastSAM-x request failed: {exc}") from exc
        if result.get("prompt") != prompt or not isinstance(result.get("outline"), list):
            raise ValueError("Bad FastSAM-x response")
        return result
