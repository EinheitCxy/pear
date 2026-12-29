"""Local request/reply link. Only the isolated ROS process owns a Nav2 action client."""

import base64
import json
import os
import select
import shutil
import subprocess
import time
from pathlib import Path
from uuid import uuid4


def _exchange(writer, reader, data, deadline):
    """One outstanding message. Bound both a full input pipe and a truncated reply."""
    pending = memoryview(data)
    reply = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Nav2 timed out. Inspect nav2.log")
        if pending:
            if select.select([], [writer], [], remaining)[1]:
                pending = pending[os.write(writer, pending) :]
        elif select.select([reader], [], [], remaining)[0]:
            chunk = os.read(reader, 65536)
            if not chunk:
                raise ConnectionError("Nav2 exited. Inspect nav2.log")
            reply.extend(chunk)
            if reply.endswith(b"\n"):
                try:
                    response = json.loads(reply)
                    # Match native.py's allow_nan=False, including overflow such as 1e400.
                    json.dumps(response, allow_nan=False)
                    if not isinstance(response, dict):
                        raise ValueError("Expected a reply object")
                    if response.get("reason") is not None and not isinstance(response["reason"], str):
                        raise ValueError("Non-text reason")
                    if any(type(response[k]) is not int for k in ("ros_status", "error_code") if k in response):
                        raise ValueError("Non-integer result code")
                except (ValueError, RecursionError) as exc:
                    raise ConnectionError("Invalid Nav2 reply. Inspect nav2.log") from exc
                return response


class Nav2:
    def __init__(self, grid, out):
        here = Path(__file__).resolve().parent
        uv = shutil.which("uv")
        if not uv:
            raise FileNotFoundError("HEI Nav2 needs uv on PATH")
        self.name = f"pear-nav2-{uuid4().hex}"
        command = [
            "docker",
            "run",
            "--name",
            self.name,
            "--rm",
            "--init",
            "-i",
            "--network",
            "none",
            "--pull",
            "never",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--env",
            "HOME=/tmp",
            "-v",
            f"{here}:/pear:ro",
            "-v",
            f"{uv}:/usr/local/bin/uv:ro",
            "pear-hei-nav2:1.5.4",
            "bash",
            "-c",
            "source /opt/ros/lyrical/setup.bash && exec uv run --no-project --offline /usr/bin/python3 -u /pear/native.py",
        ]
        # Send a frozen trinary snapshot. No host map, episode directory or device mount.
        self.init = dict(grid.summary(), pixels=base64.b64encode(grid.pixels()).decode())
        with (out / "nav2.log").open("wb") as log:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
        try:
            self.writer = self.process.stdin.fileno()
            self.reader = self.process.stdout.fileno()
            os.set_blocking(self.writer, False)
        except BaseException:
            self.close()
            raise

    def exchange(self, msg):
        initial = self.init is not None
        if self.init:
            msg["map"] = self.init
            self.init = None
        start = time.monotonic()
        data = json.dumps(msg, allow_nan=False).encode() + b"\n"
        response = _exchange(self.writer, self.reader, data, start + (150 if initial else 2))
        response["wall_ms"] = round(1000 * (time.monotonic() - start), 2)
        return response

    def close(self):
        self.process.stdin.close()
        try:
            # The CLI also waits for the daemon to unmount and remove the
            # container. This deadline is independent of motion I/O and leases.
            self.process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            # The Docker CLI can forward SIGTERM without exiting when the ROS
            # process is still initialising. Stop only our uniquely named container.
            try:
                subprocess.run(
                    ["docker", "stop", "--time", "2", self.name], stdout=subprocess.DEVNULL, check=False, timeout=60
                )
            finally:
                if self.process.poll() is None:
                    self.process.kill()
                self.process.wait()
        self.process.stdout.close()
