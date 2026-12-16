"""Local HEI ReBot Lift experience. Publish only after reviewing the inbox note."""

import argparse
import re
from pathlib import Path

import yaml
from rpent.memory import MemoryManager

MAX_BYTES = 16 * 1024


def _tag(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value):
        raise ValueError("Expected a 1–64 character run tag using letters, digits, _ or -")
    return value


def _path(path: Path) -> Path:
    if ".." in path.parts or path.resolve() != path.absolute():
        raise ValueError(f"Memory paths cannot traverse parents or symlinks: {path}")
    if path.exists() and not path.is_dir() and (not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError(f"Expected a regular unlinked memory file: {path}")
    return path


def _header(tag: str) -> str:
    metadata = dict(
        id=f"hei_{tag}",
        scope="global",
        kind="strategy",
        title=f"HEI ReBot Lift episode {tag}",
        applies_when="Recheck arm side and coordinates against the current observation.",
        confidence="single-shot",
        evidence={"cells": [tag], "attempts": 1},
    )
    return "---\n" + yaml.safe_dump(metadata, sort_keys=False) + "---\n"


def _load(path: Path, budget: int) -> str:
    with _path(path).open("rb") as stream:
        data = stream.read(budget + 1)
    if len(data) > budget:
        raise ValueError(f"HEI memory exceeds {MAX_BYTES} bytes")
    return data.decode("utf-8")


class Experience:
    def __init__(self, root: Path, tag: str | None = None):
        self.tag = _tag(tag) if tag is not None else None
        self.manager = MemoryManager(
            _path(root), memory_access="inbox_write" if tag else "read_only", inbox_cell_tag=tag
        )
        self.root = self.manager.root
        self.manager.check_layout()

    def read(self) -> str:
        """Read only reviewed notes with matching RPent merge archives."""
        notes = []
        remaining = MAX_BYTES
        for path in sorted(_path(self.root / "global").glob("hei_*.md")):
            tag = _tag(path.stem[4:])
            self.manager.authorize_read(_path(path))
            text = _load(path, remaining)
            archive = self.root / "_internal" / "merged" / tag / path.name
            header = _header(tag)
            if not text.startswith(header) or text != header + "\n" + _load(archive, MAX_BYTES).removeprefix(header):
                raise ValueError(f"Unverified published note: {path}")
            self.manager.record_read(path, text)
            notes.append(text)
            remaining -= len(text.encode())
        return "".join(notes)

    def _draft_path(self) -> Path:
        if not self.tag:
            raise ValueError("Drafting and publishing require a run tag")
        filename = f"hei_{self.tag}.md"
        for target in (self.root / "global" / filename, self.root / "_internal" / "merged" / self.tag):
            if _path(target).exists():
                raise FileExistsError(target)
        note = self.root / "_internal" / "inbox" / self.tag / filename
        return self.manager.authorize_write(_path(note))

    def draft(self, side: str, codes: list[str]) -> Path:
        """Record a verified episode in the inbox without publishing it."""
        note = self._draft_path()
        if side not in ("left", "right") or not isinstance(codes, list) or not codes:
            raise ValueError("Expected a side and a nonempty list of cells")
        if not all(isinstance(code, str) and code.strip() for code in codes):
            raise ValueError("Expected nonempty code strings")
        text = _header(self.tag) + f"Arm: {side}\n" + "\n".join(codes) + "\n"
        if len(text.encode()) + 1 > MAX_BYTES:
            raise ValueError("Draft exceeds HEI memory limit")
        note.parent.mkdir(parents=True, exist_ok=True)
        with note.open("x", encoding="utf-8") as stream:
            stream.write(text)
        return note

    def publish(self, *, reviewed: bool) -> Path:
        if reviewed is not True:
            raise ValueError("Review the draft before publishing")
        note = self._draft_path()
        if list(note.parent.iterdir()) != [note]:
            raise ValueError("Expected just the reviewed draft in the inbox")
        # RPent derives its destination from frontmatter and rebuilds the whole index.
        text = _load(note, MAX_BYTES)
        if not text.startswith(_header(self.tag)):
            raise ValueError("Draft metadata changed")
        for name in ("MEMORY.md", "_internal/merge.lock", "_internal/conflicts", "task-specific"):
            _path(self.root / name)
        for tier in ("global", "task-family"):
            for leaf in _path(self.root / tier).glob("*.md"):
                _path(leaf)
        if len(self.read().encode()) + len(text.encode()) + 1 > MAX_BYTES:
            raise ValueError("Publishing would exceed HEI memory limit")
        result = self.manager.merge_memory(cell_tag=self.tag, run_state_dir=note.parent, solved=True)
        if result["global"] != 1:
            raise RuntimeError(f"Could not publish memory: {result}")
        return self.root / "global" / note.name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["publish"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--reviewed", action="store_true", required=True, help="I reviewed this episode and its draft")
    args = parser.parse_args(argv)
    print(Experience(args.root, args.tag).publish(reviewed=args.reviewed))


if __name__ == "__main__":
    main()
