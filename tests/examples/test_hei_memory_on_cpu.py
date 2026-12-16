from pathlib import Path

import pytest

from examples.hei_rebot.memory import MAX_BYTES, Experience, main


def test_review_required_before_read(tmp_path):
    reader = Experience(tmp_path)
    assert reader.read() == ""
    with pytest.raises(ValueError):
        reader.draft("left", ["a"])
    writer = Experience(tmp_path, "run_1")
    note = writer.draft("left", ["robo.pick(side='left', xy=[0.1, 0.2])"])
    assert note.is_file() and writer.read() == ""
    args = ["publish", "--root", str(tmp_path), "--tag", "run_1"]
    with pytest.raises(SystemExit):
        main(args)
    assert reader.read() == ""
    main([*args, "--reviewed"])
    assert "robo.pick" in reader.read()
    assert not note.exists() and (tmp_path / "MEMORY.md").is_file()
    assert not reader.manager.validate()
    with pytest.raises(FileExistsError):
        writer.draft("left", ["new"])


@pytest.mark.parametrize("tag", ["", ".", "..", "../bad", "a/b", "a b", "z" * 65])
def test_reject_bad_tag(tmp_path, tag):
    with pytest.raises(ValueError):
        Experience(tmp_path, tag)


def test_reject_redirected_paths(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "_internal").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        Experience(root, "run").draft("left", ["a"])
    (root / "global").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        Experience(root).read()


def test_publish_rejects_extra_or_redirected_notes(tmp_path):
    experience = Experience(tmp_path, "run")
    note = experience.draft("right", ["a"])
    extra = note.with_name("other.md")
    extra.write_text(note.read_text())
    with pytest.raises(ValueError):
        experience.publish(reviewed=True)
    extra.unlink()
    note.write_text(note.read_text().replace("id: hei_run", "id: ../../escape"))
    with pytest.raises(ValueError):
        experience.publish(reviewed=True)
    assert not (tmp_path / "global").exists()


def test_size_limit(tmp_path: Path):
    experience = Experience(tmp_path, "run")
    with pytest.raises(ValueError):
        experience.draft("right", ["x" * MAX_BYTES])
    directory = tmp_path / "global"
    directory.mkdir()
    (directory / "hei_run.md").write_text("界" * (MAX_BYTES // 2))
    with pytest.raises(ValueError):
        experience.read()
