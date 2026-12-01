"""Tests for the inventory register (tools/inventory_index.py): always rebuilt from every file present."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import inventory_index as X  # noqa: E402

SAMPLES = sorted((ROOT / "inventories").glob("*.yaml"))
GROCERY = ROOT / "examples" / "worlds" / "grocery.yaml"


@pytest.fixture
def folder(tmp_path):
    """A folder with two onboarded inventories, as on main."""
    for p in SAMPLES[:2]:
        shutil.copy(p, tmp_path / p.name)
    return tmp_path


def names(folder):
    return [it["name"] for it in json.loads((folder / X.INDEX_JSON).read_text())["inventories"]]


def test_the_committed_register_matches_the_committed_files():
    assert X.stale() == [], "run: uv run python tools/inventory_index.py"


def test_every_yaml_file_in_the_folder_is_listed_with_its_issue(folder):
    X.write(folder)
    data = json.loads((folder / X.INDEX_JSON).read_text())
    assert names(folder) == sorted(p.stem for p in SAMPLES[:2])
    assert all(isinstance(it["issue"], int) and it["valid"] for it in data["inventories"])
    assert data["reserved"] == ["grocery", "pharma"]
    assert all(f"[`{n}`]" in (folder / X.INDEX_MD).read_text() for n in names(folder))


def test_a_rebuild_reflects_files_added_and_deleted_by_hand(folder):
    X.write(folder)
    first = names(folder)
    shutil.copy(GROCERY, folder / "corner_shop.yaml")           # added by hand: no issue line
    (folder / f"{first[0]}.yaml").unlink()                        # deleted by hand
    assert X.stale(folder) == [X.INDEX_JSON, X.INDEX_MD]
    X.write(folder)
    assert names(folder) == sorted(first[1:] + ["corner_shop"])     # rebuilt, not appended to
    shop = next(it for it in json.loads((folder / X.INDEX_JSON).read_text())["inventories"] if it["name"] == "corner_shop")
    assert shop["issue"] is None and shop["note"] == "the file says its name is 'grocery'"
    assert "added by hand" in (folder / X.INDEX_MD).read_text()
    assert X.stale(folder) == []


def test_a_file_that_does_not_load_still_takes_its_name(folder):
    (folder / "broken.yaml").write_text("# Onboarded from issue #9.\nname: broken\n")
    X.write(folder)
    broken = next(it for it in json.loads((folder / X.INDEX_JSON).read_text())["inventories"] if it["name"] == "broken")
    assert broken["valid"] is False and broken["issue"] == 9 and "Field required" in broken["error"]
    assert "does not load" in (folder / X.INDEX_MD).read_text()


def test_the_register_depends_only_on_the_files(folder):
    X.write(folder)
    before = (folder / X.INDEX_JSON).read_text(), (folder / X.INDEX_MD).read_text()
    X.write(folder)
    assert ((folder / X.INDEX_JSON).read_text(), (folder / X.INDEX_MD).read_text()) == before


def test_the_command_line_check(folder, capsys):
    assert X.main(["--folder", str(folder), "--check"]) == 1
    assert "Out of date" in capsys.readouterr().err
    assert X.main(["--folder", str(folder)]) == 0
    assert X.main(["--folder", str(folder), "--check"]) == 0
