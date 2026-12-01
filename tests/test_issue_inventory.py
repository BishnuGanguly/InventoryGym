"""Tests for onboarding an inventory from a GitHub issue form (tools/issue_inventory.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import issue_inventory as I  # noqa: E402
from world import load_world  # noqa: E402

FORM = ROOT / ".github" / "ISSUE_TEMPLATE" / "onboard-inventory.yml"
WORKFLOW = ROOT / ".github" / "workflows" / "onboard-inventory.yml"

PRODUCTS = """Product | Sells per day | Delivery takes (days) | Needs a fridge | If we run out
Sourdough loaf | 60 | 1 | no | high
Butter (250g, salted) | 30 | 2 | yes | medium
Flour 25kg | 4 | 5 | no | critical"""


def body(**answers) -> str:
    """An issue body as GitHub writes it for the form, with these answers changed."""
    values = {
        I.FIELD_NAME: "Corner Bakery",
        I.FIELD_BUSINESS: "a neighbourhood bakery",
        I.FIELD_DAYS: "45",
        I.FIELD_PRODUCTS: PRODUCTS,
        I.FIELD_SHELF: "21",
        I.FIELD_FRIDGE: "14",
        I.FIELD_SCENARIOS: "\n".join(f"- [{'X' if label in ('Calm weeks: nothing goes wrong', 'Both at once') else ' '}] {label}"
                                     for label in I.SCENARIOS),
        I.FIELD_SEVERITY: "Medium",
    }
    values.update(answers)
    return "\n\n".join(f"### {label}\n\n{value}" for label, value in values.items() if value is not None)


# ---------------------------------------------------------------------------
# The form and the script agree
# ---------------------------------------------------------------------------

def test_the_form_has_exactly_the_fields_the_script_reads():
    form = yaml.safe_load(FORM.read_text())
    fields = [f for f in form["body"] if f["type"] != "markdown"]
    assert [f["attributes"]["label"] for f in fields] == list(I.FIELDS)
    by_label = {f["attributes"]["label"]: f for f in fields}
    assert [o["label"] for o in by_label[I.FIELD_SCENARIOS]["attributes"]["options"]] == list(I.SCENARIOS)
    assert by_label[I.FIELD_SEVERITY]["attributes"]["options"] == list(I.wizard.SEVERITIES)
    assert form["title"].startswith("[Inventory]")


def test_the_workflow_never_puts_the_issue_text_in_a_shell_command():
    text = WORKFLOW.read_text()
    workflow = yaml.safe_load(text)
    for step in workflow["jobs"]["onboard"]["steps"]:
        assert "github.event.issue.body" not in step.get("run", "") and "github.event.issue.title" not in step.get("run", "")
    assert "ISSUE_BODY: ${{ github.event.issue.body }}" in text
    assert "'[Inventory]'" in text and "onboarding-approved" in text and "author_association" in text
    # A renamed issue still counts when its body has the form's headings.
    assert f"'### {I.FIELD_NAME}'" in text and f"'### {I.FIELD_PRODUCTS}'" in text


# ---------------------------------------------------------------------------
# Reading the issue
# ---------------------------------------------------------------------------

def test_answers_are_read_by_heading_and_empty_optional_fields_are_blank():
    answers = I.form_answers(body(**{I.FIELD_BUSINESS: "_No response_"}).replace("\n", "\r\n"))
    assert answers[I.FIELD_NAME] == "Corner Bakery" and answers[I.FIELD_BUSINESS] == ""
    assert answers[I.FIELD_PRODUCTS].count("\n") == 3


@pytest.mark.parametrize("text", [
    PRODUCTS,
    "| Product | Sells per day | Delivery | Fridge | Run out |\n|---|---|---|---|---|\n" + "\n".join(f"| {l} |" for l in PRODUCTS.split("\n")[1:]),
    "```\n" + PRODUCTS + "\n```",
])
def test_products_may_be_lines_a_markdown_table_or_a_code_block(text):
    rows = I.product_rows(text)
    assert [r[0] for r in rows] == ["Sourdough loaf", "Butter (250g, salted)", "Flour 25kg"]


def test_products_may_be_separated_by_commas_when_no_line_has_a_bar():
    assert I.product_rows("Rice, 40, 4, no, medium\nSoap, 25, 3, no, low") == [
        ["Rice", "40", "4", "no", "medium"], ["Soap", "25", "3", "no", "low"]]


# ---------------------------------------------------------------------------
# Building the file
# ---------------------------------------------------------------------------

def test_a_complete_issue_becomes_a_working_inventory(tmp_path):
    status, report, data, path = I.run(body(), 7, tmp_path, "https://github.com/o/r")
    assert status == "ok" and path == tmp_path / "corner_bakery.yaml"
    text = path.read_text()
    assert text.startswith("# Onboarded from issue #7.")
    world = load_world(path)
    assert world.name == "corner_bakery" and world.business == "a neighbourhood bakery" and world.days == 45
    assert world.task_names == ["calm_weeks", "double_trouble"]
    assert world.products["butter_250g_salted"].storage == "fridge"
    assert "Inventory `corner_bakery` is ready" in report and "https://github.com/o/r/blob/main/" in report
    assert "| `double_trouble` |" in report


def test_the_same_issue_may_update_its_file_but_another_may_not_take_the_name(tmp_path):
    assert I.run(body(), 7, tmp_path)[0] == "ok"
    assert I.run(body(**{I.FIELD_DAYS: "60"}), 7, tmp_path)[0] == "ok"
    assert load_world(tmp_path / "corner_bakery.yaml").days == 60
    status, report, _, _ = I.run(body(), 8, tmp_path)
    assert status == "invalid" and "already exists (from issue #7)" in report
    assert load_world(tmp_path / "corner_bakery.yaml").days == 60


def test_a_name_cannot_reach_outside_the_folder(tmp_path):
    status, _, data, path = I.run(body(**{I.FIELD_NAME: "../../.github/workflows/evil"}), 3, tmp_path)
    assert status == "ok" and path.parent == tmp_path and data["name"] == "github_workflows_evil"


@pytest.mark.parametrize("answers, message", [
    ({I.FIELD_PRODUCTS: "Rice | 40 | 4 | no"}, "expected 5 values"),
    ({I.FIELD_PRODUCTS: "Rice | 40 | 4 | no | sort of\nSoap | 25 | 3 | no | low"}, "must be one of low, medium, high, critical"),
    ({I.FIELD_PRODUCTS: "Rice | 40 | 4 | no | low"}, "Add at least 2 products"),
    ({I.FIELD_NAME: "!!!"}, "Give your inventory a name"),
    ({I.FIELD_SCENARIOS: "- [ ] Both at once"}, "Pick at least one thing that should go wrong"),
    ({I.FIELD_SCENARIOS: "- [X] A meteor"}, "Unknown choice"),
    ({I.FIELD_PRODUCTS: None}, "does not look like the *Onboard an inventory* form"),
    ({I.FIELD_PRODUCTS: "\n".join(f"P{i} | 10 | 2 | no | low" for i in range(31))}, "the most allowed here is 30"),
])
def test_mistakes_are_explained_and_nothing_is_written(tmp_path, answers, message):
    status, report, _, path = I.run(body(**answers), 5, tmp_path)
    assert status == "invalid" and path is None and message in report
    assert "Edit this issue" in report and not list(tmp_path.iterdir())


def test_the_command_line_writes_the_report_and_the_outputs(tmp_path, monkeypatch):
    out = tmp_path / "out.txt"
    monkeypatch.setenv("ISSUE_BODY", body(**{I.FIELD_DAYS: "30"}))
    monkeypatch.setenv("ISSUE_NUMBER", "12")
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    assert I.main(["--out-dir", str(tmp_path / "inv"), "--report", str(tmp_path / "r.md")]) == 0
    assert out.read_text().splitlines()[:2] == ["status=ok", "name=corner_bakery"]
    assert (tmp_path / "inv" / "corner_bakery.yaml").exists() and "ready" in (tmp_path / "r.md").read_text()


BUILDER = ROOT / "docs" / "inventory-builder" / "index.html"


def test_the_builder_page_writes_the_labels_and_choices_the_script_reads():
    page = BUILDER.read_text()
    for label in I.FIELDS:
        assert f'"{label}"' in page, label
    for choice in I.SCENARIOS:
        assert f'"{choice}"' in page, choice
    for level in I.wizard.CRITICALITY:
        assert f'<option value="{level}">' in page
    assert '"[Inventory]: ' not in page or "[Inventory]: ${" in page    # the title the workflow looks for
    assert "/issues/new?title=" in page and "&body=" in page


# ---------------------------------------------------------------------------
# One issue, one inventory; the register follows
# ---------------------------------------------------------------------------

import json  # noqa: E402


def registered(folder):
    return {it["name"]: it["issue"] for it in json.loads((folder / "index.json").read_text())["inventories"]}


def test_onboarding_rebuilds_the_register(tmp_path):
    I.run(body(), 7, tmp_path)
    I.run(body(**{I.FIELD_NAME: "Tea House"}), 8, tmp_path)
    assert registered(tmp_path) == {"corner_bakery": 7, "tea_house": 8}
    assert "tea_house" in (tmp_path / "INDEX.md").read_text()


def test_renaming_in_the_issue_moves_the_inventory(tmp_path):
    I.run(body(), 7, tmp_path)
    status, report, data, path = I.run(body(**{I.FIELD_NAME: "Corner Cafe"}), 7, tmp_path)
    assert status == "ok" and path.name == "corner_cafe.yaml" and data["_renamed_from"] == ["corner_bakery"]
    assert not (tmp_path / "corner_bakery.yaml").exists()
    assert registered(tmp_path) == {"corner_cafe": 7}
    assert "Renamed: `corner_bakery`" in report


def test_a_rename_to_a_taken_name_changes_nothing(tmp_path):
    I.run(body(), 7, tmp_path)
    I.run(body(**{I.FIELD_NAME: "Tea House"}), 8, tmp_path)
    before = {p.name: p.read_text() for p in tmp_path.iterdir()}
    status, report, _, _ = I.run(body(**{I.FIELD_NAME: "Tea House"}), 7, tmp_path)
    assert status == "invalid" and "already exists (from issue #8)" in report
    assert {p.name: p.read_text() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("name", ["Pharma", "grocery"])
def test_reserved_names_are_refused(tmp_path, name):
    status, report, _, path = I.run(body(**{I.FIELD_NAME: name}), 4, tmp_path)
    assert status == "invalid" and path is None and "is reserved" in report


def test_a_file_added_by_hand_keeps_its_name(tmp_path):
    (tmp_path / "corner_bakery.yaml").write_text((ROOT / "examples" / "worlds" / "grocery.yaml").read_text())
    status, report, _, _ = I.run(body(), 7, tmp_path)
    assert status == "invalid" and "from a file added by hand" in report


def test_the_builder_page_checks_names_against_the_register():
    page = BUILDER.read_text()
    assert "/main/inventories/index.json" in page and "reserved" in page
    assert '"taken"' in page and '"similar"' in page
    assert "/inventory-register/branch-inventories.json" in page and 'kind: "elsewhere"' in page
    from inventory_index import reserved_names
    assert f"FALLBACK_RESERVED = {json.dumps(reserved_names())}" in page
