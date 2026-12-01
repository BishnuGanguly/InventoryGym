"""
Turn a submitted "Onboard an inventory" issue (.github/ISSUE_TEMPLATE/onboard-inventory.yml)
into an inventory file, inventories/<name>.yaml.

    ISSUE_BODY=... ISSUE_NUMBER=12 python tools/issue_inventory.py --out-dir inventories --report report.md

The issue form's answers go through the dashboard's Quick builder (server/world_wizard.py),
so they are checked the same way and mistakes are explained in the same plain words. The
file is then loaded back with the safe loader (world.load_world_text, with its limits on
size and number of products) and every task is built once, so only a file that works is
written.

The issue body is untrusted text from whoever opened the issue: it is only parsed here,
never run, and the file name comes from the inventory name reduced to [a-z0-9_].

A name is also refused when another branch or an open pull request (forks included) adds
or changes an inventory file of that name (--elsewhere, from tools/branch_inventories.py):
merging it later would replace one inventory with the other.

One issue is one inventory. If the issue's name changes, the inventory moves: the new file
is written and the issue's old file removed. A name taken by another issue, or reserved for
a built-in or example world, is refused. After every change the register
(inventories/index.json and INDEX.md) is rebuilt from all the files in the folder
(tools/inventory_index.py).

Outcome: always a Markdown report (--report) for the reply on the issue, and, when run
in GitHub Actions, `status` (ok or invalid), `name` and `file` in $GITHUB_OUTPUT. The exit
code is 0 for both outcomes; anything else means the script itself failed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from server import world_wizard as wizard  # noqa: E402
from server.world_forms import FormError  # noqa: E402
from tools import branch_inventories, inventory_index  # noqa: E402
from world import WorldError, build_episode, load_world_text  # noqa: E402

# The labels of the issue form's fields, exactly as GitHub writes them as headings in the body.
FIELD_NAME = "Inventory name"
FIELD_BUSINESS = "What kind of business is it?"
FIELD_DAYS = "Days in an episode"
FIELD_PRODUCTS = "Products"
FIELD_SHELF = "Shelf space (days of sales)"
FIELD_FRIDGE = "Fridge space (days of sales)"
FIELD_SCENARIOS = "What should go wrong in the practice runs?"
FIELD_SEVERITY = "How bad should it get?"
FIELDS = (FIELD_NAME, FIELD_BUSINESS, FIELD_DAYS, FIELD_PRODUCTS, FIELD_SHELF, FIELD_FRIDGE,
          FIELD_SCENARIOS, FIELD_SEVERITY)

# The form's checkbox labels and the Quick builder's choices they stand for.
SCENARIOS = {
    "Calm weeks: nothing goes wrong": wizard.SC_CALM,
    "A supplier slows down (a different product each time)": wizard.SC_SUPPLIER,
    "Demand jumps for one product (a different one each time)": wizard.SC_DEMAND,
    "Both at once": wizard.SC_BOTH,
}

NO_RESPONSE = "_No response_"         # what GitHub writes for an optional field left empty
HEADER = "# Onboarded from issue #{number}. Edit that issue to change this file."
CHECK_SEEDS = range(10_000, 10_003)  # test seeds for the quick scores in the reply


class IssueError(ValueError):
    """Something in the issue cannot be used; the message says what, in plain words."""


# ---------------------------------------------------------------------------
# Reading the issue
# ---------------------------------------------------------------------------

def form_answers(body: str) -> Dict[str, str]:
    """The answers of an issue form, by field label: GitHub writes each as '### <label>' then the value."""
    answers: Dict[str, str] = {}
    label: Optional[str] = None
    lines: List[str] = []
    for line in (body or "").replace("\r\n", "\n").split("\n"):
        heading = re.match(r"^###\s+(.+?)\s*$", line)
        if heading:
            if label is not None:
                answers[label] = "\n".join(lines).strip()
            label, lines = heading.group(1), []
        elif label is not None:
            lines.append(line)
    if label is not None:
        answers[label] = "\n".join(lines).strip()
    return {k: ("" if v == NO_RESPONSE else v) for k, v in answers.items()}


def product_rows(text: str) -> List[List[str]]:
    """
    The Products answer as rows of five strings. Values are separated by '|' (or by commas
    when no line has a '|'); a header line, a pasted Markdown table, code fences and blank
    lines are all fine.
    """
    lines = [line.strip() for line in (text or "").split("\n")]
    lines = [line for line in lines if line and not line.startswith("```") and not line.startswith("#")]
    separator = "|" if any("|" in line for line in lines) else ","
    rows = []
    for number, line in enumerate(lines, start=1):
        cells = [cell.strip() for cell in line.strip().strip("|").split(separator)]
        if all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells if cell):      # a Markdown table's --- row
            continue
        if cells[0].lower() in ("product", "name", "product name"):              # a header line
            continue
        if len(cells) != len(wizard.GUIDED_COLUMNS):
            raise IssueError(
                f"Products, line {number} (`{line[:60]}`): expected {len(wizard.GUIDED_COLUMNS)} values separated "
                f"by `{separator}` (name | sells per day | delivery takes (days) | needs a fridge | if we run out), "
                f"found {len(cells)}.")
        rows.append(cells)
    return rows


def checked(text: str) -> List[str]:
    """The labels of the ticked boxes of a checkboxes answer ('- [X] label')."""
    return [m.group(1).strip() for m in re.finditer(r"^\s*-\s*\[[xX]\]\s*(.+?)\s*$", text or "", re.MULTILINE)]


def world_from_issue(body: str) -> Dict[str, Any]:
    """The world file (a dict) the issue describes. Raises IssueError in plain words."""
    answers = form_answers(body)
    missing = [f for f in (FIELD_NAME, FIELD_PRODUCTS) if not answers.get(f)]
    if missing:
        raise IssueError("This issue does not look like the *Onboard an inventory* form: "
                         f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} missing. "
                         "Open a new issue with that form.")
    ticked = checked(answers.get(FIELD_SCENARIOS, ""))
    unknown = [t for t in ticked if t not in SCENARIOS]
    if unknown:
        raise IssueError(f"Unknown choice under *{FIELD_SCENARIOS}*: `{unknown[0]}`.")
    try:
        return wizard.build_guided_world(
            name=answers[FIELD_NAME],
            business=answers.get(FIELD_BUSINESS) or "",
            days=answers.get(FIELD_DAYS) or 45,
            table=product_rows(answers[FIELD_PRODUCTS]),
            shelf_days=answers.get(FIELD_SHELF) or 21,
            fridge_days=answers.get(FIELD_FRIDGE) or 14,
            scenarios=[SCENARIOS[t] for t in ticked],
            severity=answers.get(FIELD_SEVERITY) or "Medium",
        )
    except FormError as exc:
        raise IssueError(str(exc)) from None


# ---------------------------------------------------------------------------
# Writing the file
# ---------------------------------------------------------------------------

def file_text(data: Dict[str, Any], issue_number: int) -> str:
    return HEADER.format(number=issue_number) + "\n" + yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def write_inventory(data: Dict[str, Any], issue_number: int, out_dir: Path,
                    elsewhere: Optional[Dict[str, List[Dict[str, Any]]]] = None) -> Tuple[Path, List[str]]:
    """
    Check the file the way the environment will read it, then write inventories/<name>.yaml
    and rebuild the register. Returns the path and the names of this issue's earlier files
    that were removed (a rename). A file of the same name from another issue (or added by
    hand) is never overwritten, and reserved names are refused; nothing is changed then.
    """
    text = file_text(data, issue_number)
    try:
        world = load_world_text(text, label=f"inventory '{data['name']}'")
        for task in world.task_names:
            build_episode(world, task, 0)
    except WorldError as exc:
        raise IssueError(str(exc)) from None
    name = data["name"]
    reserved = inventory_index.reserved_names()
    if name in reserved:
        raise IssueError(f"`{name}` is reserved for a built-in or example world "
                         f"({', '.join(f'`{n}`' for n in reserved)}). Choose another name and edit this issue.")
    path = out_dir / f"{name}.yaml"
    if path.exists():
        owner = inventory_index.owner_issue(path.read_text())
        if owner != issue_number:
            where = f"issue #{owner}" if owner else "a file added by hand"
            raise IssueError(f"An inventory named `{name}` already exists (from {where}). "
                             "Choose another name and edit this issue.")
    # On another branch or in an open pull request, unless it is this issue's own file.
    others = [loc for loc in (elsewhere or {}).get(name, []) if loc.get("issue") != issue_number]
    if others:
        places = "; ".join(branch_inventories.where(loc) for loc in others)
        raise IssueError(f"An inventory named `{name}` already exists on {places}. Merging it later would replace "
                         "one inventory with the other. Choose another name and edit this issue, or merge or "
                         "delete that branch first.")
    # This issue's other files: the names it had before a rename. One issue is one inventory.
    earlier = [p for p in sorted(out_dir.glob("*.yaml"))
               if p != path and inventory_index.owner_issue(p.read_text()) == issue_number]
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    for old in earlier:
        old.unlink()
    inventory_index.write(out_dir)
    return path, [p.stem for p in earlier]


# ---------------------------------------------------------------------------
# The reply
# ---------------------------------------------------------------------------

def quick_scores(world_text: str) -> Dict[str, Dict[str, float]]:
    """Mean score per task of three reference policies on a few test seeds, with insights on."""
    import eval as E

    world = load_world_text(world_text)
    return {task: {name: statistics.fmean(E.run_episode(name, task, seed, insights=True, world=world)["score"]
                                          for seed in CHECK_SEEDS)
                   for name in ("baseline", "insights_plan", "oracle")}
            for task in world.task_names}


def ok_report(data: Dict[str, Any], path: Path, scores: Dict[str, Dict[str, float]], repo_url: str = "",
              renamed_from: Sequence[str] = ()) -> str:
    rel = path.as_posix()
    link = f"{repo_url.rstrip('/')}/blob/main/{rel}" if repo_url else f"../blob/main/{rel}"
    moved = ("\n\nRenamed: " + ", ".join(f"`{n}`" for n in renamed_from) +
             " was this issue's earlier name, and its file has been removed.") if renamed_from else ""
    rows = "\n".join(
        f"| {p.get('name', sku)} | `{sku}` | {p['storage']} | {p['base_demand'][0]:g}–{p['base_demand'][1]:g} | "
        f"{p['base_lead_time'][0]:g}–{p['base_lead_time'][1]:g} | {p['stockout_penalty']} |"
        for sku, p in data["products"].items())
    storage = ", ".join(f"{name} ({spec['capacity_days']:g} days{', cold chain' if spec.get('cold_chain') else ''})"
                        for name, spec in data["storage"].items())
    score_rows = "\n".join(f"| `{task}` | {s['baseline']:.3f} | {s['insights_plan']:.3f} | {s['oracle']:.3f} |"
                           for task, s in scores.items())
    return f"""### ✅ Inventory `{data['name']}` is ready

Written to [`{rel}`]({link}).{moved}

**Business:** {data['business']} · **Days per episode:** {data['days']} · **Storage:** {storage}

| Product | Id | Storage | Sells per day | Delivery (days) | Shortage cost |
|---|---|---|---|---|---|
{rows}

**Quick check** (mean score on {len(CHECK_SEEDS)} test seeds per task, insights on):

| Task | Baseline rule | Insights plan | Oracle (ceiling) |
|---|:---:|:---:|:---:|
{score_rows}

Try it:

```bash
uv run inventorygym check {rel}
uv run inventorygym eval --world {rel} --policy baseline --insights --episodes 20
```

This issue is now closed. To change the inventory, reopen it and edit your answers: the workflow runs again and updates the file."""


def invalid_report(message: str) -> str:
    return f"""### ⚠️ The inventory could not be built

{message}

Edit this issue to fix it; the workflow runs again on every edit."""


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def run(body: str, issue_number: int, out_dir: Path, repo_url: str = "",
        elsewhere: Optional[Dict[str, List[Dict[str, Any]]]] = None) -> Tuple[str, str, Optional[Dict[str, Any]], Optional[Path]]:
    """(status, report, world dict or None, path or None) for one issue."""
    try:
        data = world_from_issue(body)
        path, renamed_from = write_inventory(data, issue_number, out_dir, elsewhere)
    except IssueError as exc:
        return "invalid", invalid_report(str(exc)), None, None
    data = {**data, "_renamed_from": renamed_from}
    return "ok", ok_report(data, path, quick_scores(path.read_text()), repo_url, renamed_from), data, path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("inventories"))
    parser.add_argument("--report", type=Path, required=True, help="where to write the Markdown reply")
    parser.add_argument("--elsewhere", type=Path,
                        help="inventories on other branches and pull requests (tools/branch_inventories.py --out)")
    args = parser.parse_args(argv)

    number = int(os.environ.get("ISSUE_NUMBER") or 0)
    elsewhere = branch_inventories.by_name(json.loads(args.elsewhere.read_text())) if args.elsewhere else None
    status, report, data, path = run(os.environ.get("ISSUE_BODY", ""), number, args.out_dir,
                                     os.environ.get("REPO_URL", ""), elsewhere)
    args.report.write_text(report + "\n")
    outputs = {"status": status, "name": data["name"] if data else "", "file": path.as_posix() if path else "",
               "renamed_from": " ".join(data["_renamed_from"]) if data else ""}
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
            fh.writelines(f"{key}={value}\n" for key, value in outputs.items())
    print(f"{status}: {outputs['file']}" if status == "ok" else f"{status}:\n{report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
