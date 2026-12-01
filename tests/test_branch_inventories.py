"""Tests for finding inventories outside main (tools/branch_inventories.py), with real git repositories."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import branch_inventories as B  # noqa: E402
import inventory_index as X  # noqa: E402
import issue_inventory as I  # noqa: E402

ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
       "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com", "GIT_CONFIG_GLOBAL": os.devnull}


def sh(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, env=ENV, check=True, capture_output=True, text=True).stdout.strip()


def inventory(issue=None, name="x"):
    head = f"# Onboarded from issue #{issue}. Edit that issue to change this file.\n" if issue else ""
    return head + f"name: {name}\n"


def commit(work, files, message, delete=()):
    for path, text in files.items():
        (work / path).parent.mkdir(parents=True, exist_ok=True)
        (work / path).write_text(text)
    for path in delete:
        sh(work, "rm", "-q", path)
    sh(work, "add", "-A")
    sh(work, "commit", "-q", "-m", message)


@pytest.fixture
def repos(tmp_path):
    """A remote with main, four branches and a fork pull request; returns (remote, fresh clone, open PRs)."""
    origin, work = tmp_path / "origin.git", tmp_path / "work"
    sh(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    sh(tmp_path, "clone", "-q", str(origin), str(work))
    sh(work, "checkout", "-q", "-b", "main")
    commit(work, {"README.md": "hi\n", "inventories/corner_bakery.yaml": inventory(1, "corner_bakery")}, "main")
    sh(work, "push", "-q", "origin", "main")

    sh(work, "checkout", "-q", "-b", "new-shops")                    # adds an inventory (open PR #41)
    commit(work, {"inventories/tea_house.yaml": inventory(5, "tea_house")}, "add tea house")
    sh(work, "push", "-q", "origin", "new-shops")
    sh(work, "checkout", "-q", "main")
    sh(work, "checkout", "-q", "-b", "docs-only")                    # a copy of main: changes nothing in inventories/
    commit(work, {"README.md": "docs\n"}, "docs")
    sh(work, "push", "-q", "origin", "docs-only")
    sh(work, "checkout", "-q", "main")
    sh(work, "checkout", "-q", "-b", "tweak")                        # changes main's inventory
    commit(work, {"inventories/corner_bakery.yaml": inventory(1, "corner_bakery") + "days: 30\n"}, "tweak")
    sh(work, "push", "-q", "origin", "tweak")
    sh(work, "checkout", "-q", "main")
    commit(work, {"inventories/corner_cafe.yaml": inventory(1, "corner_cafe")}, "rename on main",
           delete=["inventories/corner_bakery.yaml"])                # docs-only still holds the old copy
    sh(work, "push", "-q", "origin", "main")

    sh(work, "checkout", "-q", "-b", "fork-work")                    # a fork's pull request #9
    commit(work, {"inventories/Fancy Shop`.yaml": "name: x\n", "inventories/spice_hub.yaml": inventory(None, "spice_hub")}, "fork")
    sh(work, "push", "-q", "origin", "fork-work:refs/pull/9/head")
    sh(work, "checkout", "-q", "--orphan", "unrelated")              # no history in common with main
    sh(work, "rm", "-rq", "--cached", ".")
    commit(work, {"inventories/ghost.yaml": "name: ghost\n"}, "orphan")
    sh(work, "push", "-q", "origin", "unrelated")

    fresh = tmp_path / "fresh"
    sh(tmp_path, "clone", "-q", "-b", "main", str(origin), str(fresh))
    prs = [{"number": 41, "head_ref": "new-shops", "same_repo": True},
           {"number": 9, "head_ref": "fork-work", "same_repo": False},
           {"number": 12, "head_ref": "gone", "same_repo": False}]       # a deleted fork: no head any more
    return origin, fresh, prs


def test_only_what_a_branch_would_bring_counts(repos):
    _, fresh, prs = repos
    B.fetch(fresh, prs)
    found = B.by_name(B.scan(fresh, prs))
    assert found == {
        "corner_bakery": [{"branch": "tweak", "pr": None, "fork": False, "issue": 1, "change": "changed"}],
        "spice_hub": [{"branch": None, "pr": 9, "fork": True, "issue": None, "change": "added"}],
        "tea_house": [{"branch": "new-shops", "pr": 41, "fork": False, "issue": 5, "change": "added"}],
    }
    # docs-only holds an old copy of corner_bakery.yaml but adds nothing; the orphan branch has
    # no common history; corner_cafe is on main; the oddly named fork file is not an inventory name.


def test_the_scan_is_deterministic_and_written_as_json(repos, tmp_path):
    _, fresh, prs = repos
    prs_file = tmp_path / "prs.jsonl"
    prs_file.write_text("\n".join(json.dumps(p) for p in prs))
    out1, out2 = tmp_path / "a.json", tmp_path / "b.json"
    assert B.main(["--repo", str(fresh), "--prs", str(prs_file), "--fetch", "--out", str(out1)]) == 0
    assert B.main(["--repo", str(fresh), "--prs", str(prs_file), "--out", str(out2)]) == 0
    assert out1.read_text() == out2.read_text()
    assert [i["name"] for i in json.loads(out1.read_text())["inventories"]] == ["corner_bakery", "spice_hub", "tea_house"]


def test_locations_in_words_are_safe_to_show():
    assert B.where({"branch": "new-shops", "pr": 41, "fork": False}) == "branch `new-shops` (pull request #41)"
    assert B.where({"branch": "a`b\nc", "pr": None, "fork": False}) == "branch `abc`"
    assert B.where({"branch": None, "pr": 9, "fork": True}) == "pull request #9 (from a fork)"
    assert B.OWNER.pattern == X.OWNER.pattern


# ---------------------------------------------------------------------------
# The onboarding workflow refuses a name found outside main
# ---------------------------------------------------------------------------

from test_issue_inventory import body  # noqa: E402

ELSEWHERE = {"corner_bakery": [{"branch": "new-shops", "pr": 41, "fork": False, "issue": 5, "change": "added"}]}


def test_a_name_on_another_branch_is_refused(tmp_path):
    status, report, _, path = I.run(body(), 7, tmp_path, elsewhere=ELSEWHERE)
    assert status == "invalid" and path is None
    assert "already exists on branch `new-shops` (pull request #41)" in report and "merge or delete that branch" in report
    assert not list(tmp_path.glob("*.yaml"))


def test_the_issue_that_owns_it_may_still_onboard_it(tmp_path):
    assert I.run(body(), 5, tmp_path, elsewhere=ELSEWHERE)[0] == "ok"


def test_the_command_line_reads_the_scan(tmp_path, monkeypatch):
    scan = tmp_path / "elsewhere.json"
    scan.write_text(json.dumps({"version": 1, "inventories": [{"name": n, "locations": l} for n, l in ELSEWHERE.items()]}))
    monkeypatch.setenv("ISSUE_BODY", body())
    monkeypatch.setenv("ISSUE_NUMBER", "7")
    report = tmp_path / "r.md"
    assert I.main(["--out-dir", str(tmp_path / "inv"), "--report", str(report), "--elsewhere", str(scan)]) == 0
    assert "pull request #41" in report.read_text()


# ---------------------------------------------------------------------------
# The workflows
# ---------------------------------------------------------------------------

WORKFLOW = ROOT / ".github" / "workflows" / "inventory-branches.yml"


def test_the_register_workflow_never_checks_out_pull_request_code():
    flow = yaml.safe_load(WORKFLOW.read_text())
    triggers = flow[True] if True in flow else flow["on"]
    assert "pull_request_target" in triggers and "pull_request" not in triggers
    checkout = next(s for s in flow["jobs"]["scan"]["steps"] if s.get("uses", "").startswith("actions/checkout"))
    assert checkout["with"]["ref"] == "main"
    assert "github.event.pull_request" not in WORKFLOW.read_text()


def test_the_onboarding_workflow_scans_before_it_builds():
    flow = yaml.safe_load((ROOT / ".github" / "workflows" / "onboard-inventory.yml").read_text())
    job = flow["jobs"]["onboard"]
    names = [s.get("name", "") for s in job["steps"]]
    assert names.index("Find inventories on other branches and in open pull requests") < names.index("Build the inventory file from the issue")
    assert job["steps"][0]["with"]["fetch-depth"] == 0
    assert "--elsewhere" in next(s for s in job["steps"] if s.get("id") == "build")["run"]
    assert flow["permissions"]["pull-requests"] == "read"


def test_the_publish_step_writes_the_register_branch_only_when_it_changes(repos, tmp_path):
    origin, fresh, prs = repos
    step = next(s for s in yaml.safe_load(WORKFLOW.read_text())["jobs"]["scan"]["steps"] if s.get("name", "").startswith("Publish"))
    temp = tmp_path / "runner"
    temp.mkdir()
    env = {**ENV, **{k: str(v) for k, v in step["env"].items()}, "RUNNER_TEMP": str(temp)}
    publish = lambda: subprocess.run(["bash", "-eo", "pipefail", "-c", step["run"]], cwd=fresh, env=env,
                                     capture_output=True, text=True, check=True).stdout
    B.fetch(fresh, prs)
    (temp / "branch-inventories.json").write_text(json.dumps(B.scan(fresh, prs), indent=2) + "\n")
    publish()
    shown = subprocess.run(["git", "--git-dir", str(origin), "show", "inventory-register:branch-inventories.json"],
                           capture_output=True, text=True, check=True).stdout
    assert [i["name"] for i in json.loads(shown)["inventories"]] == ["corner_bakery", "spice_hub", "tea_house"]
    first = sh(origin, "rev-parse", "inventory-register")
    assert "No change." in publish()                                    # same list: no new commit
    assert sh(origin, "rev-parse", "inventory-register") == first
    assert "main" in sh(origin, "branch") and sh(fresh, "status", "--porcelain") == ""   # main's tree untouched
