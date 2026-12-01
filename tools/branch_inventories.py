"""
Inventories that exist outside main: on other branches and in open pull requests (forks too).

    python tools/branch_inventories.py --fetch --prs prs.jsonl --out branch-inventories.json

What counts: a branch counts for an inventory only if it ADDS or CHANGES
inventories/<name>.yaml compared with main (a three-dot diff from the point where it left
main). Those are the files that would arrive if it were merged. A branch made from main
holds copies of main's inventories, and an old branch still holds a file main has since
renamed; neither counts, since neither would bring anything new.

Where it looks: every branch of the repository except main and the register branch, plus
the head of every open pull request whose branch lives in a fork (GitHub keeps those as
refs/pull/<n>/head). A pull request from a branch of this repository is noted on that
branch's entry.

Safety: other branches and pull requests are read with git (ls-tree, diff, show), never
checked out or run. Only the standard library is used, so no dependencies are installed.

--prs is a file of open pull requests, one JSON object per line, as written by
    gh api --paginate "repos/OWNER/REPO/pulls?state=open&per_page=100" \\
        --jq '.[] | {number, head_ref: .head.ref, same_repo: (.head.repo.full_name == .base.repo.full_name)}'

The result, sorted and free of timestamps:
    {"version": 1, "inventories": [{"name": ..., "locations": [{"branch": ..., "pr": ..., "fork": ...,
                                                                "issue": ..., "change": "added"|"changed"}]}]}
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REMOTE = "origin"
MAIN = "main"
REGISTER_BRANCH = "inventory-register"
SKIP_BRANCHES = {MAIN, REGISTER_BRANCH, "HEAD", "gh-pages"}
PR_PREFIX = "refs/remotes/pr/"
# The first line of an onboarded inventory file (the same as tools/inventory_index.py's OWNER).
OWNER = re.compile(r"^# Onboarded from issue #(\d+)\.", re.MULTILINE)
INVENTORY = re.compile(r"^inventories/([A-Za-z0-9_.-]+)\.yaml$")
VERSION = 1


def git(*args: str, cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, check=check, capture_output=True, text=True)


def read_prs(path: Optional[Path]) -> List[Dict[str, Any]]:
    """Open pull requests from a JSON-lines file (or a JSON list); [] without a file."""
    if path is None or not path.exists():
        return []
    text = path.read_text().strip()
    if not text:
        return []
    items = json.loads(text) if text.startswith("[") else [json.loads(line) for line in text.splitlines() if line.strip()]
    return [{"number": int(p["number"]), "head_ref": str(p.get("head_ref") or ""), "same_repo": bool(p.get("same_repo"))}
            for p in items]


def fetch(cwd: Path, prs: Sequence[Dict[str, Any]], remote: str = REMOTE) -> None:
    """Every branch, and the head of every open pull request from a fork."""
    git("fetch", "--no-tags", "--prune", remote, f"+refs/heads/*:refs/remotes/{remote}/*", cwd=cwd)
    for pr in prs:
        if not pr["same_repo"]:
            # A deleted fork's pull request may have no head any more: skip it.
            git("fetch", "--no-tags", remote, f"+refs/pull/{pr['number']}/head:{PR_PREFIX}{pr['number']}", cwd=cwd, check=False)


def refs_to_scan(cwd: Path, prs: Sequence[Dict[str, Any]], remote: str = REMOTE) -> List[Dict[str, Any]]:
    """(ref, branch, pr, fork) for every branch except main and the register, and every fork pull request."""
    pr_of_branch = {p["head_ref"]: p["number"] for p in prs if p["same_repo"]}
    out = []
    listed = git("for-each-ref", "--format=%(refname)", f"refs/remotes/{remote}/", cwd=cwd).stdout.split()
    for ref in sorted(listed):
        branch = ref[len(f"refs/remotes/{remote}/"):]
        if branch not in SKIP_BRANCHES:
            out.append({"ref": ref, "branch": branch, "pr": pr_of_branch.get(branch), "fork": False})
    for pr in sorted(prs, key=lambda p: p["number"]):
        ref = f"{PR_PREFIX}{pr['number']}"
        if not pr["same_repo"] and git("rev-parse", "--verify", "-q", ref, cwd=cwd, check=False).returncode == 0:
            out.append({"ref": ref, "branch": None, "pr": pr["number"], "fork": True})
    return out


def changed_inventories(cwd: Path, base: str, ref: str) -> Dict[str, str]:
    """{name: "added" | "changed"} for the inventory files `ref` adds or changes since it left `base`."""
    diff = git("diff", "--name-status", "--no-renames", "-z", f"{base}...{ref}", "--", "inventories/",
               cwd=cwd, check=False)
    if diff.returncode != 0:          # no common history with main (e.g. an unrelated branch): nothing to merge
        return {}
    fields = diff.stdout.split("\0")
    found = {}
    for status, path in zip(fields[0::2], fields[1::2]):
        match = INVENTORY.match(path)
        if match and status[:1] in ("A", "M"):
            found[match.group(1)] = "added" if status[:1] == "A" else "changed"
    return found


def scan(cwd: Path, prs: Sequence[Dict[str, Any]] = (), remote: str = REMOTE) -> Dict[str, Any]:
    """The register of inventories outside main (see the module docstring)."""
    base = f"refs/remotes/{remote}/{MAIN}"
    by_name: Dict[str, List[Dict[str, Any]]] = {}
    for target in refs_to_scan(cwd, prs, remote):
        for name, change in changed_inventories(cwd, base, target["ref"]).items():
            shown = git("show", f"{target['ref']}:inventories/{name}.yaml", cwd=cwd, check=False).stdout
            owner = OWNER.search(shown)
            by_name.setdefault(name, []).append({
                "branch": target["branch"], "pr": target["pr"], "fork": target["fork"],
                "issue": int(owner.group(1)) if owner else None, "change": change,
            })
    items = [{"name": name, "locations": locs} for name, locs in sorted(by_name.items())]
    return {
        "version": VERSION,
        "note": "Generated by tools/branch_inventories.py: inventory files that branches and open pull requests "
                "add or change compared with main. Do not edit by hand.",
        "inventories": items,
    }


def where(location: Dict[str, Any]) -> str:
    """A location in words, e.g. "branch `new-shops` (pull request #41)" or "pull request #7 (from a fork)"."""
    clean = lambda text: re.sub(r"[`\r\n]", "", str(text))[:80]          # names come from other people
    if location.get("fork"):
        return f"pull request #{location['pr']} (from a fork)"
    text = f"branch `{clean(location['branch'])}`"
    return text + (f" (pull request #{location['pr']})" if location.get("pr") else "")


def by_name(register: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    return {item["name"]: item["locations"] for item in register.get("inventories", [])}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path("."), help="the git checkout (default: here)")
    parser.add_argument("--prs", type=Path, help="open pull requests, one JSON object per line")
    parser.add_argument("--fetch", action="store_true", help="fetch every branch and fork pull request first")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    prs = read_prs(args.prs)
    if args.fetch:
        fetch(args.repo, prs)
    register = scan(args.repo, prs)
    args.out.write_text(json.dumps(register, indent=2, ensure_ascii=False) + "\n")
    found = register["inventories"]
    print(f"{len(found)} inventor{'y' if len(found) == 1 else 'ies'} outside main"
          + (": " + ", ".join(f"{i['name']} ({'; '.join(where(l) for l in i['locations'])})" for i in found) if found else "."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
