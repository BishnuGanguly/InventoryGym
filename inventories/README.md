# Inventories

Inventory files made from GitHub issues. Use the [inventory builder](https://bishnuganguly.github.io/InventoryGym/inventory-builder/), which
opens a filled-in issue, or open an issue with the **📦 Onboard an inventory** form yourself: the `onboard inventory` workflow (`.github/workflows/onboard-inventory.yml`) checks
the answers, writes `inventories/<name>.yaml` here, commits it to `main` and replies on the
issue with what it built and how the reference policies score on it.

Each file is an ordinary world file ([docs/world-files.md](../docs/world-files.md)), so it
works everywhere a world file does:

```bash
uv run inventorygym check inventories/<name>.yaml
uv run inventorygym eval --world inventories/<name>.yaml --policy insights_plan --insights --episodes 20
```

The first line of each file names the issue it came from. One issue is one inventory:
to change it, reopen that issue and edit it. Changing the name there moves the inventory
(the old file is removed). A name taken by another issue, or by a built-in or example
world (`pharma`, `grocery`), is refused.

## The register

[`INDEX.md`](INDEX.md) lists every inventory here, with the issue it came from;
[`index.json`](index.json) holds the same for programs, and the inventory builder reads it
to say whether a name is free while you type. Both are rebuilt from scratch from **all** the
`*.yaml` files in this folder every time the workflow onboards an inventory, so they never
drift. If you add, rename or delete a file by hand, rebuild them:

```bash
uv run python tools/inventory_index.py
```

The test workflow fails if the register does not match the files.

## Other branches and pull requests

A name is also taken if another branch, or an open pull request (forks included), **adds or
changes** `inventories/<name>.yaml` compared with `main`: merging it later would replace one
inventory with the other. Branches that only hold copies of `main`'s files don't count.

- The onboarding workflow scans every branch and open pull request itself, each time it
  runs (`tools/branch_inventories.py`), and refuses such a name with where it was found.
- The `inventory branches` workflow keeps `branch-inventories.json` on the
  `inventory-register` branch up to date (on pushes that touch `inventories/`, pull request
  changes, branch deletions, and nightly). The inventory builder reads it to warn while you
  type. To build it the first time, open **Actions → inventory branches → Run workflow**.
