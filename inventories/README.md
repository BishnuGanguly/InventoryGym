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

The first line of each file names the issue it came from. To change an inventory, reopen
that issue and edit it; a file of the same name from another issue is never overwritten.
