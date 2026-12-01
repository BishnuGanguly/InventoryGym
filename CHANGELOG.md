# Changelog

## Unreleased

### Added
- **Onboard an inventory from a GitHub issue.** An issue form (`.github/ISSUE_TEMPLATE/onboard-inventory.yml`)
  asks the Quick builder's questions; the `onboard inventory` workflow turns the answers into
  `inventories/<name>.yaml`, commits it to `main`, and replies on the issue with the inventory
  and a quick score check, or with what to fix. Issues from outside the repository need the
  `onboarding-approved` label first. The parsing is in `tools/issue_inventory.py`.
- **Inventory builder page** (`docs/inventory-builder/index.html`, served by GitHub Pages): an
  *Add SKU* button that adds each product to a table, with checks as you go, then opens the
  onboarding issue already filled in. The issue form links to it.
- **No duplicate inventories, and a register of them.** `inventories/INDEX.md` and
  `index.json` list every inventory and the issue it came from. They are rebuilt from all the
  files in the folder on every onboarding (`tools/inventory_index.py`), and CI fails if they
  are out of date. The builder page checks the name as you type (taken, reserved, or similar to
  an existing one) and lists what exists. In the workflow, renaming in the issue moves the
  inventory, and the names `pharma` and `grocery` are reserved.
- **Names taken on other branches.** A name is refused if another branch or an open pull
  request (forks included) adds or changes an inventory of that name compared with `main`.
  The onboarding workflow scans for itself each time (`tools/branch_inventories.py`); the new
  `inventory branches` workflow publishes the list on the `inventory-register` branch for the
  builder page, which blocks such names while you type.

## 4.0.0

"Agent" is now "policy" everywhere.

Nothing here is an AI agent in today's sense of the word: three of the four choices in the
dashboard are fixed rules, and the language model makes one call a day and returns a few
numbers that a rule turns into an order. "Policy" is the word both reinforcement learning
and inventory management use for a rule that maps what you see to what you order.

### Changed (breaking)
- `--agent` is `--policy` in `eval.py` and the local runner, `agents.py` is `policies.py`, and
  the classes are `BaselinePolicy`, `OraclePolicy`, `LLMPolicy`, `InsightsPlanPolicy`,
  `TeacherPolicy` and so on. Result files have a `policy` field where they had `agent`.
- The README, the docs and the dashboard say policy ("Run a policy", "Compare policies").
- Not changed: the prompt a model reads still opens "You are a ... procurement agent", which
  is a job title. Scores are the same.

## 3.0.0

Two options are gone: there is one way to make an episode different per seed, and one
way a language model answers.

### Removed (breaking)
- **The pharma "random scenario".** `reset(scenario=...)`, `--random-scenarios` and the Python
  code behind them are removed. The pharma world has three new tasks that draw their products
  and days per seed and have 14 days of storage, written in `worlds/pharma.yaml` like any
  other world's: `surprise_delays`, `surprise_outbreak`, `surprise_epidemic`. Training and the
  teacher use them by default (`tasks.SURPRISE_TASKS`). They follow the old scenario's design
  with slightly different ranges, so they are new episodes.
- **The `units` and `days` answer formats.** An LLM policy always answers with extra days of
  stock on top of the baseline's order. `--action` is removed, `inference.SYSTEM_PROMPT` is
  that prompt, and `system_prompt()` and `build_user_prompt()` take no format. The
  environment's own action is unchanged: it still takes units per product.

### Changed
- Reference scores on the surprise tasks, 50 test seeds per task with insights: baseline
  0.871, "+3 days everywhere" 0.879, `baseline_insights` 0.888, teacher 0.893,
  `insights_plan` 0.898, oracle 0.927. The fixed tasks and their scores are unchanged, and a
  test now pins their episodes.
- `--tasks all` on the pharma world now means all six tasks.
- The baseline no longer writes an order of 0 units when it is less than half a unit short
  (the environment ignored such an order already).

## 2.0.0

"News" is now "insights" everywhere, and it is simply on or off.

### Changed (breaking)
- **The word.** Every `news` name is now `insights`: the observation field (`obs.insights`),
  the `reset(insights=...)` parameter, the `--insights` flag, the `insights:` section of a world
  file, the module `insights.py`, and the policies `insights_plan`, `baseline_insights` and
  `llm_insights`. The prompts a model reads say "insights" too, so a model trained on the old
  prompts should be retrained.
- **No levels.** Insights are on or off (`insights=True`, `--insights`). The old level 1, one
  fixed template with exact days, is removed; "on" is what level 2 was.
- **A simpler dashboard.** One Insights switch replaces the Off / Exact / Natural choice. Four
  policies are offered instead of seven (baseline, insights plan, oracle, LLM), and the
  pharma-only "random scenario" checkbox is gone. The other policies remain in `eval.py`.

Scores are unchanged: with insights on, every seed has the same announcements, the same
wording and the same result as level 2 had.

## 1.0.0

The project is now InventoryGym in the code as well as in the name.

### Changed
- **Names.** `PharmaEnvironment` is `InventoryEnvironment`, `PharmaAction` is `InventoryAction`,
  `PharmaEnvClient` is `InventoryEnvClient`, and `server/my_env_environment.py` is
  `server/inventory_environment.py`. The old names are kept as aliases, so existing code and
  notebooks keep working.
- **Package.** The package is `inventorygym` (it was `openenv-my_env`), with one version number
  in `version.py`. `from inventorygym import InventoryEnvClient, InventoryAction` works after
  `pip install`.
- **OpenEnv 0.3.** At `/web` the dashboard is the first tab, named *Dashboard*, and the page is
  titled InventoryGym. `/metadata` describes the environment. `openenv.yaml` has the fields
  `openenv validate` and `openenv push` read.
- **Sessions.** Up to 8 policies can hold a session at the same time (it was 1); set
  `MAX_CONCURRENT_ENVS` to change it. Each session has its own environment and episode.

### Added
- **One command**, `inventorygym`: `serve`, `worlds`, `check <world file>`, `eval`, `teacher`.
- **Continuous integration** (`.github/workflows/tests.yml`): the tests, `openenv validate` and
  the example worlds, on Python 3.10 and 3.12.

### Security
- **The dashboard never uses the server's own token.** With the token box empty it used the
  `HF_TOKEN` / `API_KEY` secret of the server, so on a public Space any visitor could run any
  model on the owner's account. An LLM run now needs a token pasted for that run.

Scores are unchanged: every policy gives the same result on the same seed as before.
