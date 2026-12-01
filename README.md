---
title: InventoryGym
emoji: 📦
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
app_port: 8000
base_path: /dashboard/
tags:
  - openenv
---

# InventoryGym

**A configurable inventory environment for evaluating and training language models on ordering decisions.**

Describe an inventory in one file: the products, where they are stored, and what goes wrong (supplier delays, demand surges). InventoryGym turns it into seeded, repeatable episodes in which a policy reads a daily report and the insights, and decides what to order. It scores the policy against built-in reference policies, and can train a small language model to do the job.

It ships with a complete pharmaceutical warehouse (the **pharma world**, where all published results were measured) and a grocery store example to copy. It is an [OpenEnv](https://github.com/meta-pytorch/OpenEnv) environment, so it also runs as a server and as a Hugging Face Space.

| | |
|---|---|
| **Your own inventory** | Products, any number of storage pools, tasks and events in a YAML file. Mistakes are reported with where they are. |
| **Every seed a different episode** | Amounts, the disrupted product and the timing can be drawn per seed, so no fixed timetable works. The same seed always gives the same episode. |
| **Insights to read** | Disruptions are announced a few days ahead, in your products' own words. Reading them is what a language model can add to a stock rule. |
| **Reference policies** | From ordering nothing to perfect foresight, including two that read the insights perfectly, so a score always has something to be compared with. |
| **Training** | A teacher for a supervised warm start, a reward for GRPO, and a Kaggle notebook for Phi-4-mini. |
| **Safe answer format** | An LLM only adjusts a rule's default order, so a confused model costs little. |

## Quickstart

```bash
git clone https://github.com/BishnuGanguly/InventoryGym
cd InventoryGym
uv sync

# Score a reference policy on the pharma world (5 seeds per task, a few seconds)
uv run python eval.py --policy baseline --episodes 5

# The same on the grocery example, with insights, for a policy that reads it
uv run python eval.py --world examples/worlds/grocery.yaml --policy insights_plan --insights --episodes 5
```

```
task                      n    mean    ±95%     std     min     max
delivery_strike           5   0.966   0.005   0.006   0.958   0.974
holiday_rush              5   0.967   0.017   0.019   0.938   0.986
normal_weeks              5   0.971   0.012   0.014   0.951   0.989
surprise_disruptions      5   0.967   0.016   0.018   0.940   0.986
ALL                      20   0.968   0.006   0.014   0.938   0.989
```

To see an episode play out with charts, start the server and open the dashboard (see [Server and dashboard](#server-and-dashboard)).

One command covers the common jobs (`uv run inventorygym --help`):

```bash
uv run inventorygym serve                    # the server and the dashboard at http://localhost:8000/dashboard/
uv run inventorygym worlds                   # the built-in inventories and their tasks
uv run inventorygym check my_store.yaml      # is my world file valid, and what is in it?
uv run inventorygym eval --policy baseline --episodes 5      # the same options as eval.py
```

## How an episode works

Each day, for 45 to 60 days:

1. **The policy gets a report**: stock on hand, orders on the way, recent demand, recent lead times and how full each storage pool is, per product. With insights switched on, it also gets the announcements published so far.
2. **The policy orders.** A rule policy returns quantities. An LLM policy only says how many *extra* days of stock to keep on top of a rule's default (see [how a policy answers](docs/observation-and-answers.md)).
3. **The day plays out.** Deliveries arrive after a lead time the policy cannot see in advance, and anything that does not fit in its storage pool is wasted. Customers are served from the shelf.
4. **The day is scored**: the share of demand served, weighted by how critical each product is, minus the share of deliveries wasted. The episode score is the average day, from 0 to 1 ([scoring](docs/scoring.md)).

Demand and lead times are noisy, and all of the noise is drawn from the seed when the episode starts. An episode therefore never depends on what the policy does, every policy faces exactly the same world, and one day can be replayed with different answers to compare them.

## Describe your own inventory

A **world file** holds everything that defines an inventory. This is a small but complete one:

```yaml
name: my_store
business: a neighbourhood grocery store        # who the policy works for (used in prompts)
days: 45

storage:                                       # any number of pools, any names
  fridge: {capacity_days: 10, cold_chain: true}
  shelf:  {capacity_days: 21}

products:                                      # amounts are a number or a [low, high] range
  milk:
    name: fresh milk                           # how prompts and insights call it
    storage: fridge
    base_demand: [80, 120]                     # units a day
    base_lead_time: [1, 2]                     # days from order to delivery
    starting_inventory: [100, 200]
    stockout_penalty: 50                       # how much a shortage costs, relative to others
    waste_penalty: 8
  rice:
    storage: shelf
    base_demand: [30, 50]
    base_lead_time: [3, 5]
    starting_inventory: [100, 200]
    stockout_penalty: 30
    waste_penalty: 1

insights:                                          # the reasons insights give
  delay_causes: [a flooded motorway, a strike at the distribution centre]
  surge_causes: {milk: the holiday season}

tasks:                                         # the same products under different events
  holiday_rush:                                # fixed: the same product and days every episode
    events:
      - {type: demand_wave, product: milk, peak_day: 24, amplitude: [0.5, 1.0], width: 4}
  surprise_strike:                             # drawn: a different product and week every seed
    draw: {struck: any}
    storage_days: {shelf: 14}                  # tighter storage for this task
    events:
      - {type: supplier_delay, product: struck, start_day: [8, 25], duration: [8, 12], multiplier: [2, 4]}
```

```bash
uv run python eval.py --world my_store.yaml --policy baseline --insights --episodes 20
```

| Part | What you can set |
|---|---|
| **Storage** | Any number of named pools. Each holds `capacity_days` of its products' demand, and a delivery that does not fit in its own pool is wasted. |
| **Products** | Demand, lead time, starting stock and penalties, as numbers or `[low, high]` ranges drawn per seed. Optional name, description and aliases. |
| **Events** | `supplier_delay` (orders placed in a window arrive slower), `demand_wave` (a bell-shaped rise around a peak day), `demand_step` (a promotion, or a closure below 1). |
| **Drawn tasks** | `draw` picks products per seed (`any`, or one of a list), days can be ranges, and a task can have its own storage size. |
| **Words** | `business`, product names and insight causes: prompts and insights then speak about your inventory, not a pharmacy. |

A file with a mistake is refused with a message that says where it is:

```
world is not a valid world:
  - products.rice.base_demand: range [9.0, 3.0] has low > high
```

The full reference is at the top of [`world.py`](world.py). [`examples/worlds/grocery.yaml`](examples/worlds/grocery.yaml) is a worked example with three pools and four tasks, and [`worlds/pharma.yaml`](worlds/pharma.yaml) is the built-in world. More detail: [World files](docs/world-files.md).

**From a GitHub issue.** The easiest way is the [inventory builder](https://bishnuganguly.github.io/InventoryGym/inventory-builder/) ([`docs/inventory-builder/`](docs/inventory-builder/index.html)): add SKUs to a table with an *Add SKU* button, then it opens the issue already filled in. Or open an issue with the **📦 Onboard an inventory** form and answer in plain words (the same questions as the dashboard's Quick builder). The `onboard inventory` workflow checks the answers, commits `inventories/<name>.yaml` to `main` and replies with what it built and a quick score check; if something is wrong, the reply says what, and editing the issue runs it again. Issues from people outside the repository run only after a maintainer adds the `onboarding-approved` label. See [`inventories/`](inventories/README.md).

## Insights

With `--insights`, every disruption is announced 5 to 10 days before it starts. Insights never change what happens; they only tell the policy early.

An insight reads like this, in your products' names and causes, with approximate timing:

> *Planning note: a heat wave is on the way. Sales of ice cream could roughly double in about 7 days and stay high for roughly 2 weeks.*

A stock rule cannot use this text. A policy that understands it can prepare before the shelves show a problem.

## Policies

All policies are in [`policies.py`](policies.py) and run on any world with `eval.py --policy <name>`.

| Policy | What it does |
|---|---|
| `nothing` | Never orders: the floor. |
| `baseline` | An order-up-to rule: stock for the lead time plus 3 safety days. Ignores insights. |
| `baseline_insights` | The baseline plus extra days worked out from the exact events behind the insights. |
| `insights_plan` | An inventory plan from the exact events: covers stock until the next order can arrive, forecasts demand along the announced wave, and respects storage. |
| `oracle` | Perfect foresight of demand and lead times: the ceiling. |
| `llm` | A language model through any OpenAI-compatible API (hosted, or local with Ollama). |
| `llm_insights` | A hybrid: the baseline orders, and the model only reads the insights. |

`baseline_insights`, `insights_plan` and `oracle` read information a policy does not get (the events themselves, or the future). They are references: they show what the insights are worth and how far a score is from the best possible.

**What the insights are worth**, with insights, in the two settings where the disrupted product and the timing are drawn per seed:

| Policy | Pharma world, surprise tasks (50 test seeds × 3 tasks) | Grocery example, `surprise_disruptions` (100 test seeds) |
|---|:---:|:---:|
| "+3 days on every product" (no reading) | 0.879 | 0.939 |
| `baseline` | 0.871 | 0.951 |
| `baseline_insights` | 0.888 | 0.965 |
| Teacher (`insights_plan` in the LLM's answer format) | 0.893 | 0.968 |
| `insights_plan` | 0.898 | 0.969 |
| `oracle` | 0.927 | 0.989 |

Keeping extra stock of everything helps a little where storage is generous and hurts where it is tight. Reading the insights help in both. Results for small LLMs so far, and the measurements behind these references, are in [Results](docs/results.md): no small model has yet shown a reliable gain over a fixed habit, which is what the training below is for.

## Evaluate

```bash
uv run python eval.py --policy insights_plan --insights --episodes 50          # -> results/insights_plan_insights_test_50.jsonl
uv run python eval.py --policy oracle    --insights --episodes 50

# A model behind any OpenAI-compatible endpoint, e.g. a local Ollama server
uv run python eval.py --policy llm --model qwen2.5:3b --base-url http://localhost:11434/v1 \
                      --insights --episodes 10 --save-steps

# Compare two runs seed by seed; with --oracle, also the share of the gap to the oracle closed
uv run python eval.py --compare results/insights_plan_insights_test_50.jsonl results/baseline_test_50.jsonl \
                      --oracle results/oracle_insights_test_50.jsonl
```

- **Seeds are split**: `--split train` uses seeds 0–9,999 and `--split test` 10,000–19,999. Tune and train on train seeds, report test seeds.
- **Comparisons are paired**: the same seed gives every policy the same world, so differences are taken seed by seed, which cancels each seed's luck.
- **Running a model on your own computer** takes one command: see [`local_llm/README.md`](local_llm/README.md).

Details: [Evaluating a policy](docs/evaluation.md).

## Train a small model

Training has two stages, both using the simulator as the judge (no labelled data to collect):

1. **Warm start, supervised.** A teacher (`insights_plan`, answering in the model's own format) plays training episodes; each day gives one example: the model's exact prompt and the teacher's answer.

   ```bash
   uv run python -m training.teacher --seeds 0:300 --out data/teacher_adjust.jsonl   # no GPU, seconds
   ```

2. **GRPO, reinforcement learning.** The model then improves on its own answers: several answers to the same day are played forward in the simulator and the better ones are reinforced ([reward spec](training/REWARD.md)).

[`training/grpo_phi4mini_kaggle.ipynb`](training/grpo_phi4mini_kaggle.ipynb) runs both stages for Phi-4-mini on a free Kaggle GPU and reports the trained model against the base model, the teacher and the other references. Details: [Training](docs/training.md).

Training has not yet been run end to end since the warm start was added, and it currently trains on the pharma world only (see [Status](#status)).

## Server and dashboard

```bash
uv run inventorygym serve
# open http://localhost:8000/dashboard/
```

- **Dashboard** (`/dashboard`, the page the Space opens), in three steps:
  1. **Your inventory**: build your own in the **Quick builder**, in plain words: one row per product (what it sells per day, how many days a delivery takes, whether it needs a fridge, how bad it is to run out), then what should go wrong in the practice runs and how badly. Or start from the pharma world or the grocery example. Fine-tune in tables or in the world file itself, or upload one. Mistakes are explained in place, and a preview shows what a task does and the insights it produces.
  2. **Run an episode**: any task, with or without insights, played by a rule policy, a reference policy or an LLM (your own token, pasted for that run; the server's secrets are never used). Charts redraw every simulated day: the score against the baseline and the oracle on the same episode, storage in use per pool, the insights feed, stock, lead times and orders per product, with the hidden truth in orange.
  3. **Compare policies**: several policies on the same seeds, with intervals and the share of the gap to the oracle each closes.
- **API**: `/reset`, `/step`, `/state`, `/schema`, `/metadata` and a WebSocket, following OpenEnv 0.3. [`client.py`](client.py) is the Python client. Up to 8 policies can hold a session at once (`MAX_CONCURRENT_ENVS`), each with its own episode.
- **Playground** (`/web`): the dashboard is its first tab; the *Playground* tab resets and steps an episode by hand.
- **Docker / Hugging Face Space**: the `Dockerfile` builds the server with the web interface on; the front matter of this file configures the Space.

```python
from server.inventory_environment import InventoryEnvironment
from world import load_world

env = InventoryEnvironment()
obs = env.reset(world=load_world("examples/worlds/grocery.yaml"), task_name="holiday_rush", seed=42, insights=2)
```

Details: [Server, playground and dashboard](docs/server.md).

## Documentation

| | |
|---|---|
| [World files](docs/world-files.md) | Describing your own inventory |
| [The pharma world](docs/pharma-world.md) | The built-in products, storage and its fixed and surprise tasks |
| [What the policy sees and how it answers](docs/observation-and-answers.md) | The report, and how rule policies and LLM policies answer |
| [Scoring](docs/scoring.md) | The daily reward and the episode score |
| [Results](docs/results.md) | Reference policies, what the insights are worth, small LLMs |
| [Evaluating a policy](docs/evaluation.md) | `eval.py` in full |
| [Training](docs/training.md) | The teacher, the GRPO reward, the Kaggle notebook |
| [Server, playground and dashboard](docs/server.md) | Running it as a service, environment variables |
| [`local_llm/README.md`](local_llm/README.md) | A local model with Ollama |

## Project layout

```
InventoryGym/
├── world.py               # World files: the format, loading, building episodes
├── worlds/pharma.yaml     # The built-in pharma world
├── examples/worlds/       # Example worlds to copy (grocery.yaml)
├── models.py              # Data models: observation, action, episode config
├── server/
│   ├── inventory_environment.py   # The simulation
│   ├── app.py                  # OpenEnv server (FastAPI)
│   ├── dashboard.py            # The dashboard: your inventory, run, compare
│   ├── world_wizard.py         # The quick builder: plain words in, a world file out
│   └── world_forms.py          # A world as editable tables, for the dashboard
├── tasks.py               # The pharma task lists, train and test seeds, scoring
├── insights.py                # Insights about a task's disruptions
├── policies.py              # Reference policies and LLM policies
├── inference.py           # Prompts, the report, answer parsing
├── eval.py                # Evaluate and compare policies
├── training/              # Teacher, GRPO reward, probe exam, Kaggle notebook
├── local_llm/             # Run a local model with Ollama
├── client.py              # OpenEnv client
├── cli.py                 # The `inventorygym` command
├── openenv.yaml           # What OpenEnv reads to validate and deploy
├── docs/                  # Detailed documentation
└── tests/                 # The test suite
```

```bash
uv run --extra dev python -m pytest tests     # about a minute
```

## Status

InventoryGym grew out of a pharma cold-chain benchmark, and some parts still show it:

- **Old names still work.** The classes are `InventoryEnvironment`, `InventoryAction` and `InventoryEnvClient`, and the package is `inventorygym`. Their earlier names (`PharmaEnvironment`, `PharmaAction`, `PharmaEnvClient`, `server/my_env_environment.py`) are kept as aliases.
- **Pharma only, for now**: training (`training/`) and the local LLM runner run the pharma world's tasks. `eval.py`, the dashboard, every policy, insights and prompts work on any world.
- **The pharma world keeps its original prompts and insights wording**, so published results and trained models stay valid. Every other world, including an edited copy of `pharma.yaml`, gets prompts and insights written from its file.
- **Not there yet**: a licence file. Until one is added, nobody else has permission to reuse the code.
