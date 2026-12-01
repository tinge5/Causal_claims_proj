# Week 12 Deployment Checkpoint: starter package

**This is a take-home checkpoint, done in your group of 4 or 5.** Plan on about 3 hours per person. Nothing here needs a GPU, an API key or the network: the serving "model" is a deterministic toy, so every laptop gives the same numbers.

Due: Wednesday, Dec 2, 11:59 pm. There is no class on Thanksgiving (Nov 26). On Dec 3 the instructor meets every group in an open session and starts from your report; on Dec 10 you demo live. One submission per group.

## What is in this folder

| File | What it is | Do you edit it? |
|---|---|---|
| `deploy_lab.py` | Your starter: CONFIG, CHOICE, GROUP and TODOs 1 to 6b | Yes |
| `toyserve.py`, `shop.py` | Provided simulators (serving and a flaky bookstore) | No |
| `selfcheck.py` | Runs all checks and writes `week12_selfcheck_report.txt` | No |
| `REPORT_template.md` | Copy to `REPORT.md` and fill in (Parts D, E, F) | Yes (copy) |
| `deploy/RUN.md`, `deploy/runbook.md` | Short run guide and failure runbook templates | Yes |
| `price_sheet.csv` | Illustrative prices for the cost calculators | Read only |

## Suggested roles (rotate if you like)

Serving lead (TODO 1, 2, CONFIG) · Cost and cloud lead (TODO 3 to 5, environment) · Model lead (model choice, quality) · Reliability lead (TODO 6, runbook) · Demo and integration lead (RUN.md, REPORT, Week 14 plan). Everyone reads the whole report.

## Steps

0. Rehearse early: from a clean laptop run the one command in `deploy/RUN.md`, time how long it takes to be healthy, and write that and the date in the report (section 7). Do this before the last evening.
1. Read the Free Stack Guide. `pip install -r requirements.txt`, then `python toyserve.py` once to produce `loadtest_results.json` for your CONFIG.
2. Fill in GROUP (4 or 5 real names and roles) and the TODOs in `deploy_lab.py`.
3. Run `python selfcheck.py` as often as you like. It tells you what is missing.
4. Copy `REPORT_template.md` to `REPORT.md` and answer every section with your own numbers, including the readiness table in section 2 (self-reported, not scored).
5. Zip `deploy_lab.py`, `REPORT.md`, `deploy/`, `loadtest_results.json` and `week12_selfcheck_report.txt`. Do not include `toyserve.py`, `shop.py` or `selfcheck.py`.

## What counts as core and what is the stretch

Core (everything the self-check and rubric score): the calculators, the tuned CONFIG, idempotent orders, RUN.md, the runbook and the report. Stretch: deploying your real agent and MCP servers to a free cloud host. Please try it, and record in the readiness table how far you got; partial progress is fine and is not graded.

## Hints per TODO

- TODO 1 (`kv_bytes_per_token`): two tensors (K and V) per layer, per KV head, per head dimension, times bytes per value.
- TODO 2 (`max_users`): memory left after weights and the reserve, divided by the KV bytes one user needs at that context length. Round down.
- TODO 3 (`api_cost_per_1k_tasks`): prices are per million tokens. Fresh prompt tokens, discounted cached tokens and output tokens each have their own price.
- TODO 4 (`gpu_cost_per_1k_tasks`): you pay for the whole hour, busy or not, so divide by the tasks actually served.
- TODO 5 (`breakeven_tasks_per_month`): monthly GPU bill divided by API cost per task.
- TODO 6 (`make_key`, `place_order`): same step in the same run must give the same key; if a key was seen, return the stored result instead of charging again.
- CONFIG: try continuous batching first, then prefix caching, then quantization, and re-run `toyserve.py` after each change. Use the fewest replicas that meet both targets.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `NotImplementedError` | A TODO is still empty; that is expected until you fill it |
| B2 says results file is stale | You changed CONFIG but did not re-run `python toyserve.py` |
| B5 fails after quantizing | The simulator's hypothetical quality model says weights or KV at too few bits dropped quality under 0.86; back off one step (your report must also give a real quality check) |
| B3 or B4 fails | Latency or completed-task count misses the target: batching mode, batch size, prefix caching or replica count is too small for that load. A setup that answers fast but finishes few tasks fails too |
| B6 fails | A smaller replica count already meets every target with your other settings; try one fewer |
| C1 shows duplicate charges (checks retries one after another; real stores also need an atomic write for simultaneous retries) | `place_order` does not store and reuse the result for a seen key |
| Names flagged | GROUP must have 4 or 5 real names, not placeholders |

Academic honesty: groups may discuss ideas across groups, but code and report text must be your own. Identical submissions are flagged automatically.
