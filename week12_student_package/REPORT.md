# Week 12 deployment checkpoint: Causal claims

<!-- Copy this file to REPORT.md. Replace every <fill ...>. Keep the section numbers. About 1,100 to 1,600 words in total is plenty. -->

## 1. Team, roles and contributions
| Member | Role | What I personally did (one line) |
|---|---|---|
| <fill> | Serving lead | <fill> |
| Shannon Kariuki | Cost and cloud lead | Deployed the agent and mcp servers to the cloud |
| Kyle Nguyen | Model lead | Definining the statistical tool that LLMs can call, agent orchestration |
| <Turner Inge> | Agent Integration Lead | Connecting the model, agent loop, MCP server, and application.  |
| Rebecca Jackson | Reliability lead | Completed runbook.md documenting 'Detect, Act, Roll back' for 3 failures  |
| <fill> | Demo and integration lead | <fill> |

## 2. Our project in one page
- What the agent does, and for whom: The agent validates a causal claim by the user by (1) using the statistical tools to analyze the claim, (2) uses context from the dataset to support its findings, and (3) generating a response based on the findings. The agent also uses retrieval from MCP PubMed to benchmark the claim against previous research findings.
- Tools and MCP servers that exist today: The statistical tools include regression analysis, hypothesis testing, and causal inference methods. There is an existing PubMed MCP.
- What works today, and what is still missing: <fill>
- Our biggest unknown: The effectiveness of the agent in real-world scenarios, for example, too complicated dataset, blurring of context when the column names are not clear.

Readiness status (self-reported, not scored; we will start from this table on Dec 3):
| Piece | Status (not started / partly / working) | Where it runs today | Evidence (URL, screenshot name, or command) |
|---|---|---|---|
| Agent loop | <fill> | <fill> | <fill> |
| MCP servers | <fill> | <fill> | <fill> |
| Model access (API or self-hosted) | <fill> | <fill> | <fill> |
| Laptop fallback (same containers, same API) | <fill> | <fill> | <fill> |

## 3. Model decision
Candidates (at least two; you may include a hosted model):
| Candidate | Quality evidence: pass rate on our Week 11 harness (measured), or a published figure with its source | Valid tool calls (n of 20) | Fits? (users at 8k context) | Cost per 1,000 tasks | Licence / data boundary |
|---|---|---|---|---|---|
| <fill> | <fill> | <fill> | <fill> | <fill> | <fill> |
| <fill> | <fill> | <fill> | <fill> | <fill> | <fill> |

Quality after quantization or a smaller model: the toy simulator's quality numbers are a hypothetical sensitivity model, so report a real check instead, either a re-run of your harness on the quantized or smaller model, or a published comparison (name it and mark it external): <fill>
Decision and why: <fill: which model, which gate decided it, what it costs you in quality or money>
What would make us switch: <fill: one measurable trigger>

## 4. Where each piece runs (hosting and model decision)
Our plan for Week 14: your laptop is a thin client; the agent loop, the MCP servers and the model run in the cloud; the backup is the same containers on your laptop against the same API. If your plan differs, say how and why.
| Piece | Where it runs on demo day | Free host or tier we chose | Why (cost, setup time, demo-day risk, where data lives) |
|---|---|---|---|
| Agent loop | <fill> | <fill> | <fill> |
| MCP servers | <fill> | <fill> | <fill> |
| Model | <fill> | <fill> | <fill> |
| Fallback on the laptop | <fill> | <fill> | <fill> |

Request budget for the free tiers we use (from the Free Stack Guide, section 4; read your own dashboards):
| Limit that could stop us | Published cap (and where you read it) | Our need (calls per task x tasks x runs) | Days or runs of headroom |
|---|---|---|---|
| <fill> | <fill> | <fill> | <fill> |
| <fill> | <fill> | <fill> | <fill> |

Capacity check: the pieces we chose fit our own demo load (model memory + KV cache, tokens per second, concurrent requests, free-tier caps; show the arithmetic): <fill>
Cost per 1,000 tasks if we paid: <fill>. Break-even against a hosted API: <fill> tasks per month; we expect <fill>.
Prices and limits came from <fill: pages and the date you looked>.
Decision and why: <fill>
Two different failures, two different recoveries (the laptop copy uses the same API, so it covers only the first):
- The cloud agent or an MCP server is unreachable: we switch to <fill: the laptop containers, one command, same API keys>, in about <fill> seconds.
- The model API is down or rate-limited: we switch to <fill: a second provider, or a small open-weights model running locally, and what quality or speed we give up>, in about <fill> seconds.

## 5. What we measured
Final CONFIG: <fill: paste it>. Why each setting: <fill: which lever fixed which problem; what you tried that did not work>
| Users | p95 TTFT (steady) | Cold-start TTFT | p95 TPOT | Tasks completed | tokens/s | Meets targets? |
|---|---|---|---|---|---|---|
| 10 | <fill> | <fill> | <fill> | <fill> | <fill> | <fill> |
| 100 | <fill> | <fill> | <fill> | <fill> | <fill> | <fill> |
What a cold start costs us (first request after a restart, a scale-up or a cache eviction) and what we do about it on demo day: <fill>
What the toy model leaves out that would matter for our real system: <fill>

## 6. Reliability
Which of our real tools has a side effect, and how will it get an idempotency key? <fill>
Where the runbook is and the three failures it covers: <fill>

## 7. Our Week 14 live demo
- The 20-minute outline (minute by minute): <fill>
- The four questions it answers (what and for whom; which model and environment and why; how fast and how much; what breaks and how we recover): <fill>
- The failure we will plant on purpose (for example: stop the cloud agent and switch to the laptop copy; or cut the model API and switch to the second model), and what the audience should see: <fill>
- Who presents which part: <fill>
- What could go wrong on the day, the fallback, and the date we rehearsed it from a cold start: <fill>
- Local rehearsal log (required): on a clean laptop, starting from nothing running, we ran the one command from deploy/RUN.md and reached a healthy system in <fill> seconds on <fill: date>; we ran the full demo once from the laptop copy on <fill: date>: <fill: what broke, what we fixed>

## 8. Reflection
Two sentences from each member, under your own name: one thing the numbers changed your mind about, and one thing you would do with another week.
- <fill name>: <fill>
- <fill name>: <fill>
- <fill name>: <fill>
- <fill name>: <fill>
