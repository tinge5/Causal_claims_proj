# Week 12 deployment checkpoint: Causal claims

## 1. Team, roles and contributions
| Member | Role | What I personally did (one line) |
|---|---|---|
| Shannon Kariuki | Cost and cloud lead | Deployed the agent and mcp servers to the cloud |
| Kyle Nguyen | Model lead | Defining the statistical tool that LLMs can call, agent orchestration |
| Turner Inge | Agent Integration Lead | Connecting the model, agent loop, MCP server, and application.  |
| Rebecca Jackson | Reliability lead | Completed runbook.md documenting 'Detect, Act, Roll back' for 3 failures  |
| Ally Atkins | Demo and integration lead | Set up and tested the statistics and PubMed MCP servers and the NHANES dataset they analyze; wrote RUN.md, and planned the Week 14 demo |

## 2. Our project in one page
- What the agent does, and for whom: The agent checks a causal health claim, such as "obesity causes type 2 diabetes," for students, health journalists, and early-stage researchers. It tests the claim on a real dataset with statistical tools that adjust for confounders, compares the result with published research from PubMed, and reports how strong the evidence is and whether it shows causation or only association, citing only what the tools returned.
- Tools and MCP servers that exist today: Two MCP servers of our own, both stateless and read-only. The statistics server has five tools (list_datasets, describe_dataset, correlation, compare_groups, regression) over a CDC NHANES 2017-2018 file of 5,569 US adults. The PubMed server has two tools (search_pubmed, get_abstracts) on NCBI's free E-utilities API; it replaced the hosted Apify server, so the same container can run on a laptop as a fallback.
- What works today, and what is still missing: As of 12/01, the whole pipeline runs on a laptop. Both MCP servers run in Docker and pass our smoke test (7 of 7 tools), and the agent answers end to end in a median of 7 seconds, with every number matching our tools and every PubMed ID a real paper. It passed 8 of 10 test questions, then 10 of 10 after two prompt fixes (same questions, so optimistic). Missing: a web address for the agent, the agent container, cloud deployment and a second model.
- Our biggest unknown: whether the model weighs evidence correctly. Its numbers always match the tools, but its verdicts can overreach. Asked whether smoking raises blood pressure, it first called the link causal from one Mendelian-randomization paper although its own adjusted systolic result was not significant (+1.1 mmHg, p = 0.08), then leaned on the one adjustment that was significant. After two prompt rules it called the evidence insufficient. Our first 10-question run still called two associations causal (a weak BMI–blood pressure correlation, r = 0.13, and lifestyle trials that combined diet with exercise); the rerun with our final prompt called both associations, but still named three papers without PubMed IDs, so we cannot yet confirm that every literature claim comes from a paper the agent read.

Readiness status (self-reported, not scored; we will start from this table on Dec 3):
| Piece | Status (not started / partly / working) | Where it runs today | Evidence (URL, screenshot name, or command) |
|---|---|---|---|
| Agent loop | working on the laptop (command line); not in the cloud yet | Laptop | `python server.py "Does obesity cause type 2 diabetes?"` answered correctly in 6.9 seconds; test set 8 of 10, then 10 of 10 after two prompt fixes (12/01) |
| MCP servers | working on the laptop, not in cloud yet | Laptop, Docker: localhost:8001 (statistics), localhost:8002 (PubMed) | `docker compose ps` shows both healthy; `python mcp_servers/smoke_test.py` prints ALL PASSED (7 of 7) |
| Model access (API or self-hosted) | working | Gemini API free tier, gemini-3.5-flash-lite | both demo questions answered on 12/01 |
| Laptop fallback (same containers, same API) | partly: MCP server containers start with `docker compose up --build --wait`; agent container not yet | Laptop, Docker | `docker compose up --build --wait` to smoke test ALL PASSED in 12 s (12/01) |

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
Final CONFIG: `{"batching": "continuous", "max_batch": 32, "prefix_cache": True, "weight_bits": 8, "kv_bits": 8, "replicas": 2}`. Why each setting: the starter default (static batching, batch 8, no prefix cache, 16-bit, 1 replica) missed every target. We added one setting at a time, then removed each from the final CONFIG:
- Prefix cache (biggest lever): each 12-step task resends a growing prompt; without the cache both loads fail (100 users: TPOT 277 ms, 16 tasks).
- Continuous batching and batch 32 fixed queueing at 100 users (static batching: TTFT 7.1 s; batch 8: 3.2 s).
- Two replicas fixed the 100-user load (one replica: TTFT 2.87 s, 200 tasks; two: 0.596 s, 444 tasks).
- 8-bit weights and KV speed up decoding, since each step reads all weights plus the KV cache. They are not required with two replicas (16-bit still passes) but add headroom, and they need a harness pass rate of at least 0.87.
- Did not help alone: continuous batching with batch 8 and no cache raised 10-user TPOT from 7 to 132 ms, because each new request's full prefill stalls the others.

| Users | p95 TTFT (steady) | Cold-start TTFT | p95 TPOT | Tasks completed | tokens/s | Meets targets? |
|---|---|---|---|---|---|---|
| 10 | 0.035 s | 0.128 s | 3 ms | 132 | 1,891.9 | Yes |
| 100 | 0.596 s | 0.128 s | 22 ms | 444 | 6,853.8 | Yes |

What a cold start costs us (first request after a restart, a scale-up or a cache eviction) and what we do about it on demo day: in the toy, requests before the cache warms prefill the whole prompt, so cold-start TTFT is 0.128 s against a 0.02 s p50 at 10 users, well under target. Our real system has no model to load. On the laptop, starting both MCP containers from nothing to a passing smoke test took 12 s (Dec 1, with Docker's build cache); in the cloud, a container that scaled to zero must also start (we will time this once deployed), and each question opens new MCP connections. On demo day we send the cloud agent a warm-up question 10 minutes before our slot and build the laptop images the night before.

What the toy model leaves out that would matter for our real system: we call a hosted API, so batching, caching and quantization are the provider's choices. The toy also leaves out API latency and rate limits (the free-tier daily cap is our real limit), a variable number of steps per task, real tool time (PubMed calls took 0.4 to 1.5 s and once returned a 429 that our retry handled), container cold starts, and answer quality.

## 6. Reliability
Which of our real tools has a side effect, and how will it get an idempotency key? None. All seven tools only read data (statistics on a CSV inside the container, and PubMed searches), so retrying is safe and no key is needed; the PubMed server already retries busy (429) and server-error answers. If we add a tool that writes, such as saving a report, its key will come from make_key(run_id, step).

Where the runbook is and the three failures it covers: deploy/runbook.md covers (1) an MCP server is unreachable, (2) the Gemini API is down or rate-limited, and (3) a PubMed tool times out.

## 7. Our Week 14 live demo
- The 20-minute outline (minute by minute): 0–1, problem and audience (Ally). 1–3, where each piece runs; `docker ps` shows nothing on the laptop; open the agent on a phone (Shannon). 3–5, our example, "Does obesity cause type 2 diabetes?", with each tool call shown (Turner, Ally). 5–8, the instructor's two tasks (Kyle). 8–10, the failure card: spot it on /health, switch, finish within 2 minutes (Rebecca, Shannon). 10–13, numbers: tests passed, time per task, cost per 1,000 tasks (Kyle, Shannon). 13–15, next change, and show the cloud agent is still up (Ally). 15–20, questions.
- The four questions it answers (what and for whom; which model and environment and why; how fast and how much; what breaks and how we recover): (1) It checks causal health claims against data and research, for students, journalists and early-stage researchers. (2) gemini-3.5-flash-lite on the Gemini free tier; the agent and MCP servers run in containers on Azure (planned, not deployed yet), with the same containers on a laptop as backup and a small local model on the laptop (planned: Qwen3 8B through Ollama) as the backup model. (3) A median of 7 s per question on the laptop setup (1 to 11 s across our runs); $8.37 per 1,000 tasks if we paid (Gemini 3.5 Flash-Lite at $0.30/$2.50 per million tokens, Google AI Studio pricing page, Dec 1, 2026). (4) If the cloud is down we start the laptop containers; if the model API is down we switch to the local backup model.
- The failure we will plant on purpose (for example: stop the cloud agent and switch to the laptop copy; or cut the model API and switch to the second model), and what the audience should see: we stop the cloud agent mid-demo. The phone request fails and /health stops answering; we run `docker compose up` on the laptop and ask the same question at http://localhost:8080, getting the same tool calls and answer. We also rehearse the switch to the local backup model.
- Who presents which part: Ally: opening, example, wrap-up, runs the laptop. Turner: agent loop and tool trace. Shannon: architecture, cloud and cost. Kyle: model, test results, instructor tasks. Rebecca: failure card and runbook.
- What could go wrong on the day, the fallback, and the date we rehearsed it from a cold start: no Wi-Fi, so we use a phone hotspot; Gemini cap used up, so we run no tests on demo day and keep the backup model ready; slow cloud start, so we warm it up 10 minutes before; PubMed down, so the agent answers from the dataset and lists the gap; slow laptop start, so we build images the night before. Cold-start rehearsal: Dec 1, 2026 (12 s).
- Local rehearsal log (required): on a clean laptop, starting from nothing running, we ran the one command from deploy/RUN.md and reached a healthy system in 12 seconds on Dec 1, 2026 (with Docker's build cache); we ran both demo questions from the laptop copy on Dec 1, 2026 (a full demo with a failure drill is planned before Dec 10). The first answer's numbers and citation were correct, but it used LaTeX formatting and claimed Mendelian-randomization support it had not read; the smoking answer called the link causal from a single paper although our own systolic result was not significant. We added rules to the system prompt (plain text, cite only papers that were read, weigh the dataset and papers together). A rerun then stopped claiming causation and cited a real study, but based its verdict on the one adjustment that made the result significant, so we added a rule to call such results weak. With those rules the agent passed 8 of 10 test questions; two more rules (say when the dataset lacks the variables, and give a PubMed ID for every paper) brought a rerun of the same questions to 10 of 10.

## 8. Reflection
Two sentences from each member, under your own name: one thing the numbers changed your mind about, and one thing you would do with another week.
- <fill name>: <fill>
- <fill name>: <fill>
- <fill name>: <fill>
- <fill name>: <fill>
- Ally Atkins: I assumed a big dataset would make claims clear-cut, but smoking's effect on blood pressure flipped sign once we adjusted for age, sex and BMI. With another week I would add NHANES survey weights so our results describe US adults, not just our sample.
