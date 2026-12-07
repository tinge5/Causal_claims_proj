# Week 12 deployment checkpoint: Causal claims

## 1. Team, roles and contributions
| Member | Role | What I personally did (one line) |
|---|---|---|
| Shannon Kariuki | Cost and cloud lead | Deploying the agent and mcp servers to the cloud |
| Kyle Nguyen | Model lead | Defining the statistical tool that LLMs can call, agent orchestration |
| Turner Inge | Agent Integration Lead | Connecting the model, agent loop, MCP server, and application.  |
| Rebecca Jackson | Reliability lead | Tested all three failures on the running system (MCP server down, Gemini errors, PubMed timeout) and wrote runbook.md from the results (found that the agent can claim causation with PubMed down); wrote reliability section in REPORT.md |
| Ally Atkins | Demo and integration lead | Set up and tested the statistics and PubMed MCP servers and the NHANES dataset they analyze; wrote RUN.md, and planned the Week 14 demo |

## 2. Our project in one page
- What the agent does, and for whom: The agent checks a causal health claim, such as "obesity causes type 2 diabetes," for students, health journalists, and early-stage researchers. It tests the claim on a real dataset with statistical tools that adjust for confounders, compares the result with published research from PubMed, and reports how strong the evidence is and whether it shows causation or only association, citing only what the tools returned.
- Tools and MCP servers that exist today: Two MCP servers of our own, both stateless and read-only. The statistics server has five tools (list_datasets, describe_dataset, correlation, compare_groups, regression) over a CDC NHANES 2017-2018 file of 5,569 US adults. The PubMed server has two tools (search_pubmed, get_abstracts) on NCBI's free E-utilities API; it replaced the hosted Apify server, so the same container can run on a laptop as a fallback.
- What works today, and what is still missing: As of 12/01, the whole pipeline runs on a laptop. Both MCP servers run in Docker and pass our smoke test (7 of 7 tools), and the agent answers end to end in a median of 7 seconds, with every number matching our tools and every PubMed ID a real paper. It passed 8 of 10 test questions, then 10 of 10 after two prompt fixes (same questions, so optimistic). On Dec 2: 6/10 with a forced tool order added to the agent (coffee and medication questions ran out of calls), 9/10 after we removed it. Missing: a web address for the agent, the agent container, cloud deployment and a second model.
- Our biggest unknown: whether the model weighs evidence correctly. Its numbers always match the tools, but its verdicts can overreach. Asked whether smoking raises blood pressure, it first called the link causal from one Mendelian-randomization paper although its own adjusted systolic result was not significant (+1.1 mmHg, p = 0.08), then leaned on the one adjustment that was significant. After two prompt rules it called the evidence insufficient. Our first 10-question run still called two associations causal (a weak BMI–blood pressure correlation, r = 0.13, and lifestyle trials that combined diet with exercise); the rerun with our final prompt called both associations, but still named three papers without PubMed IDs, so we cannot yet confirm that every literature claim comes from a paper the agent read.

Readiness status (self-reported, not scored; we will start from this table on Dec 3):
| Piece | Status (not started / partly / working) | Where it runs today | Evidence (URL, screenshot name, or command) |
|---|---|---|---|
| Agent loop | working on the laptop (command line); not in the cloud yet | Laptop | `python server.py "Does obesity cause type 2 diabetes?"` answered correctly in 6.9 seconds; test set 8 of 10, then 10 of 10 after two prompt fixes (12/01); 9/10 on the current agent (12/02) |
| MCP servers | working on the laptop, not in cloud yet | Laptop, Docker: localhost:8001 (statistics), localhost:8002 (PubMed) | `docker compose ps` shows both healthy; `python mcp_servers/smoke_test.py` prints ALL PASSED (7 of 7) |
| Model access (API or self-hosted) | working | Gemini API, gemini-3.5-flash-lite | both demo questions answered on 12/01 |
| Laptop fallback (same containers, same API) | partly: MCP server containers start with `docker compose up --build --wait`; agent container not yet | Laptop, Docker | `docker compose up --build --wait` to smoke test ALL PASSED in 12 s (12/01) |

## 3. Model decision
Candidates (at least two; you may include a hosted model):
| Candidate | Quality evidence: pass rate on our Week 11 harness (measured), or a published figure with its source | Valid tool calls (n of 20) | Fits? (users at 8k context) | Cost per 1,000 tasks | Licence / data boundary |
|---|---|---|---|---|---|
| gemini-3.5-flash-lite (our choice) | 9/10 on our 10-question test, Dec 2 | 57 of 57 | Hosted; free tier ~10/min, ~500/day | $8.37 ($0.30/$2.50 per M tokens); $0 on free tier | Google may use free-tier prompts; our data is public |
| gemini-3.8-flash | 2/10, same test, Dec 2 (7 hit the 10-call limit) | 88 of 88 | Hosted | $16.42 ($0.75/$3.75); $0 on free tier | Same as above |
| Qwen3 8B via Ollama (planned backup) | Not measured | Not measured | 1 user, ~8 GB at 4-bit (Free Stack Guide) | $0 (laptop) | Apache 2.0; data stays local |

Quality after quantization or a smaller model: the toy simulator's quality numbers are a hypothetical sensitivity model, so report a real check instead, either a re-run of your harness on the quantized or smaller model, or a published comparison (name it and mark it external): hosted models, so not testable directly. Smaller vs larger on the same test: flash-lite 9/10, 3.8-flash 2/10.

Decision and why: gemini-3.5-flash-lite: 9/10 vs 2/10, median 7 s vs 45 s, $8.37 vs $16.42 per 1,000 tasks if paid. Trade-off: verdicts sometimes overreach (its one failure called diet-plus-exercise trials proof that exercise alone causes the effect); prompt rules limit this.

What would make us switch: flash-lite below 9/10 after a change, or another model scoring higher on the same test. 3.8-flash lost 7 questions to the 10-call limit, so we retest it only if that limit changes.

## 4. Where each piece runs (hosting and model decision)
Our plan for Week 14: We follow the recommended layout: thin laptop client, everything else in the cloud, the same containers on the laptop as backup.
| Piece | Where it runs on demo day | Free host or tier we chose | Why (cost, setup time, demo-day risk, where data lives) |
|---|---|---|---|
| Agent loop | Cloud container (planned) | Azure Container Apps (Azure for Students)/Google Cloud Run | Free grant, no card; same image runs on the laptop; warm up before the demo |
| MCP servers | Two cloud containers, one image (planned) | Same | Stateless and read-only; NHANES file ships in the image |
| Model | Gemini API | Free tier, gemini-3.5-flash-lite | No GPU, minutes to set up; our data is public |
| Laptop fallback | Same containers, Docker Compose | Local | Healthy in 12 s; same Gemini key, so it covers cloud failures only |

Request budget for the free tiers we use (from the Free Stack Guide, section 4; read your own dashboards):
| Limit that could stop us | Published cap (and where you read it) | Our need (calls per task x tasks x runs) | Days or runs of headroom |
|---|---|---|---|
| Gemini free tier, flash-lite | ~10/min, ~500/day (AI Studio rate-limit page, Dec 2, 2026) | 67 calls per 10-question run (measured); demo ~34 (5 questions) | ~7 runs/day; no full tests on demo day |
| NCBI E-utilities | 3 requests/s without a key (NCBI docs, Dec 1, 2026) | ~3 per question | No daily cap; server spaces requests 0.34 s |
| Azure Container Apps grant (planned) | 180,000 vCPU-s and 2M requests/month (Microsoft Learn, Dec 1, 2026) | ~4,200 vCPU-s/month (200 tasks x 7 s x 3 apps) | Over 40x |

Capacity check: the pieces we chose fit our own demo load (model memory + KV cache, tokens per second, concurrent requests, free-tier caps; show the arithmetic): the model is hosted, so memory and KV cache are Google's concern. One question = 6.7 model calls on average (max 10) in a median 7 s, so it fits the 10/min limit; we wait a minute between questions. Tools take 0.01–0.03 s (statistics) and 0.4–1.6 s (PubMed), so one small container per server is enough.
Cost per 1,000 tasks if we paid: $8.37 (course 12-step task profile). Break-even against a hosted API: ~686,000 tasks/month (2 GPUs x $3.99/h x 720 h = $5,746); we expect ~200 ($0 on the free tier).
Prices and limits came from AI Studio's pricing page (Dec 1; 3.8-flash Dec 2, 2026), AI Studio's rate-limit page (Dec 2), NCBI's E-utilities docs and Microsoft Learn's Container Apps billing page (Dec 1); the GPU price is from the course price sheet.
Decision and why: hosted model plus containers. At ~200 tasks/month the API is far cheaper than a GPU, our data is public, and the same images run in the cloud and on the laptop.
Two different failures, two different recoveries (the laptop copy uses the same API, so it covers only the first):
- The cloud agent or an MCP server is unreachable: we switch to laptop containers via `docker compose up --build --wait`, same .env, in about 12 seconds (measured on 12/01).
- The model API is down or rate-limited: we switch to Qwen3 8B via Ollama (planned; not built or timed; lower quality). gemini-3.8-flash is not a usable fallback yet (2/10, 45 s median).

## 5. What we measured
Final CONFIG: `{"batching": "continuous", "max_batch": 32, "prefix_cache": True, "weight_bits": 8, "kv_bits": 8, "replicas": 2}`. Why each setting: the starter default (static batching, batch 8, no prefix cache, 16-bit, 1 replica) missed every target. We added one setting at a time, then removed each from the final CONFIG:
- Prefix cache (biggest lever): each 12-step task resends a growing prompt; without the cache both loads fail (100 users: TPOT 277 ms, 16 tasks).
- Continuous batching and batch 32 fixed queueing at 100 users (static batching: TTFT 7.1 s; batch 8: 3.2 s).
- Two replicas fixed the 100-user load (one replica: TTFT 2.87 s, 200 tasks; two: 0.596 s, 444 tasks).
- 8-bit weights and KV speed up decoding, since each step reads all weights plus the KV cache. They are not required with two replicas (16-bit still passes) but add headroom, and they need a harness pass rate of at least 0.87 (ours 0.9).
- Did not help alone: continuous batching with batch 8 and no cache raised 10-user TPOT from 7 to 132 ms, because each new request's full prefill stalls the others.

| Users | p95 TTFT (steady) | Cold-start TTFT | p95 TPOT | Tasks completed | tokens/s | Meets targets? |
|---|---|---|---|---|---|---|
| 10 | 0.035 s | 0.128 s | 3 ms | 132 | 1,891.9 | Yes |
| 100 | 0.596 s | 0.128 s | 22 ms | 444 | 6,853.8 | Yes |

What a cold start costs us (first request after a restart, a scale-up or a cache eviction) and what we do about it on demo day: in the toy, requests before the cache warms prefill the whole prompt, so cold-start TTFT is 0.128 s against a 0.02 s p50 at 10 users, well under target. Our real system has no model to load. On the laptop, starting both MCP containers from nothing to a passing smoke test took 12 s (Dec 1, with Docker's build cache); in the cloud, a container that scaled to zero must also start (we will time this once deployed), and each question opens new MCP connections. On demo day we send the cloud agent a warm-up question 10 minutes before our slot and build the laptop images the night before.

What the toy model leaves out that would matter for our real system: we call a hosted API, so batching, caching and quantization are the provider's choices. The toy also leaves out API latency and rate limits (the free-tier daily cap is our real limit), a variable number of steps per task, real tool time (PubMed calls took 0.4 to 1.5 s and once returned a 429 that our retry handled), container cold starts, and answer quality.

## 6. Reliability
Which of our real tools has a side effect, and how will it get an idempotency key? None. All seven tools only read data (statistics on a CSV inside the container, and PubMed searches), so retrying is safe and no key is needed; the PubMed server already retries busy (429), server-error and connection failures, up to 3 tries. However, when search_pubmed timed out in our test, the model called it 3 times in total at 30 s each (about 90 s and 2 extra Gemini calls), and every rerun of a question uses about 7 of our roughly 500 daily Gemini calls, so the runbook allows one rerun. Gemini calls themselves are not retried: one error ends the run. If we add a tool that writes, such as saving a report, its key will come from make_key(run_id, step), with one run per question and the step being the loop round.

Where the runbook is and the three failures it covers: deploy/runbook.md covers (1) an MCP server is unreachable, (2) the Gemini API is down or rate-limited, and (3) a PubMed tool times out. We tested each on Dec 2, 2026: stopping the PubMed container (recovered in 7 s with `docker compose up --wait`), no internet, a bad API key and a wrong model name (each gives a distinct error and exit code 1), and pausing the PubMed container mid-run (30 s timeouts, recovered with a passing smoke test). Not tested: a real Gemini rate limit or outage, and the 120 s Gemini timeout. The main finding is that tool failures do not crash the agent but are easy to miss: with PubMed down, it still answered "supported, causal" without citing a paper, and a PubMed timeout exits with code 0, so the only sign is the "Evidence/tool limitations" line at the end.

## 7. Our Week 14 live demo
- The 20-minute outline (minute by minute): 
   - 0–1 min: problem and audience (Ally)
   - 1–3 min: Architecture and deployment; show no local containers running and open the cloud agent on a phone (Shannon)
   - 3–5 min: Two demo questions, 60 s apart (Gemini free tier): "Is higher BMI linked to higher systolic blood pressure?" (our estimate next to a paper's) and "Does vigorous exercise lower the risk of diabetes?" (adjusting weakens the effect by about 45%). Show tool trace (Turner, Ally)
   - 5–8 min: Complete the instructor's two tasks (Kyle)
   - 8–10 min: Failure drill: cloud outage, failover to laptop, recovery in under 2 minutes (Rebecca, Shannon)
   - 10–13 min: Results: accuracy, task time, and cost (Kyle, Shannon)
   - 13–15 min: Next steps and cloud status check (Ally)
   - 15-18 min: Instructor questions (all)
   - 18-20 min: Buffer; backup question "Does smoking raise blood pressure?" if time allows (all)

- The four questions it answers:

1. What does it do, and for whom?
Verifies causal health claims using datasets and published research for students, journalists, and early-stage researchers. 

2. What model and environment does it use?
gemini-3.5-flash-lite on the Gemini free tier (3.8-flash measured as the alternative). Agent and MCP servers on Azure (planned), with the same containers on the laptop as backup; Qwen3 8B via Ollama planned as the backup model.

3. How fast and how much does it cost?
Median response time: 7 seconds (range 1-11 seconds) on the laptop setup. Estimated cost: $8.37 per 1,000 tasks.

4. How does it recover from failures?
If the cloud agent fails, we switch to laptop containers, one command (12 seconds). If the model API fails, we switch to the Qwen3 8B via Ollama (planned, not built).

- The failure we will plant on purpose (for example: stop the cloud agent and switch to the laptop copy; or cut the model API and switch to the second model), and what the audience should see: 
We stop the cloud agent, so the phone request fails. We run `docker compose up --build --wait` on the laptop and ask the same question with `python server.py`; the audience sees the same tool trace and answer. The laptop web page and the backup-model switch are planned.

- Who presents which part: 
   - Ally: opening, example, wrap-up, runs the laptop
   - Turner: agent loop and tool trace
   - Shannon: architecture, cloud and cost
   - Kyle: model, test results, instructor tasks
   - Rebecca: failure card and runbook.

- What could go wrong on the day, the fallback, and the date we rehearsed it from a cold start: 
   - no Wi-Fi, so we use a phone hotspot
   - Gemini cap used up, so we run no tests on demo day and keep the backup model ready
   - slow cloud start, so we warm it up 10 minutes before
   - PubMed down, so the agent answers from the dataset and lists the gap
   - slow laptop start, so we build images the night before. 
   
Cold-start rehearsal: Dec 1, 2026 (12 s).

- Local rehearsal log (required): 
Dec 1, 2026: from nothing running to healthy in 12 s with the one command in deploy/RUN.md; from that laptop copy, both demo questions answered in 6.9 s and 11.2 s. Prompt fixes (citations, evidence weighting, plain text) raised our test from 8/10 to 10/10. Dec 2 rerun on the current agent: 9/10 (flash-lite), 2/10 (3.8-flash).

## 8. Reflection
Two sentences from each member, under your own name: one thing the numbers changed your mind about, and one thing you would do with another week.
- Shannon Kariuki A result that surprised me was that the 8-bit configuration maintained a quality score of 0.890. Two replicas were needed to achieve the latency target. For next week, I will be deploying the agent and mcp servers to Google Cloud Run or Azure Container Apps and compare real-world latency and MCP tool perfomance.
- Turner Inge: Our rerun scored Gemini 3.5 Flash-Lite 9/10 and Gemini 3.8 Flash 2/10, which changed my mind about assuming the newest model would be the most reliable; 3.8 also repeatedly returned 503 errors. With another week, I would automate a preflight and fallback test so we choose a model that’s both available and works reliably with our tools.
- Kyle Nguyen: The task this week for CONFIG is pretty interesting since it is nearly impossible to use only 1 replica to pass the 10 and 100 users test, even when we adjust the precision to 4 bits. For the next week, I will add some more tests, such attritions, propensity score model for treatment assignments.
- Rebecca Jackson: I initially expected outages and MCP errors to crash the agent, but in testing errors that didn't crash were still harmful: with PubMed down it still answered "supported, causal" without citing a paper, and a PubMed timeout exited as if nothing were wrong, so a reader who missed the limitation line could take it as a backed-up claim. With another week I would make the agent give "insufficient evidence" and a non-zero exit code whenever it read no papers, so a missing tool cannot look like a confident answer.
- Ally Atkins: I assumed a big dataset would make claims clear-cut, but smoking's effect on blood pressure flipped sign once we adjusted for age, sex and BMI. With another week I would add NHANES survey weights so our results describe US adults, not just our sample.
