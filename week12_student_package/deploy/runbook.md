# Runbook: three things that will break

Write each entry so that a teammate who has never seen the system can act at 2 a.m. Pick failures that are real for YOUR system
(a tool times out, the model server runs out of memory, the API rate-limits you, a cold start, a bad prompt release...).

The first two entries are required. Failure 1 is "the cloud agent or an MCP server is unreachable" (recovery: the laptop containers). Failure 2 is "the model API is down or rate-limited" (the laptop containers use the same API, so they do not help; say what does). Failure 3 is your choice.

## Failure 1: An MCP server is unreachable
Detect: The app does not crash. Right after "Connecting to MCP servers..." it prints "MCP server pubmed unavailable: server unreachable" (or "statistics"), then "MCP servers connected:" lists only the server that is still up, and the answer ends with "Evidence/tool limitations: - MCP server pubmed unavailable: server unreachable". Confirm with `docker compose ps` (the service is missing or not healthy) and `curl -s localhost:8002/health; echo " exit=$?"` (port 8001 for statistics); exit=7 means nothing is answering. Warning: the agent still gives a confident verdict. With PubMed down (tested Dec 2, 2026) it answered "Verdict: supported, causal" and described "an extensive body of published research" without citing one PubMed ID. Do not use any answer that has this limitation line.

Act: From the repo root, with Docker Desktop running and .env filled in (GEMINI_API_KEY, NCBI_EMAIL), run `docker compose up --wait`, then `python mcp_servers/smoke_test.py`. It is fixed when the smoke test prints ALL PASSED and `python server.py "Does smoking cause lung cancer?"` prints "MCP servers connected: statistics, pubmed" and an answer with PubMed IDs and no limitation section. Measured Dec 2, 2026: 7 s from a stopped PubMed container to healthy (images already built). The first build on a new machine takes several minutes, so build the night before the demo. Once the cloud copy is deployed, this same command is the cloud-to-laptop failover, with MCP_SERVERS_JSON pointing at localhost (as in .env.example).

Roll back: If the server fails after a settings change, restore MCP_SERVERS_JSON from .env.example and rerun the Act steps. If it fails after a code change, return to the last commit that passed the smoke test, rebuild with `docker compose up --build --wait`, and rerun the smoke test. Restart time measured: 7 s.

## Failure 2: The Gemini API is down or rate-limited
Detect: The app stops without an answer and exits with code 1 (`echo $?` prints 1). "MCP servers connected: statistics, pubmed" still appears, because the MCP servers are local; the failure usually comes at the first "Waiting for Gemini response" line, but a rate limit can stop the run at any later round, after some tools have already run. The last line of the output starts with "agent.AgentError: Gemini request failed:", and the text after it gives the cause. Tested Dec 2, 2026:
- No internet: "[Errno 8] nodename nor servname provided, or not known". The computer cannot reach Google, so check Wi-Fi first.
- Bad or revoked key: "400 INVALID_ARGUMENT ... API key not valid ... API_KEY_INVALID". This is our key, not a Gemini outage.
- Wrong model name: "404 NOT_FOUND ... models/<name> is not found". This is a settings error (see Roll back).

Not tested: a rate limit, which we expect to show a 429 error such as RESOURCE_EXHAUSTED, and Gemini being down, which we expect to show a 5xx error. "Gemini request timed out." appears after 120 seconds with no reply (from agent.py; not tested). The agent does not retry Gemini calls, so a single error ends the run. "Set GEMINI_API_KEY or GOOGLE_API_KEY" means the key is missing from .env.

Act: Act on the cause shown in the error.
- No internet: reconnect, or use a phone hotspot.
- API_KEY_INVALID: create a new key in Google AI Studio (aistudio.google.com, Get API key) and paste it into GEMINI_API_KEY in .env.
- 429 (rate limit): for the per-minute limit (about 10 requests per minute), wait 60 seconds and run the question once. For the daily limit (about 500 requests per day), there is no fix that day; each question uses about 7 requests, so do not keep retrying.
- 5xx or timeout: Gemini is having problems. Wait a few minutes and try once more.

It is fixed when `python server.py "Does smoking cause lung cancer?"` prints an answer and exits with code 0. The laptop containers do not help here, because they use the same Gemini key. There is no working backup model: gemini-3.8-flash is not usable (2 out of 10 on our test), and Qwen3 8B via Ollama is planned but not built or tested.

Roll back: If the error started after a settings change (a 404 NOT_FOUND for the model, or API_KEY_INVALID after editing .env), restore GEMINI_MODEL=gemini-3.5-flash-lite from .env.example, or the last working key, and run the question again. Tested Dec 2, 2026 with a wrong model name: the error is clear, and the fix takes effect on the next run with no restart. If it started after a code change to agent.py, return to the last commit that answered our test questions. If Gemini itself is down, there is nothing to undo; run the question again once Gemini is working.

## Failure 3: A PubMed tool times out
Detect: The run pauses for 30 seconds after "Calling MCP tool: search_pubmed" (or get_abstracts), then prints "MCP tool search_pubmed on pubmed timed out." and "MCP tool failed: search_pubmed". The app does not crash and exits with code 0, so the exit code looks normal; the only sign is "Evidence/tool limitations: - MCP tool search_pubmed on pubmed timed out." at the end of the answer. Tested Dec 2, 2026 by pausing the PubMed container mid-run (`docker compose pause pubmed-mcp`): the model called search_pubmed 3 times, each waiting 30 s (about 90 s lost, 8 Gemini calls instead of about 6), then answered from the dataset alone with "Insufficient evidence" and no PubMed IDs. Next, find out where the hang is: `curl -s -m 5 localhost:8002/health; echo " exit=$?"`.
- exit=28 (timed out): our PubMed container is hung.
- exit=7 (refused): the container is down; go to Failure 1.
- exit=0 ({"status":"ok"...}): our container is fine, and NCBI is slow or limiting us. Instead of "timed out" you may see "MCP tool search_pubmed on pubmed reported an error." (our server gave up after 3 tries), and the answer may mention that PubMed was busy or unreachable (from the code; not tested).

Act: Treat the answer as dataset-only: it has no literature evidence, so do not quote its verdict as complete.
- Container hung (exit=28): run `docker compose stop pubmed-mcp`, then `docker compose up --wait`, then `python mcp_servers/smoke_test.py`.
- NCBI slow or limiting (exit=0): check the internet connection and NCBI's status page. If 429s continue, add an NCBI_API_KEY to .env (raises the limit from 3 to 10 requests per second) and restart with `docker compose up --build --wait`.

Both PubMed tools only read data, so rerunning the same question once is safe. It is fixed when the smoke test prints ALL PASSED and the rerun shows PubMed IDs with no limitation section. If it times out again, stop rerunning: each rerun uses about 7 to 10 Gemini calls of the daily limit.

Roll back: If the timeouts started after a code or settings change to the PubMed server, return to the last commit that passed the smoke test and rebuild with `docker compose up --build --wait`. Recovery time measured Dec 2, 2026: 7 s from a stopped PubMed container to healthy with `docker compose up --wait` (Failure 1 test); the stop takes under 1 s. Rollback from a bad commit: not timed.