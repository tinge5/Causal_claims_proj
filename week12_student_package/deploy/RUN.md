# How to run our system from a clean machine

Command: `docker compose up --build --wait` (from the repo root; starts the statistics and PubMed MCP servers and waits until both are healthy)
Health: `python mcp_servers/smoke_test.py` prints `ALL PASSED` after seven PASS lines; quick check: `curl -s localhost:8001/health` prints `{"status":"ok","server":"statistics",...}`
Config: `.env` in the repo root (not committed; listed in .gitignore). Copy `.env.example` to `.env` and fill in the values below.

Ask a question (the agent is a command-line program for now): `python server.py "Does obesity cause type 2 diabetes?"`
Stop everything: `docker compose down`

Settings in `.env`:
| Variable | What it is |
|---|---|
| `GEMINI_API_KEY` | Gemini API key from Google AI Studio |
| `GEMINI_MODEL` | Gemini model id: `gemini-3.5-flash-lite` |
| `MCP_SERVERS_JSON` | where the agent finds the tools: `'[{"name":"statistics","transport":"streamable_http","url":"http://localhost:8001/mcp"},{"name":"pubmed","transport":"streamable_http","url":"http://localhost:8002/mcp"}]'` |
| `NCBI_EMAIL` | team contact email that NCBI asks PubMed callers to send |
| `NCBI_API_KEY` | optional; raises the PubMed limit from 3 to 10 requests per second |

Prerequisites: Docker Desktop (running); Python 3.12 with `pip install -r requirements.txt -r mcp_servers/requirements.txt` (for the agent and the smoke test); a Gemini API key; internet access (Gemini API and PubMed). The NHANES dataset is already in the repo.
Cold start takes about: 12 seconds (measured from nothing running to Health OK on Dec 1, 2026; Docker reused its build cache, so a first build on a new machine, which also downloads the Python packages, takes longer).
Rehearsed on: Dec 1, 2026 by Ally Atkins (both MCP servers healthy; both demo questions answered, in 6.9 s and 11.2 s)
Cloud copy: not deployed yet
