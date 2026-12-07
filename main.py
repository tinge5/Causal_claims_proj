"""Web app for the CausalityAI agent.

Routes:
  GET  /        phone-friendly page: ask a question, see the answer and every tool the agent called
  POST /ask     {"question": "...", "code": "...", "backup": false} -> answer, tool calls with their results, timing
  GET  /tools   the tools each connected MCP server offers
  GET  /health  agent status, model name, and whether each MCP server answers (add ?quick=1 to skip that check)

Run locally (with the MCP servers up and settings in .env):
    uvicorn main:app --host 0.0.0.0 --port 8080
Guardrails (guardrails.py) refuse harmful or data-leaking questions, censor secrets and personal data
in every response, and limit each client to ASK_RATE_LIMIT questions a minute (default 10; 0 turns it off).
If DEMO_TOKEN is set, /ask requires it as "code" (the page has a field for it), which protects the Gemini quota.
If BACKUP_MODEL is set (the laptop copy), the page offers a "Backup model" choice that runs the same
agent on that model through Ollama; leave it unset in the cloud, where there is no Ollama.
"""
from __future__ import annotations

import html
import json
import os
import re
import secrets
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

import guardrails
from agent import AgentError, CausalityAgent
from mcp_client import MCPClientManager
from server import _build_mcp_server_configs

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

MAX_QUESTION_CHARS = 500
RESULT_PREVIEW_CHARS = 1500  # how much of each tool result to show in the trace
ASK_LIMITER = guardrails.RateLimiter(int(os.getenv("ASK_RATE_LIMIT", "10") or 0), window=60)


class TracingMCPClientManager(MCPClientManager):
    """The agent's normal MCP client, plus a record of every tool call for the trace."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.trace: list[dict[str, Any]] = []
        self.full_results: list[str] = []  # untruncated result text, one per trace entry, for link_inputs

    async def call_tool(self, name: Any, arguments: Any) -> tuple[dict[str, Any], str | None]:
        start = time.perf_counter()
        route = self._tool_registry.get(name) if isinstance(name, str) else None
        result, failure = await super().call_tool(name, arguments)
        shown = result.get("structuredContent", result)
        text = json.dumps(self._json_safe(shown), ensure_ascii=False)
        self.full_results.append(text)
        self.trace.append({
            "tool": name,
            "server": route.server_name if route else None,
            "arguments": self._json_safe(arguments),
            "result": text[:RESULT_PREVIEW_CHARS] + ("..." if len(text) > RESULT_PREVIEW_CHARS else ""),
            "error": failure,
            "seconds": round(time.perf_counter() - start, 2),
        })
        return result, failure


COLUMN_ARGS = ("exposure", "treatment", "group", "x", "outcome", "y")
STATS_TESTS = ("compare_groups", "correlation", "regression", "propensity_score")
# Words a PubMed query may use for each NHANES column, so the trace can show which part of the
# query stands for which tested variable. Longest first, so "body mass index" wins over "bmi".
SEARCH_TERMS = {
    "age": ("age",),
    "sex": ("sex", "gender"),
    "education": ("educational status", "education", "educational"),
    "income_poverty_ratio": ("socioeconomic", "poverty", "income"),
    "bmi": ("body mass index", "obesity", "bmi"),
    "obese": ("obesity", "obese", "body mass index"),
    "systolic_bp": ("systolic blood pressure", "blood pressure", "hypertension", "systolic"),
    "diastolic_bp": ("diastolic blood pressure", "blood pressure", "hypertension", "diastolic"),
    "ever_smoker": ("tobacco smoking", "smoking", "smokers", "smoker", "tobacco", "cigarette"),
    "current_smoker": ("tobacco smoking", "smoking", "smokers", "smoker", "tobacco", "cigarette"),
    "diabetes": ("diabetes mellitus, type 2", "type 2 diabetes", "diabetes"),
    "vigorous_activity": ("physical exertion", "physical activity", "exercise", "vigorous"),
}


def _query_term(column: str, query: str) -> str | None:
    """The words in a PubMed query that stand for a dataset column, as written in the query."""
    for word in SEARCH_TERMS.get(column, (column.replace("_", " "),)):
        found = re.search(rf"\b{re.escape(word)}\b", query, re.IGNORECASE)
        if found:
            return found.group(0)
    return None


def link_inputs(trace: list[dict[str, Any]], full_results: list[str]) -> None:
    """Label each traced tool call with the earlier steps its arguments came from (display only).

    A link is shown only when it can be checked: the argument value appears in that earlier
    step's result (dataset name, column names, PMIDs), or the call repeats the exposure and
    outcome of the last statistics test (PubMed search). Adds "inputs_from" (sentences) and
    "uses_steps" (1-based step numbers) to each entry. The agent never sees these labels.
    """
    last_test: tuple[int, str, str] | None = None  # (index, exposure, outcome) of the last statistics test
    papers: int | None = None  # index of the last successful get_abstracts

    def found_in(value: str, index: int) -> bool:
        return json.dumps(value, ensure_ascii=False) in full_results[index]

    for i, call in enumerate(trace):
        tool = call.get("tool")
        args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
        links: list[tuple[int, str]] = []

        def source(value: str, tools: tuple[str, ...]) -> int | None:
            for j in range(i - 1, -1, -1):
                if trace[j].get("tool") in tools and not trace[j].get("error") and found_in(value, j):
                    return j
            return None

        dataset = args.get("dataset")
        if isinstance(dataset, str):
            j = source(dataset, ("list_datasets",))
            if j is not None:
                links.append((j, f"dataset {dataset} ← step {j + 1} list_datasets"))

        columns = [args[k] for k in COLUMN_ARGS if isinstance(args.get(k), str)]
        covariates = [c for c in args.get("covariates") or [] if isinstance(c, str)]
        by_step: dict[int, list[str]] = {}
        for column in columns + covariates:
            j = source(column, ("describe_dataset",))
            if j is not None:
                by_step.setdefault(j, []).append(column)
        for j, names in by_step.items():
            links.append((j, f"columns {', '.join(names)} ← step {j + 1} describe_dataset"))

        if tool == "regression" and papers is not None:
            named = [c for c in covariates
                     if re.search(rf"\b{re.escape(c.replace('_', ' '))}\b", full_results[papers], re.IGNORECASE)]
            text = f"follow-up after the papers in step {papers + 1} get_abstracts"
            if named:
                text += f" (covariates also named in those abstracts: {', '.join(named)})"
            links.append((papers, text))

        query = args.get("query")
        if tool == "search_pubmed" and last_test is not None and isinstance(query, str):
            j, exposure, outcome = last_test
            matched = [(c, w) for c in (exposure, outcome) if (w := _query_term(c, query))]
            if matched:
                shown = ", ".join(f'{c} as "{w}"' for c, w in matched)
                links.append((j, f"searches for the variables tested in step {j + 1} {trace[j].get('tool')}: {shown}"))

        if tool == "get_abstracts":
            pmids = [str(p) for p in args.get("pmids") or []]
            from_step: dict[int, int] = {}
            for pmid in pmids:
                j = source(pmid, ("search_pubmed",))
                if j is not None:
                    from_step[j] = from_step.get(j, 0) + 1
            for j, count in from_step.items():
                links.append((j, f"{count} of {len(pmids)} PMIDs ← step {j + 1} search_pubmed"))
            if not call.get("error"):
                papers = i

        if tool in STATS_TESTS and not call.get("error"):
            exposure = args.get("exposure") or args.get("treatment") or args.get("group") or args.get("x")
            outcome = args.get("outcome") or args.get("y")
            if isinstance(exposure, str) and isinstance(outcome, str):
                last_test = (i, exposure, outcome)

        call["inputs_from"] = [text for _, text in links]
        call["uses_steps"] = sorted({j + 1 for j, _ in links})


def _model_name(backup: bool = False) -> str:
    if backup:
        return os.getenv("BACKUP_MODEL") or "qwen3:8b"
    return os.getenv("GEMINI_MODEL", "gemini-3.8-flash")  # same default as agent.py


async def _backup_status() -> str:
    """Whether Ollama answers and has the backup model: up, not pulled, or DOWN."""
    import httpx

    base_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=3) as http:
            tags = (await http.get(base_url + "/api/tags")).json()
    except Exception:
        return "DOWN"
    names = {m.get("name") for m in tags.get("models", [])} | {m.get("model") for m in tags.get("models", [])}
    wanted = _model_name(backup=True)
    return "up" if wanted in names or f"{wanted}:latest" in names else "not pulled"


async def ask(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": 'Send JSON like {"question": "..."}'}, status_code=400)
    question = str(body.get("question", "")).strip() if isinstance(body, dict) else ""
    if not question or len(question) > MAX_QUESTION_CHARS:
        return JSONResponse({"error": f"Ask a question of 1 to {MAX_QUESTION_CHARS} characters."}, status_code=400)
    required = os.getenv("DEMO_TOKEN")
    if required and not secrets.compare_digest(str(body.get("code", "")), required):
        return JSONResponse({"error": "Wrong or missing access code."}, status_code=401)
    # Counted per client address. Behind a proxy that does not pass the client through, all users share one limit.
    client = request.client.host if request.client else "unknown"
    if not ASK_LIMITER.allow(client):
        return JSONResponse({"error": "Too many questions. Please wait a minute and try again."},
                            status_code=429, headers={"Retry-After": "60"})
    verdict = guardrails.check_input(question)
    if verdict.blocked:  # refuse before connecting to anything; the question itself is not echoed back
        print(f"Guardrail blocked a question ({verdict.category}).", flush=True)
        return JSONResponse({"error": guardrails.refusal(verdict), "blocked": True,
                             "category": verdict.category}, status_code=400)
    use_backup = body.get("backup") is True
    if use_backup and not os.getenv("BACKUP_MODEL"):
        return JSONResponse({"error": "This copy has no backup model (BACKUP_MODEL is not set). "
                                      "Use the laptop copy for the backup model."}, status_code=400)

    manager = TracingMCPClientManager(server_configs=_build_mcp_server_configs())
    agent: CausalityAgent | None = None
    answer, error, status = None, None, 200
    start = time.perf_counter()
    try:
        await manager.connect()
        agent = CausalityAgent(manager, backup=use_backup)
        answer = await agent.run_agent(question)
    except AgentError as exc:  # the model failed: the signal for the "model off" card
        label = "Backup model problem" if use_backup else "Model API problem"
        error, status = f"{label}: {exc}", 502
    except Exception as exc:
        error, status = f"Server error ({exc.__class__.__name__}).", 500
    finally:
        try:
            if agent is not None:
                await agent.close()
        finally:
            await manager.close()
    try:
        link_inputs(manager.trace, manager.full_results)
    except Exception:  # labels are display only: never let them cost the answer
        pass
    # Guardrail: censor secrets and personal data anywhere in the response, the trace included.
    return JSONResponse(guardrails.redact_value({
        "question": question,
        "answer": answer,
        "error": error,
        "model": _model_name(backup=use_backup),
        "tool_calls": manager.trace,
        "mcp_problems": list(manager.connection_failures),
        "seconds": round(time.perf_counter() - start, 1),
    }), status_code=status)


async def tools(request: Request) -> JSONResponse:
    manager = MCPClientManager(server_configs=_build_mcp_server_configs(), connection_timeout=10)
    try:
        await manager.connect()
        servers: dict[str, list[dict[str, str]]] = {}
        for name, route in manager._tool_registry.items():
            servers.setdefault(route.server_name, []).append(
                {"name": name, "description": route.description.strip().splitlines()[0] if route.description else ""}
            )
        return JSONResponse({"servers": servers, "problems": list(manager.connection_failures)})
    finally:
        await manager.close()


async def health(request: Request) -> JSONResponse:
    info: dict[str, Any] = {
        "status": "ok",
        "model": _model_name(),
        "gemini_key_set": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
    }
    if os.getenv("BACKUP_MODEL"):
        info["backup_model"] = _model_name(backup=True)
    if request.query_params.get("quick"):
        return JSONResponse(info)
    if os.getenv("BACKUP_MODEL"):
        info["backup_model_status"] = await _backup_status()
    configs = _build_mcp_server_configs()
    manager = MCPClientManager(server_configs=configs, connection_timeout=5)
    try:
        await manager.connect()
        up = set(manager.connected_servers)
        info["mcp_servers"] = {c.get("name"): ("up" if c.get("name") in up else "DOWN") for c in configs}
    finally:
        await manager.close()
    if not configs or "DOWN" in info["mcp_servers"].values() or not info["gemini_key_set"]:
        info["status"] = "degraded"
    return JSONResponse(info)  # always 200, so the container isn't restarted just because a tool server is down


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CausalityAI</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:760px;margin:0 auto;padding:16px;line-height:1.45;color:#1d1d1f;background:#fafafa}
 h1{font-size:1.4rem;margin:.2rem 0} p.sub{margin:.2rem 0 1rem;color:#555}
 textarea,input,button{font:inherit;width:100%;box-sizing:border-box;padding:10px;border:1px solid #bbb;border-radius:8px}
 textarea{min-height:80px} button{background:#1d4ed8;color:#fff;border:0;margin-top:8px;cursor:pointer} button:disabled{opacity:.6}
 .card{background:#fff;border:1px solid #ddd;border-radius:10px;padding:12px;margin-top:14px}
 .answer{white-space:pre-wrap} .err{color:#b42318;white-space:pre-wrap} .meta{color:#555;font-size:.9rem}
 details{border-top:1px solid #eee;padding:6px 0} summary{cursor:pointer;font-weight:600}
 pre{white-space:pre-wrap;word-break:break-word;background:#f3f4f6;padding:8px;border-radius:6px;font-size:.85rem}
 a{color:#1d4ed8}
 ul.links{margin:.2rem 0 .4rem;padding-left:1.2rem;font-size:.9rem;color:#1f5f3a}
</style></head><body>
<h1>CausalityAI</h1>
<p class="sub">Checks a causal health claim against NHANES data and PubMed research.
 <a href="/tools">Tools</a> &middot; <a href="/health">Health</a></p>
<form id="f">
 <textarea id="q" maxlength="500" placeholder="Does obesity cause type 2 diabetes?" required></textarea>
 <input id="code" type="password" placeholder="Access code (if required)" autocomplete="off" style="margin-top:8px">
<!--MODEL_PICKER-->
 <button id="go" type="submit">Ask</button>
</form>
<div id="out"></div>
<script>
const out = document.getElementById("out"), go = document.getElementById("go");
function el(tag, cls, text){ const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
document.getElementById("f").addEventListener("submit", async (ev) => {
  ev.preventDefault(); go.disabled = true; go.textContent = "Working..."; out.replaceChildren();
  try {
    const r = await fetch("/ask", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: document.getElementById("q").value, code: document.getElementById("code").value,
        backup: (document.getElementById("m") || {}).value === "backup"})});
    const d = await r.json(); const card = el("div", "card");
    if (d.error) card.append(el("p", "err", d.error));
    if (d.answer) card.append(el("div", "answer", d.answer));
    if (d.model) card.append(el("p", "meta", `Model: ${d.model} · ${d.seconds} s · ${(d.tool_calls || []).length} tool calls`));
    (d.mcp_problems || []).forEach(p => card.append(el("p", "err", p)));
    out.append(card);
    if ((d.tool_calls || []).length) {
      const tc = el("div", "card"); tc.append(el("h2", null, "Tools the agent called"));
      d.tool_calls.forEach((c, i) => {
        const uses = (c.uses_steps || []).length ? ` ← uses step ${c.uses_steps.join(", ")}` : "";
        const det = el("details"); det.append(el("summary", null, `${i + 1}. ${c.tool} (${c.server || "?"}, ${c.seconds} s)${uses}${c.error ? " - ERROR" : ""}`));
        if ((c.inputs_from || []).length) {
          det.append(el("p", "meta", "Inputs from earlier steps"));
          const ul = el("ul", "links"); c.inputs_from.forEach(t => ul.append(el("li", null, t))); det.append(ul);
        }
        det.append(el("p", "meta", "Arguments")); det.append(el("pre", null, JSON.stringify(c.arguments, null, 1)));
        if (c.error) det.append(el("p", "err", c.error));
        det.append(el("p", "meta", "Result")); det.append(el("pre", null, c.result));
        tc.append(det);
      });
      out.append(tc);
    }
  } catch (e) { out.replaceChildren(el("p", "err", "Request failed: " + e)); }
  go.disabled = false; go.textContent = "Ask";
});
</script></body></html>"""


async def home(request: Request) -> HTMLResponse:
    picker = ""
    if os.getenv("BACKUP_MODEL"):  # only the laptop copy has a backup model
        picker = (
            ' <select id="m" style="font:inherit;width:100%;padding:10px;margin-top:8px;border-radius:8px">'
            f'<option value="main">Main model: {html.escape(_model_name())}</option>'
            f'<option value="backup">Backup model: {html.escape(_model_name(backup=True))} (on this laptop)</option>'
            "</select>"
        )
    return HTMLResponse(PAGE.replace("<!--MODEL_PICKER-->", picker))


app = Starlette(routes=[
    Route("/", home),
    Route("/ask", ask, methods=["POST"]),
    Route("/tools", tools),
    Route("/health", health),
])
