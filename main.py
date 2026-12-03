"""Web app for the CausalityAI agent.

Routes:
  GET  /        phone-friendly page: ask a question, see the answer and every tool the agent called
  POST /ask     {"question": "...", "code": "...", "backup": false} -> answer, tool calls with their results, timing
  GET  /tools   the tools each connected MCP server offers
  GET  /health  agent status, model name, and whether each MCP server answers (add ?quick=1 to skip that check)

Run locally (with the MCP servers up and settings in .env):
    uvicorn main:app --host 0.0.0.0 --port 8080
If DEMO_TOKEN is set, /ask requires it as "code" (the page has a field for it), which protects the Gemini quota.
If BACKUP_MODEL is set (the laptop copy), the page offers a "Backup model" choice that runs the same
agent on that model through Ollama; leave it unset in the cloud, where there is no Ollama.
"""
from __future__ import annotations

import html
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from agent import AgentError, CausalityAgent
from mcp_client import MCPClientManager
from server import _build_mcp_server_configs

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

MAX_QUESTION_CHARS = 500
RESULT_PREVIEW_CHARS = 1500  # how much of each tool result to show in the trace


class TracingMCPClientManager(MCPClientManager):
    """The agent's normal MCP client, plus a record of every tool call for the trace."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.trace: list[dict[str, Any]] = []

    async def call_tool(self, name: Any, arguments: Any) -> tuple[dict[str, Any], str | None]:
        start = time.perf_counter()
        route = self._tool_registry.get(name) if isinstance(name, str) else None
        result, failure = await super().call_tool(name, arguments)
        shown = result.get("structuredContent", result)
        text = json.dumps(self._json_safe(shown), ensure_ascii=False)
        self.trace.append({
            "tool": name,
            "server": route.server_name if route else None,
            "arguments": self._json_safe(arguments),
            "result": text[:RESULT_PREVIEW_CHARS] + ("..." if len(text) > RESULT_PREVIEW_CHARS else ""),
            "error": failure,
            "seconds": round(time.perf_counter() - start, 2),
        })
        return result, failure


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
    return JSONResponse({
        "question": question,
        "answer": answer,
        "error": error,
        "model": _model_name(backup=use_backup),
        "tool_calls": manager.trace,
        "mcp_problems": list(manager.connection_failures),
        "seconds": round(time.perf_counter() - start, 1),
    }, status_code=status)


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
        const det = el("details"); det.append(el("summary", null, `${i + 1}. ${c.tool} (${c.server || "?"}, ${c.seconds} s)${c.error ? " - ERROR" : ""}`));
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
