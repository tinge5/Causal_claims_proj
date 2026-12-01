"""PubMed MCP server for CausalityAI, built on NCBI's free E-utilities API.

Read-only tools: search PubMed and fetch abstracts. No key is needed (3 requests per second);
set NCBI_API_KEY for 10 per second. NCBI asks callers to identify themselves, so set NCBI_EMAIL
to your team's contact address in .env (it is sent only to NCBI).

Run:  python mcp_servers/pubmed_server.py
MCP endpoint: http://localhost:8002/mcp   Health: /health   Tool list: /tools
"""
from __future__ import annotations

import asyncio
import os
import re
import time
import xml.etree.ElementTree as ET
from typing import Annotated, Any, Literal

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import Field
from starlette.requests import Request
from starlette.responses import JSONResponse

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
API_KEY = os.getenv("NCBI_API_KEY")
MIN_INTERVAL = 0.11 if API_KEY else 0.34  # stay under NCBI's 10/s (with key) or 3/s (without)
ABSTRACT_CHARS = 1500  # keep abstracts short so they don't flood the model's context

mcp = FastMCP(
    "pubmed",
    host="0.0.0.0",
    port=int(os.getenv("PORT", "8002")),
    stateless_http=True,
    json_response=True,
)

StudyType = Literal[
    "Meta-Analysis", "Systematic Review", "Randomized Controlled Trial", "Observational Study", "Review", "Clinical Trial"
]

_lock = asyncio.Lock()
_last_call = 0.0


async def _eutils(endpoint: str, params: dict[str, Any]) -> httpx.Response:
    """Call one E-utilities endpoint, spacing requests and retrying busy/5xx answers (safe: reads only)."""
    global _last_call
    params = {**params, "tool": os.getenv("NCBI_TOOL", "causality-ai-class-project")}
    if os.getenv("NCBI_EMAIL"):
        params["email"] = os.getenv("NCBI_EMAIL")
    if API_KEY:
        params["api_key"] = API_KEY
    async with httpx.AsyncClient(timeout=10.0) as client:
        for attempt in range(3):
            async with _lock:
                wait = MIN_INTERVAL - (time.monotonic() - _last_call)
                if wait > 0:
                    await asyncio.sleep(wait)
                _last_call = time.monotonic()
            try:
                response = await client.get(f"{EUTILS}/{endpoint}", params=params)
            except httpx.TransportError as exc:
                if attempt == 2:
                    raise ToolError(f"PubMed could not be reached: {exc.__class__.__name__}") from None
            else:
                if response.status_code not in (429, 500, 502, 503, 504):
                    response.raise_for_status()
                    return response
            await asyncio.sleep(1.0 * (attempt + 1))
    raise ToolError("PubMed is busy or unavailable right now (it kept returning 429/5xx).")


def _text(element: ET.Element | None) -> str:
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


@mcp.tool()
async def search_pubmed(
    query: Annotated[str, Field(description="PubMed search terms, e.g. 'smoking AND hypertension'")],
    max_results: Annotated[int, Field(ge=1, le=20, description="How many articles to return (1-20)")] = 10,
    min_year: Annotated[int, Field(description="Earliest publication year, or 0 for no limit")] = 0,
    max_year: Annotated[int, Field(description="Latest publication year, or 0 for no limit")] = 0,
    study_types: Annotated[
        list[StudyType], Field(description="Only return these publication types, e.g. ['Meta-Analysis']")
    ] = [],
) -> dict[str, Any]:
    """Search PubMed for research articles. Returns PMIDs with title, journal, year and publication types.
    Use get_abstracts on the most relevant PMIDs before citing them."""
    term = query.strip()
    if not term:
        raise ToolError("query must not be empty")
    if study_types:
        term = f"({term}) AND (" + " OR ".join(f'"{t}"[pt]' for t in study_types) + ")"
    params: dict[str, Any] = {"db": "pubmed", "term": term, "retmax": max_results, "retmode": "json", "sort": "relevance"}
    if min_year or max_year:
        params.update(datetype="pdat", mindate=str(min_year or 1800), maxdate=str(max_year or 3000))

    found = (await _eutils("esearch.fcgi", params)).json()["esearchresult"]
    pmids = found.get("idlist", [])
    articles = []
    if pmids:
        summary = (await _eutils("esummary.fcgi", {"db": "pubmed", "id": ",".join(pmids), "retmode": "json"})).json()
        for pmid in pmids:
            doc = summary.get("result", {}).get(pmid, {})
            authors = doc.get("authors") or [{}]
            articles.append({
                "pmid": pmid,
                "title": doc.get("title", ""),
                "journal": doc.get("fulljournalname") or doc.get("source", ""),
                "year": (doc.get("pubdate") or "")[:4],
                "publication_types": doc.get("pubtype", []),
                "first_author": authors[0].get("name", ""),
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            })
    return {"query": term, "total_found": int(found.get("count", 0)), "articles": articles}


@mcp.tool()
async def get_abstracts(
    pmids: Annotated[list[str], Field(description="PubMed IDs from search_pubmed (1-10), e.g. ['31234567']")],
) -> dict[str, Any]:
    """Fetch the title, abstract, journal, year, publication types and DOI for up to 10 PubMed articles."""
    pmids = [p.strip() for p in pmids if p.strip()]
    if not 1 <= len(pmids) <= 10 or not all(re.fullmatch(r"\d{1,9}", p) for p in pmids):
        raise ToolError("pmids must be 1 to 10 numeric PubMed IDs")
    xml = (await _eutils("efetch.fcgi", {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"})).text
    root = ET.fromstring(xml)

    articles = []
    for item in root.findall("PubmedArticle"):
        article = item.find("MedlineCitation/Article")
        parts = []
        for section in article.findall("Abstract/AbstractText") if article is not None else []:
            label = section.get("Label")
            parts.append(f"{label}: {_text(section)}" if label else _text(section))
        abstract = " ".join(parts)
        year = item.findtext("MedlineCitation/Article/Journal/JournalIssue/PubDate/Year") or (
            item.findtext("MedlineCitation/Article/Journal/JournalIssue/PubDate/MedlineDate") or ""
        )[:4]
        pmid = item.findtext("MedlineCitation/PMID", "")
        articles.append({
            "pmid": pmid,
            "title": _text(item.find("MedlineCitation/Article/ArticleTitle")),
            "journal": item.findtext("MedlineCitation/Article/Journal/Title", ""),
            "year": year,
            "publication_types": [_text(t) for t in item.findall("MedlineCitation/Article/PublicationTypeList/PublicationType")],
            "doi": next((_text(i) for i in item.findall("PubmedData/ArticleIdList/ArticleId") if i.get("IdType") == "doi"), ""),
            "abstract": abstract[:ABSTRACT_CHARS] + ("..." if len(abstract) > ABSTRACT_CHARS else ""),
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })
    missing = sorted(set(pmids) - {a["pmid"] for a in articles})
    return {"articles": articles, "not_found": missing}


@mcp.custom_route("/health", methods=["GET"])
async def health(_: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "server": "pubmed", "ncbi_api_key": bool(API_KEY)})


@mcp.custom_route("/tools", methods=["GET"])
async def tool_list(_: Request) -> JSONResponse:
    tools = await mcp.list_tools()
    return JSONResponse({"server": "pubmed", "tools": [{"name": t.name, "description": t.description} for t in tools]})


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
