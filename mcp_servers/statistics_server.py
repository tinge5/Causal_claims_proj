"""Statistics MCP server for CausalityAI.

Read-only statistical tools over the CSV datasets in mcp_servers/data/. Each dataset is
<name>.csv plus <name>.json (description, source, column meanings, caveats).

Run:  python mcp_servers/statistics_server.py
MCP endpoint: http://localhost:8001/mcp   Health: /health   Tool list: /tools
"""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import Field
from scipy import stats
from starlette.requests import Request
from starlette.responses import JSONResponse

DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).resolve().parent / "data"))
MIN_ROWS = 30  # refuse to run a test on fewer complete rows than this

mcp = FastMCP(
    "statistics",
    host="0.0.0.0",
    port=int(os.getenv("PORT", "8001")),
    stateless_http=True,  # no session state, so any copy of the server can answer any request
    json_response=True,
)

Dataset = Annotated[str, Field(description="Dataset name from list_datasets")]
Column = Annotated[str, Field(description="Exact column name from describe_dataset")]


# ---------------------------------------------------------------- helpers

def _num(value: Any, digits: int = 4) -> float | None:
    """Round to a JSON-safe float; NaN and infinity become None."""
    if value is None:
        return None
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return round(value, digits)


def _p(value: Any) -> float | None:
    """Keep tiny p-values readable (1.2e-08) instead of rounding them to 0."""
    if value is None or math.isnan(float(value)):
        return None
    value = float(value)
    return round(value, 4) if value >= 1e-4 else float(f"{value:.2e}")


def _label(value: Any) -> str:
    """Show group values as '1' rather than '1.0' (pandas reads 0/1 columns with gaps as floats)."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _dataset_names() -> list[str]:
    return sorted(p.stem for p in DATA_DIR.glob("*.csv") if p.with_suffix(".json").exists())


@lru_cache(maxsize=None)
def _load(name: str) -> tuple[pd.DataFrame, dict]:
    if name not in _dataset_names():  # also blocks path tricks like "../secret"
        raise ToolError(f"Unknown dataset '{name}'. Available datasets: {', '.join(_dataset_names())}")
    meta = json.loads((DATA_DIR / f"{name}.json").read_text())
    return pd.read_csv(DATA_DIR / f"{name}.csv"), meta


def _columns(df: pd.DataFrame, *names: str) -> None:
    unknown = [n for n in names if n not in df.columns]
    if unknown:
        raise ToolError(f"Unknown column(s): {', '.join(unknown)}. Valid columns: {', '.join(df.columns)}")
    if len(set(names)) != len(names):
        raise ToolError("Each column may appear only once in a request.")


def _is_binary(series: pd.Series) -> bool:
    values = set(series.dropna().unique())
    return bool(values) and values <= {0, 1}


def _complete(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    data = df[cols].dropna()
    if len(data) < MIN_ROWS:
        raise ToolError(f"Only {len(data)} complete rows for {', '.join(cols)}; at least {MIN_ROWS} are needed.")
    return data


# ---------------------------------------------------------------- tools

@mcp.tool()
def list_datasets() -> dict[str, Any]:
    """List the datasets available for analysis, with row counts, descriptions and sources."""
    out = []
    for name in _dataset_names():
        df, meta = _load(name)
        out.append({"name": name, "rows": len(df), "description": meta.get("description"), "source": meta.get("source")})
    return {"datasets": out}


@mcp.tool()
def describe_dataset(dataset: Dataset) -> dict[str, Any]:
    """Describe every column of a dataset: meaning, type, percent missing and summary statistics.
    Call this before any test so you use the exact column names."""
    df, meta = _load(dataset)
    columns = []
    for col in df.columns:
        s = df[col]
        info: dict[str, Any] = {
            "name": col,
            "meaning": meta.get("columns", {}).get(col, ""),
            "missing_pct": _num(s.isna().mean() * 100, 1),
        }
        if _is_binary(s):
            info.update(type="binary (0/1)", share_with_1=_num(s.mean(), 3), n=int(s.notna().sum()))
        elif pd.api.types.is_numeric_dtype(s):
            info.update(type="numeric", mean=_num(s.mean(), 2), sd=_num(s.std(), 2), median=_num(s.median(), 2),
                        min=_num(s.min(), 2), max=_num(s.max(), 2), n=int(s.notna().sum()))
        else:
            info.update(type="categorical", counts={str(k): int(v) for k, v in s.value_counts().head(8).items()})
        columns.append(info)
    return {"dataset": dataset, "rows": len(df), "columns": columns, "caveats": meta.get("caveats", [])}


@mcp.tool()
def correlation(
    dataset: Dataset,
    x: Column,
    y: Column,
    method: Literal["pearson", "spearman"] = "pearson",
) -> dict[str, Any]:
    """Correlation between two numeric columns with a 95% confidence interval and p-value.
    Shows association only, not causation."""
    df, _ = _load(dataset)
    _columns(df, x, y)
    data = _complete(df, [x, y])
    if not all(pd.api.types.is_numeric_dtype(data[c]) for c in (x, y)):
        raise ToolError("correlation needs two numeric columns; use compare_groups for a categorical column.")
    test = stats.pearsonr if method == "pearson" else stats.spearmanr
    r, p = test(data[x], data[y])
    n = len(data)
    z, se = np.arctanh(r), 1 / math.sqrt(n - 3)  # Fisher z interval
    return {
        "dataset": dataset, "x": x, "y": y, "method": method, "n": n,
        "r": _num(r), "ci95": [_num(np.tanh(z - 1.96 * se)), _num(np.tanh(z + 1.96 * se))], "p_value": _p(p),
        "note": "Correlation measures association only; it does not adjust for confounders.",
    }


@mcp.tool()
def compare_groups(dataset: Dataset, outcome: Column, group: Column) -> dict[str, Any]:
    """Compare an outcome across the groups of another column (2 to 10 groups).
    Numeric outcome: Welch t-test (2 groups) or one-way ANOVA (3+ groups).
    Binary or categorical outcome: chi-square test with the share of each outcome per group."""
    df, _ = _load(dataset)
    _columns(df, outcome, group)
    data = _complete(df, [outcome, group])
    levels = sorted(data[group].unique(), key=str)
    if not 2 <= len(levels) <= 10:
        raise ToolError(f"'{group}' has {len(levels)} distinct values; compare_groups needs 2 to 10 groups.")
    result: dict[str, Any] = {"dataset": dataset, "outcome": outcome, "group": group, "n": len(data)}

    if pd.api.types.is_numeric_dtype(data[outcome]) and not _is_binary(data[outcome]):
        samples = [data.loc[data[group] == lv, outcome] for lv in levels]
        result["groups"] = [
            {"group": _label(lv), "n": len(s), "mean": _num(s.mean(), 3), "sd": _num(s.std(), 3)}
            for lv, s in zip(levels, samples)
        ]
        if len(levels) == 2:
            a, b = samples
            t, p = stats.ttest_ind(b, a, equal_var=False)
            va, vb = a.var() / len(a), b.var() / len(b)
            dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
            diff, half = b.mean() - a.mean(), stats.t.ppf(0.975, dof) * math.sqrt(va + vb)
            pooled_sd = math.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
            result.update(
                test="Welch two-sample t-test",
                difference=f"mean({_label(levels[1])}) - mean({_label(levels[0])})",
                mean_difference=_num(diff, 3), ci95=[_num(diff - half, 3), _num(diff + half, 3)],
                cohens_d=_num(diff / pooled_sd, 3), t_statistic=_num(t, 3), p_value=_p(p),
            )
        else:
            f, p = stats.f_oneway(*samples)
            result.update(test="one-way ANOVA", f_statistic=_num(f, 3), p_value=_p(p))
    else:
        table = pd.crosstab(data[group], data[outcome])
        chi2, p, dof, _ = stats.chi2_contingency(table)
        shares = pd.crosstab(data[group], data[outcome], normalize="index")
        result["groups"] = [
            {"group": _label(lv), "n": int(table.loc[lv].sum()),
             "share_by_outcome": {_label(k): _num(v, 3) for k, v in shares.loc[lv].items()}}
            for lv in table.index
        ]
        result.update(test="chi-square test of independence", chi2=_num(chi2, 3), dof=int(dof), p_value=_p(p))
        if _is_binary(data[outcome]) and len(levels) == 2:
            share1 = shares[1] if 1 in shares.columns else shares.iloc[:, -1]
            result["risk_difference"] = f"share with {outcome}=1 in {_label(levels[1])} minus {_label(levels[0])}"
            result["risk_difference_value"] = _num(share1.loc[levels[1]] - share1.loc[levels[0]], 4)
    result["note"] = "An unadjusted comparison; use regression to adjust for confounders."
    return result


@mcp.tool()
def regression(
    dataset: Dataset,
    outcome: Column,
    exposure: Annotated[str, Field(description="The suspected cause (exact column name)")],
    covariates: Annotated[list[str], Field(description="Possible confounders to adjust for (exact column names)")] = [],
    kind: Annotated[
        Literal["linear", "logistic"], Field(description="linear for a numeric outcome, logistic for a 0/1 outcome")
    ] = "linear",
) -> dict[str, Any]:
    """Estimate the effect of an exposure on an outcome, before and after adjusting for covariates.
    Reports the exposure's coefficient (or odds ratio for logistic) with 95% CI and p-value for both
    models on the same rows, and how much the estimate changed after adjustment."""
    df, meta = _load(dataset)
    cols = [outcome, exposure, *covariates]
    _columns(df, *cols)  # only real column names reach the formula, so it cannot be abused
    data = _complete(df, cols)
    if kind == "logistic" and not _is_binary(data[outcome]):
        raise ToolError(f"Logistic regression needs a 0/1 outcome; '{outcome}' is not binary.")

    fit = smf.logit if kind == "logistic" else smf.ols
    formulas = {"unadjusted": f"{outcome} ~ {exposure}"}
    if covariates:
        formulas["adjusted"] = f"{outcome} ~ {exposure} + " + " + ".join(covariates)

    models = {}
    for label, formula in formulas.items():
        try:
            model = fit(formula, data).fit(disp=0) if kind == "logistic" else fit(formula, data).fit()
        except Exception as exc:  # e.g. perfect separation or a singular matrix
            raise ToolError(f"The {label} model could not be fitted: {exc}") from None
        ci = model.conf_int()
        terms = [t for t in model.params.index if t == exposure or t.startswith(f"{exposure}[")]
        effects = []
        for term in terms:
            est, lo, hi = model.params[term], ci.loc[term, 0], ci.loc[term, 1]
            effect = {"term": term, "coefficient": _num(est), "ci95": [_num(lo), _num(hi)], "p_value": _p(model.pvalues[term])}
            if kind == "logistic":
                effect.update(odds_ratio=_num(math.exp(est), 3), odds_ratio_ci95=[_num(math.exp(lo), 3), _num(math.exp(hi), 3)])
            effects.append(effect)
        fit_stat = {"r_squared": _num(model.rsquared)} if kind == "linear" else {"pseudo_r_squared": _num(model.prsquared)}
        models[label] = {"formula": formula, "exposure_effects": effects, **fit_stat}

    result: dict[str, Any] = {"dataset": dataset, "kind": kind, "n": len(data), "models": models}
    if covariates:
        before = models["unadjusted"]["exposure_effects"][0]["coefficient"]
        after = models["adjusted"]["exposure_effects"][0]["coefficient"]
        if before:
            result["change_in_estimate_pct"] = _num((after - before) / abs(before) * 100, 1)
            result["confounding_note"] = "A change of more than about 10% after adjustment suggests confounding."
    result["caveats"] = meta.get("caveats", [])
    return result


# ---------------------------------------------------------------- plain web pages (phone-friendly)

@mcp.custom_route("/health", methods=["GET"])
async def health(_: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "server": "statistics", "datasets": _dataset_names()})


@mcp.custom_route("/tools", methods=["GET"])
async def tool_list(_: Request) -> JSONResponse:
    tools = await mcp.list_tools()
    return JSONResponse({"server": "statistics", "tools": [{"name": t.name, "description": t.description} for t in tools]})


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
