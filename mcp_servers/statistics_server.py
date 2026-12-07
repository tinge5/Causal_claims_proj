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
import statsmodels.api as sm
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


# ---------------------------------------------------------------- treatment-group tools
# These treat the exposure as a 0/1 "treatment" (1 = exposed) and look at who ends up in each group:
# how many (assignment_ratio), how categorical traits differ between the groups (categorical_balance),
# and how well the covariates predict treatment and whether weighting by the propensity score balances
# the groups (propensity_score).

Treatment = Annotated[str, Field(description="The exposure as a 0/1 column (1 = exposed/treated), e.g. obese or current_smoker")]
SMD_THRESHOLD = 0.1  # an absolute standardized mean difference above this is the usual sign of imbalance


def _kind(series: pd.Series) -> str:
    if _is_binary(series):
        return "binary"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return "categorical"


def _check_treatment(data: pd.DataFrame, treatment: str) -> None:
    if not _is_binary(data[treatment]):
        raise ToolError(
            f"'{treatment}' is not a 0/1 column. Use a binary exposure (for example obese instead of bmi)."
        )
    counts = data[treatment].value_counts()
    if counts.get(1, 0) < 10 or counts.get(0, 0) < 10:
        raise ToolError(f"'{treatment}' needs at least 10 rows in each group; it has {counts.to_dict()}.")


def _smd_binary(p1: float, p0: float) -> float | None:
    """Standardized difference of two proportions."""
    sd = math.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
    return None if sd == 0 else (p1 - p0) / sd


def _weighted_stats(x: pd.Series, w: np.ndarray) -> tuple[float, float]:
    mean = float(np.average(x, weights=w))
    return mean, float(np.average((x - mean) ** 2, weights=w))


def _balance_rows(data: pd.DataFrame, treatment: str, covariates: list[str], weights: np.ndarray | None) -> list[dict[str, Any]]:
    """SMD of each covariate (each level for a categorical one) between treated and untreated, optionally weighted."""
    treated = (data[treatment] == 1).to_numpy()
    w = np.ones(len(data)) if weights is None else weights
    rows = []
    for col in covariates:
        kind = _kind(data[col])
        if kind == "categorical":
            columns = {f"{col}={_label(level)}": (data[col] == level).astype(float) for level in sorted(data[col].unique(), key=str)}
        else:
            columns = {col: data[col].astype(float)}
        for name, x in columns.items():
            m1, v1 = _weighted_stats(x[treated], w[treated])
            m0, v0 = _weighted_stats(x[~treated], w[~treated])
            if kind == "numeric":
                sd = math.sqrt((v1 + v0) / 2)
                smd = None if sd == 0 else (m1 - m0) / sd
            else:
                smd = _smd_binary(m1, m0)
            rows.append({"covariate": name, "treated": _num(m1, 3), "untreated": _num(m0, 3), "smd": _num(smd, 3)})
    return rows


def _balance_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    smds = [abs(r["smd"]) for r in rows if r["smd"] is not None]
    return {
        "max_abs_smd": _num(max(smds), 3) if smds else None,
        "imbalanced": [r["covariate"] for r in rows if r["smd"] is not None and abs(r["smd"]) > SMD_THRESHOLD],
    }


def _formula_term(data: pd.DataFrame, col: str) -> str:
    return f"C({col})" if _kind(data[col]) == "categorical" else col


@mcp.tool()
def assignment_ratio(
    dataset: Dataset,
    treatment: Treatment,
    covariates: Annotated[
        list[str], Field(description="Optional: covariates you will adjust for, to count the rows complete on all of them")
    ] = [],
) -> dict[str, Any]:
    """Check how people are split between treatment (exposure = 1) and no treatment (exposure = 0):
    counts, share treated, the untreated-to-treated ratio, rows lost to missing values, and whether
    the split is too lopsided for a reliable comparison or matching."""
    df, _ = _load(dataset)
    _columns(df, treatment, *covariates)
    if treatment in covariates:
        raise ToolError("The treatment cannot also be a covariate.")
    present = df[[treatment]].dropna()
    _check_treatment(present, treatment)

    def split(data: pd.DataFrame) -> dict[str, Any]:
        n1 = int((data[treatment] == 1).sum())
        n0 = int((data[treatment] == 0).sum())
        share = n1 / (n1 + n0)
        return {
            "n": n1 + n0, "treated": n1, "untreated": n0, "share_treated": _num(share, 3),
            "untreated_per_treated": _num(n0 / n1, 2) if n1 else None,
        }

    all_rows = split(present)
    result: dict[str, Any] = {
        "dataset": dataset, "treatment": treatment, "rows_in_dataset": len(df),
        "missing_treatment": int(df[treatment].isna().sum()),
    }
    main = all_rows
    if covariates:
        # The split that matters is on the rows the adjusted analyses use: those complete on every covariate.
        complete = _complete(df, [treatment, *covariates])
        _check_treatment(complete, treatment)
        main = split(complete)
        result["split"] = {"rows": "complete on treatment and all covariates (the rows regression and propensity_score use)", **main}
        result["before_dropping_missing_covariates"] = all_rows
        result["rows_dropped_for_missing_covariates"] = all_rows["n"] - main["n"]
        # Missing covariates can shift the split: compare the share treated before and after dropping rows.
        result["share_treated_change"] = _num(main["share_treated"] - all_rows["share_treated"], 3)
    else:
        result["split"] = {"rows": "all rows with the treatment recorded", **main}

    share = main["share_treated"]
    minority = min(share, 1 - share)
    if minority < 0.10:
        verdict = "highly imbalanced: under 10% in one group, so estimates for that group rest on few people"
    elif minority < 0.25:
        verdict = "imbalanced: one group is under a quarter of the sample"
    else:
        verdict = "reasonably balanced"
    result["assessment"] = verdict
    result["max_matches_per_treated"] = int(main["untreated"] // main["treated"]) if main["treated"] else 0
    result["note"] = (
        "In observational data the split is not set by design. A lopsided split is not bias by itself, but it "
        "widens confidence intervals and makes 1:k matching and propensity weighting less stable."
    )
    return result


@mcp.tool()
def categorical_balance(
    dataset: Dataset,
    treatment: Treatment,
    covariates: Annotated[
        list[str], Field(description="Categorical or 0/1 covariates to compare (numeric ones are skipped; propensity_score covers them)")
    ],
) -> dict[str, Any]:
    """Compare the makeup of categorical traits (such as sex, education or smoking) between the treated
    and untreated groups: the share in each category per group, the standardized difference for each
    category, and a chi-square test. Traits that differ are candidate confounders."""
    df, _ = _load(dataset)
    _columns(df, treatment, *covariates)
    if not covariates:
        raise ToolError("Give at least one categorical or 0/1 covariate.")
    if treatment in covariates:
        raise ToolError("The treatment cannot also be a covariate.")
    categorical = [c for c in covariates if _kind(df[c]) != "numeric"]
    skipped = [c for c in covariates if c not in categorical]
    if not categorical:
        raise ToolError(f"None of {', '.join(covariates)} is categorical or 0/1; use propensity_score for numeric covariates.")
    data = _complete(df, [treatment, *categorical])
    _check_treatment(data, treatment)

    traits = []
    for col in categorical:
        table = pd.crosstab(data[col], data[treatment])
        shares = pd.crosstab(data[col], data[treatment], normalize="columns")
        chi2, p, dof, _ = stats.chi2_contingency(table)
        cramers_v = math.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1))) if min(table.shape) > 1 else None
        levels = []
        for level in table.index:
            p1, p0 = float(shares.loc[level, 1]), float(shares.loc[level, 0])
            levels.append({
                "category": _label(level), "treated_share": _num(p1, 3), "untreated_share": _num(p0, 3),
                "smd": _num(_smd_binary(p1, p0), 3),
            })
        if _kind(data[col]) == "binary":  # one row (the share with 1) says it all for a 0/1 trait
            levels = [lv for lv in levels if lv["category"] == "1"]
        max_smd = max((abs(lv["smd"]) for lv in levels if lv["smd"] is not None), default=0.0)
        traits.append({
            "covariate": col, "categories": levels, "chi2": _num(chi2, 3), "dof": int(dof), "p_value": _p(p),
            "cramers_v": _num(cramers_v, 3), "max_abs_smd": _num(max_smd, 3), "imbalanced": max_smd > SMD_THRESHOLD,
        })
    traits.sort(key=lambda t: t["max_abs_smd"], reverse=True)
    return {
        "dataset": dataset, "treatment": treatment, "n": len(data),
        "treated": int((data[treatment] == 1).sum()), "untreated": int((data[treatment] == 0).sum()),
        "traits": traits,
        "imbalanced_traits": [t["covariate"] for t in traits if t["imbalanced"]],
        "skipped_numeric": skipped,
        "note": (
            f"A trait is imbalanced when any category's absolute standardized difference (SMD) exceeds {SMD_THRESHOLD}. "
            "With thousands of rows, chi-square p-values are small even for trivial differences, so judge balance by SMD."
        ),
    }


@mcp.tool()
def propensity_score(
    dataset: Dataset,
    treatment: Treatment,
    covariates: Annotated[list[str], Field(description="Confounders that predict treatment (exact column names)")],
    outcome: Annotated[
        str, Field(description="Optional outcome column: if given, also estimate the treatment effect by inverse probability weighting")
    ] = "",
) -> dict[str, Any]:
    """Model the probability of treatment (exposure = 1) from the covariates with logistic regression.
    Reports what predicts treatment, how well (c-statistic), the overlap of propensity scores between
    groups, covariate balance before and after inverse probability weighting (IPW), and, if an outcome
    is given, the IPW estimate of the treatment's average effect beside the unweighted difference."""
    df, meta = _load(dataset)
    cols = [treatment, *covariates] + ([outcome] if outcome else [])
    _columns(df, *cols)
    if not covariates:
        raise ToolError("Give at least one covariate to model treatment.")
    if treatment in covariates:
        raise ToolError("The treatment cannot also be a covariate.")
    data = _complete(df, cols).reset_index(drop=True)
    _check_treatment(data, treatment)

    formula = f"{treatment} ~ " + " + ".join(_formula_term(data, c) for c in covariates)
    try:
        model = smf.logit(formula, data).fit(disp=0, maxiter=200)
    except Exception as exc:  # e.g. perfect separation
        raise ToolError(f"The propensity model could not be fitted: {exc}") from None
    ps = np.clip(model.predict(data).to_numpy(), 1e-6, 1 - 1e-6)
    t = data[treatment].to_numpy() == 1
    n1, n0 = int(t.sum()), int((~t).sum())

    # Discrimination: c-statistic (area under the ROC curve) from the Mann-Whitney U statistic.
    u = stats.mannwhitneyu(ps[t], ps[~t]).statistic
    c_stat = u / (n1 * n0)

    ci = model.conf_int()
    predictors = []
    for term in model.params.index:
        if term == "Intercept":
            continue
        predictors.append({
            "term": term, "odds_ratio": _num(math.exp(model.params[term]), 3),
            "odds_ratio_ci95": [_num(math.exp(ci.loc[term, 0]), 3), _num(math.exp(ci.loc[term, 1]), 3)],
            "p_value": _p(model.pvalues[term]),
        })
    predictors.sort(key=lambda r: r["p_value"] if r["p_value"] is not None else 1)

    def dist(x: np.ndarray) -> dict[str, Any]:
        q = np.percentile(x, [0, 5, 25, 50, 75, 95, 100])
        return {"mean": _num(x.mean(), 3), "min": _num(q[0], 3), "p5": _num(q[1], 3), "p25": _num(q[2], 3),
                "median": _num(q[3], 3), "p75": _num(q[4], 3), "p95": _num(q[5], 3), "max": _num(q[6], 3)}

    low, high = max(ps[t].min(), ps[~t].min()), min(ps[t].max(), ps[~t].max())
    outside = int(((ps < low) | (ps > high)).sum())
    extreme = int(((ps < 0.05) | (ps > 0.95)).sum())

    # Stabilized ATE weights: P(T=1)/ps for treated, P(T=0)/(1-ps) for untreated.
    p_treat = t.mean()
    weights = np.where(t, p_treat / ps, (1 - p_treat) / (1 - ps))

    def ess(w: np.ndarray) -> float:
        return float(w.sum() ** 2 / (w**2).sum())

    before = _balance_rows(data, treatment, covariates, None)
    after = _balance_rows(data, treatment, covariates, weights)
    balance = [{"covariate": b["covariate"], "smd_before": b["smd"], "smd_after_weighting": a["smd"]} for b, a in zip(before, after)]

    result: dict[str, Any] = {
        "dataset": dataset, "treatment": treatment, "covariates": covariates, "n": len(data),
        "treated": n1, "untreated": n0, "formula": formula,
        "c_statistic": _num(c_stat, 3),
        "c_statistic_note": "0.5 means the covariates do not predict treatment; above 0.8 the groups differ strongly and overlap may be poor.",
        "predictors_of_treatment": predictors,
        "propensity_treated": dist(ps[t]), "propensity_untreated": dist(ps[~t]),
        "overlap": {
            "common_support": [_num(low, 3), _num(high, 3)],
            "rows_outside_common_support": outside,
            "rows_with_extreme_scores": extreme,
            "extreme_note": "Scores below 0.05 or above 0.95 mean some people had almost no chance of the other group (positivity problem).",
        },
        "weights": {
            "type": "stabilized inverse probability of treatment weights (ATE)",
            "max": _num(weights.max(), 2),
            "effective_n_treated": _num(ess(weights[t]), 1), "effective_n_untreated": _num(ess(weights[~t]), 1),
        },
        "balance": balance,
        "balance_before": _balance_summary(before),
        "balance_after_weighting": _balance_summary(after),
        "balance_note": f"Covariates with absolute SMD above {SMD_THRESHOLD} are imbalanced. Weighting works if they fall below it.",
    }

    if outcome:
        y = data[outcome]
        if _kind(y) == "categorical":
            raise ToolError(f"The outcome '{outcome}' must be numeric or 0/1.")
        y_values = y.to_numpy(dtype=float)  # arrays, so fitted params are indexed by position
        binary = _is_binary(y)
        design = sm.add_constant(t.astype(float))
        unweighted = sm.WLS(y_values, design).fit(cov_type="HC1")
        weighted = sm.WLS(y_values, design, weights=weights).fit(cov_type="HC1")

        def effect(fit: Any) -> dict[str, Any]:
            lo, hi = fit.conf_int()[1]
            return {"estimate": _num(fit.params[1]), "ci95": [_num(lo), _num(hi)], "p_value": _p(fit.pvalues[1])}

        est: dict[str, Any] = {
            "outcome": outcome,
            "measure": "risk difference (share with outcome=1, treated minus untreated)" if binary
            else "difference in means (treated minus untreated)",
            "unweighted": effect(unweighted), "ipw_weighted": effect(weighted),
        }
        if binary:
            try:
                glm = sm.GLM(y_values, design, family=sm.families.Binomial(), var_weights=weights).fit(cov_type="HC1")
                lo, hi = glm.conf_int()[1]
                est["ipw_odds_ratio"] = {"odds_ratio": _num(math.exp(glm.params[1]), 3),
                                         "ci95": [_num(math.exp(lo), 3), _num(math.exp(hi), 3)], "p_value": _p(glm.pvalues[1])}
            except Exception:
                pass
        before_e, after_e = est["unweighted"]["estimate"], est["ipw_weighted"]["estimate"]
        if before_e:
            est["change_after_weighting_pct"] = _num((after_e - before_e) / abs(before_e) * 100, 1)
        est["note"] = (
            "The IPW estimate compares the whole sample as if everyone were treated vs untreated, assuming no "
            "unmeasured confounding and good overlap. Robust (HC1) intervals ignore uncertainty in the propensity model. "
            "The IPW odds ratio is a population-average (marginal) odds ratio; a covariate-adjusted regression odds ratio "
            "is conditional and is expected to be further from 1 even without confounding, so compare the two by "
            "direction and significance, and compare the risk difference with compare_groups."
        )
        result["effect_estimate"] = est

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
