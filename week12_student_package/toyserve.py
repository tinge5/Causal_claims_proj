"""toyserve.py - a deterministic toy LLM serving simulator. PROVIDED: do not edit.

It models ONE kind of GPU server (H100-class, 80 GB, 8B-parameter model with grouped-query attention) serving the
bookstore agent from Weeks 7-11 as a closed loop: every simulated user runs 12-step tasks (about 3,100 prompt tokens
at the start, +400 tokens per step, about 140 output tokens per step, 0.3 s of tool time between steps) for 120
simulated seconds. Nothing here needs a GPU, a key or a network; results are identical on every laptop.

Run it:   python toyserve.py                       (uses CONFIG from deploy_lab.py, users 1 10 100)
          python toyserve.py --users 5 25          (other user counts)
          python toyserve.py --batching static --prefix-cache off --replicas 1     (try a config without editing)
It writes loadtest_results.json, which the self-check re-computes, so do not hand-edit it.

SIMPLIFICATIONS (say so in your report if they matter): users are split evenly over replicas; the ~3,000-token system
prompt is shared by every user, so with prefix caching it is processed once per replica: requests that arrive before the
first prompt is cached are COLD starts and pay for their whole 3,100-token prompt; later ones hit the cache (no eviction); a new request's prefill
stalls every running request for that step (no chunked prefill); output lengths are random but identical for every
config, so comparisons are fair. The quality numbers are a hypothetical sensitivity model, not a measurement of any
real model.

TWO KINDS OF RESULT: p95 TTFT/TPOT are steady-state (each replica's cold first request is left out and reported
separately as cold_ttft_s). Goodput is completed tasks: a setup that answers quickly but finishes little work does not
meet the targets (see SLO['min_tasks']).
"""
import argparse, heapq, json, math, os, random, sys

HBM_GB, RESERVE, BW, PARAMS = 80.0, 0.10, 3.35e12, 8.0e9      # GPU memory, safety reserve, bytes/s, parameters
KV_BF16 = 131072                                               # KV bytes per token in bf16 (Llama-3-8B-like)
PREFILL_TPS = 24700.0                                          # prefill tokens/s (40% of the H100 arithmetic peak)
STEPS_PER_TASK, FIRST_PROMPT, GROW, TOOL_S, SIM_S = 12, 3100, 400, 0.3, 120.0
SLO = {"p95_ttft_s": 1.5, "p95_tpot_s": 0.060, "min_quality": 0.86,
       "min_tasks": {10: 80, 100: 150}}                        # tasks that must COMPLETE in the 120 s run (goodput)
BASE_QUALITY = 0.88                                            # illustrative harness pass rate of the bf16 model
QUALITY_DROP = {"weight_bits": {16: 0.0, 8: 0.005, 4: 0.025}, "kv_bits": {16: 0.0, 8: 0.005}}   # illustrative
ALLOWED = {"batching": ("continuous", "static"), "weight_bits": (16, 8, 4), "kv_bits": (16, 8)}
DEFAULT_GPU_PRICE = 3.99                                       # $ per GPU-hour (illustrative list price)

def validate(cfg):
    """Return a list of problems with a CONFIG dict (empty list = fine)."""
    bad = []
    if not isinstance(cfg, dict): return ["CONFIG must be a dict"]
    for k in ("batching", "max_batch", "prefix_cache", "weight_bits", "kv_bits", "replicas"):
        if k not in cfg: bad.append(f"missing key '{k}'")
    if bad: return bad
    if cfg["batching"] not in ALLOWED["batching"]: bad.append("batching must be 'continuous' or 'static'")
    if cfg["weight_bits"] not in ALLOWED["weight_bits"]: bad.append("weight_bits must be 16, 8 or 4")
    if cfg["kv_bits"] not in ALLOWED["kv_bits"]: bad.append("kv_bits must be 16 or 8")
    if not (isinstance(cfg["max_batch"], int) and 1 <= cfg["max_batch"] <= 128): bad.append("max_batch must be an int from 1 to 128")
    if not isinstance(cfg["prefix_cache"], bool): bad.append("prefix_cache must be True or False")
    if not (isinstance(cfg["replicas"], int) and 1 <= cfg["replicas"] <= 4): bad.append("replicas must be an int from 1 to 4")
    return bad

def quality(cfg, base=BASE_QUALITY):
    return round(base - QUALITY_DROP["weight_bits"][cfg["weight_bits"]] - QUALITY_DROP["kv_bits"][cfg["kv_bits"]], 4)

def _out_len(seed, uid, task, step):
    r = random.Random(f"{seed}/{uid}/{task}/{step}")
    return int(min(1200, max(20, r.lognormvariate(math.log(110), 0.7))))

def _replica(users, cfg, seed):
    wbytes = PARAMS * cfg["weight_bits"] / 8.0
    kvb = KV_BF16 * cfg["kv_bits"] / 16.0
    pool = (HBM_GB * 1e9 * (1 - RESERVE) - wbytes) / kvb          # KV tokens that fit
    pending = [(0.05 * u, u) for u in users]; heapq.heapify(pending)
    state = {u: [0, 0] for u in users}                              # uid -> [task, step]
    waiting, running, ttft, tpot = [], [], [], []
    done_tasks = tokens = 0; peak_kv = 0.0; used = 0.0; t = 0.0
    warm = [not cfg["prefix_cache"]]; cold = []                      # prefix cache starts empty: early requests are cold starts

    def make(arr, u):
        task, step = state[u]
        prompt = FIRST_PROMPT + GROW * step
        new = (100 if step == 0 else GROW) if cfg["prefix_cache"] else prompt
        is_cold = not warm[0]
        if is_cold: new = prompt                                    # nothing cached yet: the whole prompt is processed
        out = _out_len(seed, u, task, step)
        return {"arr": arr, "u": u, "prompt": prompt, "new": new, "out": out, "left": out, "ctx": prompt, "first": True, "need": prompt + out, "cold": is_cold}

    def finish(r, now):
        nonlocal done_tasks, used
        used -= r["need"]
        st = state[r["u"]]; st[1] += 1
        if st[1] == STEPS_PER_TASK:
            st[1] = 0; st[0] += 1
            if now <= SIM_S: done_tasks += 1
        heapq.heappush(pending, (now + TOOL_S, r["u"]))

    while t < SIM_S:
        while pending and pending[0][0] <= t:
            a, u = heapq.heappop(pending); waiting.append(make(a, u))
        if not running and not waiting:
            if not pending: break
            t = pending[0][0]; continue
        if cfg["batching"] == "continuous":
            stall = 0.0
            while waiting and len(running) < cfg["max_batch"] and (used + waiting[0]["need"] <= pool or not running):
                r = waiting.pop(0); running.append(r); used += r["need"]; stall += r["new"] / PREFILL_TPS
            dt = stall + (wbytes + sum(r["ctx"] for r in running) * kvb) / BW
            t += dt; peak_kv = max(peak_kv, used / pool)
            for r in list(running):
                r["left"] -= 1; r["ctx"] += 1; tokens += 1
                if r["first"]: (cold if r["cold"] else ttft).append(t - r["arr"]); warm[0] = warm[0] or r["cold"]; r["first"] = False
                else: tpot.append(dt)
                if r["left"] == 0: running.remove(r); finish(r, t)
        else:                                                         # static: form a batch, run it to the end
            batch, stall = [], 0.0
            while waiting and len(batch) < cfg["max_batch"] and (used + waiting[0]["need"] <= pool or not batch):
                r = waiting.pop(0); batch.append(r); used += r["need"]; stall += r["new"] / PREFILL_TPS
            peak_kv = max(peak_kv, used / pool); alive = list(batch); first = True
            while alive and t < SIM_S + 60:
                lanes = sum(r["ctx"] for r in batch)                  # finished lanes still occupy their slot
                dt = (stall if first else 0.0) + (wbytes + lanes * kvb) / BW
                t += dt; first = False
                for r in list(alive):
                    r["left"] -= 1; r["ctx"] += 1; tokens += 1
                    if r["first"]: (cold if r["cold"] else ttft).append(t - r["arr"]); warm[0] = warm[0] or r["cold"]; r["first"] = False
                    else: tpot.append(dt)
                    if r["left"] == 0: alive.remove(r); finish(r, t)
    return {"ttft": ttft, "tpot": tpot, "tasks": done_tasks, "tokens": tokens, "peak_kv": peak_kv, "cold": cold}

def _pct(xs, q):
    if not xs: return float("nan")
    xs = sorted(xs); return xs[min(len(xs) - 1, int(q * len(xs)))]

def run(cfg, users, seed=7, gpu_price=DEFAULT_GPU_PRICE):
    """Simulate `users` closed-loop users; return a dict of metrics (all numbers rounded)."""
    probs = validate(cfg)
    if probs: raise ValueError("; ".join(probs))
    reps = cfg["replicas"]; parts = [_replica([u for u in range(users) if u % reps == k], cfg, seed) for k in range(reps)]
    ttft = [x for p in parts for x in p["ttft"]]; tpot = [x for p in parts for x in p["tpot"]]
    tasks = sum(p["tasks"] for p in parts); tokens = sum(p["tokens"] for p in parts)
    colds = [x for p in parts for x in p["cold"]]; need = SLO["min_tasks"].get(users)
    gpu_hours = reps * SIM_S / 3600.0
    return {"users": users, "p50_ttft_s": round(_pct(ttft, .5), 3), "p95_ttft_s": round(_pct(ttft, .95), 3),
            "p50_tpot_s": round(_pct(tpot, .5), 4), "p95_tpot_s": round(_pct(tpot, .95), 4),
            "cold_ttft_s": round(max(colds), 3) if colds else None,
            "tasks_done": tasks, "tokens_per_s": round(tokens / SIM_S, 1),
            "kv_peak_frac": round(max(p["peak_kv"] for p in parts), 3),
            "tasks_per_hour": round(tasks * 3600.0 / SIM_S, 1),
            "cost_per_1k_busy": round(gpu_hours * gpu_price / tasks * 1000, 2) if tasks else None,
            "meets_latency": bool(ttft and tpot and _pct(ttft, .95) <= SLO["p95_ttft_s"] and _pct(tpot, .95) <= SLO["p95_tpot_s"]),
            "meets_goodput": (tasks >= need) if need else None,
            "meets_slo": bool(ttft and tpot and _pct(ttft, .95) <= SLO["p95_ttft_s"] and _pct(tpot, .95) <= SLO["p95_tpot_s"]
                              and (need is None or tasks >= need))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, nargs="*", default=[1, 10, 100])
    ap.add_argument("--batching"); ap.add_argument("--max-batch", type=int); ap.add_argument("--prefix-cache", choices=["on", "off"])
    ap.add_argument("--weight-bits", type=int); ap.add_argument("--kv-bits", type=int); ap.add_argument("--replicas", type=int)
    ap.add_argument("--gpu-price", type=float, default=None); ap.add_argument("--module", default="deploy_lab")
    a = ap.parse_args()
    sys.path.insert(0, os.getcwd())
    try:
        import importlib; M = importlib.import_module(a.module); cfg = dict(M.CONFIG)
        price = a.gpu_price or (getattr(M, "CHOICE", {}) or {}).get("gpu_price_hr") or DEFAULT_GPU_PRICE
    except Exception as e:
        print(f"(could not read CONFIG from {a.module}.py: {type(e).__name__}; using defaults)"); price = a.gpu_price or DEFAULT_GPU_PRICE
        cfg = {"batching": "static", "max_batch": 8, "prefix_cache": False, "weight_bits": 16, "kv_bits": 16, "replicas": 1}
    for k, v in (("batching", a.batching), ("max_batch", a.max_batch), ("weight_bits", a.weight_bits), ("kv_bits", a.kv_bits), ("replicas", a.replicas)):
        if v is not None: cfg[k] = v
    if a.prefix_cache: cfg["prefix_cache"] = (a.prefix_cache == "on")
    probs = validate(cfg)
    if probs: sys.exit("CONFIG problems: " + "; ".join(probs))
    res = [run(cfg, u, gpu_price=price) for u in a.users]
    print("config:", cfg, " gpu price: $%.2f/h" % price, " quality (hypothetical model): %.3f" % quality(cfg))
    print(f"{'users':>5} {'p50 TTFT':>9} {'p95 TTFT':>9} {'cold TTFT':>10} {'p50 TPOT':>9} {'p95 TPOT':>9} {'tok/s':>8} {'tasks':>6} {'$/1k busy':>11}  SLO")
    for r in res:
        print(f"{r['users']:>5} {r['p50_ttft_s']:>8.2f}s {r['p95_ttft_s']:>8.2f}s {(r['cold_ttft_s'] or 0):>9.2f}s {r['p50_tpot_s']*1000:>7.1f}ms {r['p95_tpot_s']*1000:>7.1f}ms {r['tokens_per_s']:>8.0f} {r['tasks_done']:>6} {str(r['cost_per_1k_busy']):>11}  {'MEETS' if r['meets_slo'] else 'misses'}")
    print(f"targets: p95 TTFT <= {SLO['p95_ttft_s']} s, p95 TPOT <= {SLO['p95_tpot_s']*1000:.0f} ms, quality >= {SLO['min_quality']}, "
          f"completed tasks >= {SLO['min_tasks'][10]} at 10 users and >= {SLO['min_tasks'][100]} at 100 users")
    json.dump({"config": cfg, "gpu_price_hr": price, "results": res}, open("loadtest_results.json", "w"), indent=1)
    print("(saved loadtest_results.json)")

if __name__ == "__main__":
    main()
