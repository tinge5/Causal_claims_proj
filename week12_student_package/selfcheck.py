"""Week 12 deployment checkpoint self-check.   Usage:  python selfcheck.py [--health http://localhost:8000/health]

Reads deploy_lab.py, REPORT.md, deploy/ and loadtest_results.json in this folder, prints the checklist and saves
week12_selfcheck_report.txt. Submit that report with your files; the TA re-runs this same check, so it cannot be faked.
Safe to run any time; unfinished TODOs show as 'not yet'. The check never starts your agent (a --health URL is only fetched).
"""
import importlib, json, os, re, sys, time, urllib.request
sys.path.insert(0, os.getcwd())
import toyserve as T
import shop as S

try:
    M = importlib.import_module("deploy_lab")
except Exception as e:
    print(f"Could not import deploy_lab.py: {type(e).__name__}: {e}"); sys.exit(1)

results = []            # (code, label, points_earned, points_possible, status, message)
def check(code, label, pts, fn):
    try:
        got, msg = fn(); results.append((code, label, got, pts, "ok" if got == pts else ("part" if got else "fail"), msg or ""))
    except NotImplementedError as e:
        results.append((code, label, 0, pts, "todo", f"not yet ({e})"))
    except AssertionError as e:
        results.append((code, label, 0, pts, "fail", str(e) or "assertion failed"))
    except Exception as e:
        results.append((code, label, 0, pts, "fail", f"{type(e).__name__}: " + " ".join(str(e).split())[:110]))

def eq(a, b, tol=0.01): return abs(a - b) <= tol * max(1.0, abs(b))
def expect(cond, msg):
    if not cond: raise AssertionError(msg)

# ---------------- Part A ----------------
def a1():
    expect(M.kv_bytes_per_token() == 131072, f"default should be 131072, got {M.kv_bytes_per_token()}")
    expect(M.kv_bytes_per_token(kv_heads=32) == 524288, "32 KV heads should give 524288 (4x larger)")
    expect(M.kv_bytes_per_token(80, 8, 128, 2) == 327680, "80 layers, 8 heads, 128, bf16 should give 327680")
    expect(M.kv_bytes_per_token(nbytes=1) == 65536, "one byte per number should halve it to 65536")
    return 4, "128 KiB per token and its variants"
def a2():
    for ctx, want in ((4096, 104), (8192, 52), (32768, 13)):
        got = M.max_users(ctx); expect(got == want, f"max_users({ctx}) should be {want}, got {got}")
    got = M.max_users(4096, weights_gb=4, kv_bytes=65536); expect(got == 253, f"4-bit weights and 8-bit KV at 4096 should give 253, got {got}")
    return 4, "52 users at 8k on one 80 GB GPU"
def a3():
    g = M.api_cost_per_1k_tasks(62400, 55000, 1800, 3, 15); expect(eq(g, 65.70, 0.002), f"with caching should be 65.70, got {g}")
    g = M.api_cost_per_1k_tasks(62400, 0, 1800, 3, 15); expect(eq(g, 214.20, 0.002), f"without caching should be 214.20, got {g}")
    g = M.api_cost_per_1k_tasks(10000, 0, 500, 1, 2, 0.1); expect(eq(g, 11.0, 0.002), f"(10000,0,500,1,2) should be 11.0, got {g}")
    return 4, "$65.70 vs $214.20 per 1,000 tasks"
def a4():
    g = M.gpu_cost_per_1k_tasks(3.99, 1, 9000, 0.5); expect(eq(g, 0.8867, 0.005), f"(3.99, 1, 9000, 0.5) should be about 0.887, got {g}")
    g = M.gpu_cost_per_1k_tasks(2.0, 3, 1000, 1.0); expect(eq(g, 6.0, 0.005), f"(2, 3, 1000, 1.0) should be 6.0, got {g}")
    expect(M.gpu_cost_per_1k_tasks(2.0, 1, 1000, 0.25) > M.gpu_cost_per_1k_tasks(2.0, 1, 1000, 1.0), "a less busy GPU must cost more per task")
    return 4, "idle time shows up in the price"
def a5():
    g = M.breakeven_tasks_per_month(3.99, 1, 65.70); expect(abs(g - 43726) <= 60, f"(3.99, 1, 65.70) should be about 43,726, got {g}")
    g = M.breakeven_tasks_per_month(2.0, 2, 40.0, hours=100); expect(abs(g - 10000) <= 20, f"(2, 2, 40, hours=100) should be 10,000, got {g}")
    return 4, "about 43,700 tasks a month"

# ---------------- Part B ----------------
CFG = getattr(M, "CONFIG", {})
cache = {}
def sim(users):
    if users not in cache: cache[users] = T.run(CFG, users, gpu_price=(getattr(M, "CHOICE", {}) or {}).get("gpu_price_hr") or T.DEFAULT_GPU_PRICE)
    return cache[users]
STARTER_CFG = {"batching": "static", "max_batch": 8, "prefix_cache": False, "weight_bits": 16, "kv_bits": 16, "replicas": 1}
def b1():
    p = T.validate(CFG); expect(not p, "; ".join(p))
    if CFG == STARTER_CFG: raise NotImplementedError("CONFIG is still the starter setting: tune it")
    return 2, f"{CFG['batching']}, batch {CFG['max_batch']}, {CFG['replicas']} replica(s)"
def need_cfg():
    p = T.validate(CFG)
    if p: raise NotImplementedError("fix CONFIG first")
def b2():
    need_cfg()
    if not os.path.exists("loadtest_results.json"): raise NotImplementedError("run python toyserve.py to create loadtest_results.json")
    d = json.load(open("loadtest_results.json"))
    expect(d.get("config") == CFG, "loadtest_results.json was made with a different CONFIG: run python toyserve.py again")
    for r in d["results"]:
        if r["users"] in (1, 10, 100):
            now = sim(r["users"])
            for k, v in now.items():
                expect(k in r, f"results file lacks '{k}': run python toyserve.py again")
                same = (r[k] == v) if (isinstance(v, (bool, str)) or v is None or isinstance(v, int)) else (isinstance(r[k], (int, float)) and eq(r[k], v, 0.02))
                expect(same, f"'{k}' for {r['users']} users is {r[k]} in the file but {v} in a fresh run: run python toyserve.py again, do not edit the file")
    expect({r["users"] for r in d["results"]} >= {1, 10, 100}, "results must include 1, 10 and 100 users")
    return 3, "results file matches a fresh run"
def b3():
    need_cfg(); r = sim(10)
    expect(r["meets_slo"], f"10 users: p95 TTFT {r['p95_ttft_s']} s (<= {T.SLO['p95_ttft_s']}), p95 TPOT {r['p95_tpot_s']*1000:.0f} ms (<= {T.SLO['p95_tpot_s']*1000:.0f}), tasks completed {r['tasks_done']} (need >= {T.SLO['min_tasks'][10]})")
    return 4, f"p95 TTFT {r['p95_ttft_s']} s, TPOT {r['p95_tpot_s']*1000:.0f} ms, {r['tasks_done']} tasks done (cold start {r['cold_ttft_s']} s)"
def b4():
    need_cfg(); r = sim(100)
    expect(r["meets_slo"], f"100 users: p95 TTFT {r['p95_ttft_s']} s (<= {T.SLO['p95_ttft_s']}), p95 TPOT {r['p95_tpot_s']*1000:.0f} ms (<= {T.SLO['p95_tpot_s']*1000:.0f}), tasks completed {r['tasks_done']} (need >= {T.SLO['min_tasks'][100]})")
    return 5, f"p95 TTFT {r['p95_ttft_s']} s, TPOT {r['p95_tpot_s']*1000:.0f} ms, {r['tasks_done']} tasks done (cold start {r['cold_ttft_s']} s)"
def b5():
    need_cfg(); base = (M.CHOICE or {}).get("harness_pass_rate")
    if base is None: raise NotImplementedError("put your harness pass rate in CHOICE['harness_pass_rate']")
    expect(isinstance(base, (int, float)) and 0.3 <= base <= 1.0, "harness_pass_rate should be a fraction such as 0.88")
    q = T.quality(CFG, base); expect(q >= T.SLO["min_quality"], f"quality after quantization is {q:.3f}, below the {T.SLO['min_quality']} bar")
    return 2, f"quality {q:.3f} >= {T.SLO['min_quality']}"
def b6():
    need_cfg(); expect(sim(10)["meets_slo"] and sim(100)["meets_slo"], "meet the targets first")
    price = (getattr(M, "CHOICE", {}) or {}).get("gpu_price_hr") or T.DEFAULT_GPU_PRICE
    for k in range(1, CFG["replicas"]):                               # would fewer replicas, same other settings, also meet every target?
        c = dict(CFG, replicas=k)
        if all(T.run(c, u, gpu_price=price)["meets_slo"] for u in (10, 100)):
            raise AssertionError(f"you use {CFG['replicas']} replicas, but {k} already meets every target with your other settings")
    return 2, f"{CFG['replicas']} replica(s); no smaller count works with your settings"
def b7():
    need_cfg(); c = M.CHOICE or {}; env = c.get("environment"); claimed = c.get("claimed_cost_per_1k_tasks")
    if env is None or claimed is None: raise NotImplementedError("fill environment and claimed_cost_per_1k_tasks in CHOICE")
    cached = 55000 if CFG["prefix_cache"] else 0
    if env == "laptop": want = 0.0
    elif env == "hosted_api":
        need = [c.get("api_price_in_per_m"), c.get("api_price_out_per_m")]; expect(all(isinstance(x, (int, float)) for x in need), "give api_price_in_per_m and api_price_out_per_m")
        want = (62400 - cached) * need[0] / 1e6 * 1000 + cached * need[0] * 0.10 / 1e6 * 1000 + 1800 * need[1] / 1e6 * 1000
    elif env in ("gpu_cloud", "hyperscaler"):
        price, u = c.get("gpu_price_hr"), c.get("expected_gpu_utilization"); expect(isinstance(price, (int, float)) and isinstance(u, (int, float)) and 0 < u <= 1, "give gpu_price_hr and expected_gpu_utilization (0 to 1)")
        cap = sim(100)["tasks_per_hour"]; expect(cap > 0, "your CONFIG finishes no tasks at 100 users")
        want = price * CFG["replicas"] / (cap * u) * 1000
    else: raise AssertionError("environment must be laptop, hosted_api, gpu_cloud or hyperscaler")
    expect(isinstance(claimed, (int, float)), "claimed_cost_per_1k_tasks must be a number")
    expect(abs(claimed - want) <= 0.15 * max(want, 0.05), f"you claim ${claimed:.2f} per 1,000 tasks; recomputing from your own numbers gives ${want:.2f}")
    return 2, f"claimed ${claimed:.2f}, recomputed ${want:.2f}"

# ---------------- Part C ----------------
def c1():
    s = S.Shop()
    for i in range(20): S.retry(s, M.place_order, s, "DL-101", 1, idem_key=M.make_key("run1", i))
    expect(len(s.charges) == 20, f"20 orders were charged {len(s.charges)} times (duplicates on retry)")
    ids = {c[0] for c in s.charges}; expect(len(ids) == 20, "order ids must be unique")
    s2 = S.Shop(); a = M.place_order(s2, "X", 1, idem_key="k"); b = M.place_order(s2, "X", 1, idem_key="k")
    expect(a == b and len(s2.charges) == 1, "the same key twice must return the same order and charge once")
    s3 = S.Shop(); M.place_order(s3, "X", 1, idem_key="a"); M.place_order(s3, "X", 1, idem_key="b")
    expect(len(s3.charges) == 2, "different keys are different orders")
    return 6, "20 orders, 20 charges, despite lost responses"
def c2():
    k1 = M.make_key("run42", 7); time.sleep(0.02); k2 = M.make_key("run42", 7)
    expect(k1 == k2, "the same run and step must give the same key (no clock)")
    expect(M.make_key("run42", 8) != k1 and M.make_key("run43", 7) != k1, "a different step or run must give a different key")
    expect(isinstance(k1, str) and k1, "the key must be a non-empty string"); return 3, "key built from run and step"
def read(path): return open(path, encoding="utf-8").read() if os.path.exists(path) else None
def c3():
    t = read("deploy/RUN.md")
    if t is None: raise NotImplementedError("create deploy/RUN.md from the template")
    expect(re.search(r"^Command:\s*\S", t, re.M) and not re.search(r"^Command:\s*<", t, re.M), "RUN.md needs a line 'Command: ...' with your real one-command start")
    expect(re.search(r"^Health:\s*\S", t, re.M) and not re.search(r"^Health:\s*<", t, re.M), "RUN.md needs a line 'Health: ...' (URL or command) and what OK looks like")
    expect(re.search(r"^Config:\s*\S", t, re.M) and not re.search(r"^Config:\s*<", t, re.M), "RUN.md needs a line 'Config: ...' saying where secrets and settings live"); return 3, "one command, health, config"
def c4():
    t = read("deploy/runbook.md")
    if t is None: raise NotImplementedError("create deploy/runbook.md from the template")
    for n in (1, 2, 3):
        m = re.search(rf"^## Failure {n}\b(.*?)(?=^## |\Z)", t, re.M | re.S); expect(m, f"missing a '## Failure {n}' section")
        body = m.group(1)
        for lab in ("Detect:", "Act:", "Roll back:"):
            expect(re.search(rf"^{re.escape(lab)}\s*(?!<)\S", body, re.M), f"Failure {n}: fill the '{lab}' line")
    return 3, "three failures, each with detect, act, roll back"

check("A1", "kv_bytes_per_token", 4, a1); check("A2", "max_users", 4, a2); check("A3", "api_cost_per_1k_tasks", 4, a3)
check("A4", "gpu_cost_per_1k_tasks", 4, a4); check("A5", "breakeven_tasks_per_month", 4, a5)
check("B1", "CONFIG tuned and valid", 2, b1); check("B2", "loadtest_results.json matches a fresh run", 3, b2)
check("B3", "targets met at 10 users", 4, b3); check("B4", "targets met at 100 users", 5, b4)
check("B5", "quality bar after quantization", 2, b5); check("B6", "fewest replicas that work", 2, b6); check("B7", "claimed cost matches your numbers", 2, b7)
check("C1", "idempotent orders (sequential retries)", 6, c1); check("C2", "make_key", 3, c2)
check("C3", "deploy/RUN.md", 3, c3); check("C4", "deploy/runbook.md structure", 3, c4)

OUT = []
def say(x=""): print(x); OUT.append(x)
G = getattr(M, "GROUP", None)
names_ok = isinstance(G, (list, tuple)) and 4 <= len(G) <= 5 and all(isinstance(p, (list, tuple)) and len(p) == 2 and isinstance(p[0], str) and p[0].strip() and p[0].strip() not in ("Your Name",) and not re.fullmatch(r"Name \d", p[0].strip()) for p in G) and getattr(M, "GROUP_NAME", "Group ?") != "Group ?"
icon = {"ok": "PASS", "part": "PART", "fail": "FAIL", "todo": "...."}
say(f"\nWeek 12 deployment checkpoint self-check   {time.strftime('%Y-%m-%d %H:%M')}")
say(f"Group: {getattr(M, 'GROUP_NAME', '?')}  ({len(G) if isinstance(G, (list, tuple)) else 0} members): " + ("; ".join(f"{n} ({r})" for n, r in G) if names_ok else "NOT SET - fill GROUP_NAME and 4 or 5 real names in GROUP") + "\n" + "-" * 92)
for code, label, got, pts, st, msg in results: say(f"[{icon[st]}] {code} {label:<42} {got}/{pts}  {msg}")
auto = sum(r[2] for r in results); total = sum(r[3] for r in results); done = sum(1 for r in results if r[4] == "ok")
say("-" * 92); say(f"COMPLETION CHECKLIST: {done}/{len(results)} items"); say(f"AUTOGRADED POINTS: {auto}/{total}")
if not names_ok: say("WARNING: GROUP is not set (4 or 5 real names and a group name); the TA cannot record your credit.")
rep = read("REPORT.md")
if rep is None: say("REPORT.md: missing (copy REPORT_template.md)")
else:
    ph = len(re.findall(r"<fill|TODO|<your", rep)); words = len(rep.split())
    secs = [h for h in re.findall(r"^## (\d)\.", rep, re.M)]
    say(f"REPORT.md: {words} words, sections found: {','.join(secs) or 'none'}, unfilled placeholders: {ph}" + ("   <- replace every <fill> and TODO" if ph else ""))
say("(Parts D, E and F (45 points) and the quality of your runbook are read by the TA against the rubric; they are not scored here.)")
if "--health" in sys.argv:
    try: url = sys.argv[sys.argv.index("--health") + 1]; code = urllib.request.urlopen(url, timeout=5).status; say(f"Health URL {url}: HTTP {code}")
    except Exception as e: say(f"Health URL not reachable ({type(e).__name__}); that is informational only")
try: open("week12_selfcheck_report.txt", "w", encoding="utf-8").write("\n".join(OUT) + "\n"); print("\n(saved to week12_selfcheck_report.txt)")
except OSError: pass
