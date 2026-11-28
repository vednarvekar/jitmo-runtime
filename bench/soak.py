"""Soak test: hours of jitmo-like use; looks for memory growth, errors and slowdowns.

Three models, as jitmo uses them: the 270M router on inproc (pinned) and on llama-server for
tool picks, and Granite 4.0-H Micro on inproc for value fills (both unpinned: idle-unloaded
after 60 s). A loop of short requests (pick, fill, sometimes a stream or a cancel), idle gaps
(so unpinned models unload and load again), and a killed model process every 30 min.
$JITMO_RUNTIME_EXE runs a copy of the exe, so the source can be rebuilt meanwhile.
Every 30 s it samples the runtime's and the children's memory.

  python bench/soak.py --hours 3
Writes bench/out/soak/<stamp>.jsonl (samples + requests) and a summary at the end.
"""
import argparse, ctypes, ctypes.wintypes as wt, json, os, random, signal, statistics as st, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.environ.get("JITMO_RUNTIME_EXE") or os.path.join(HERE, "..", "runtime", "target", "release", "jitmo-runtime.exe")
# The sandbox (models, llama.cpp builds): $JITMO_SANDBOX, else V:\jitmo-sandbox or C:\V\jitmo-sandbox.
SANDBOX = os.environ.get("JITMO_SANDBOX") or next((p for p in (r"V:\jitmo-sandbox", r"C:\V\jitmo-sandbox") if os.path.isdir(p)), r"V:\jitmo-sandbox")
CPU_DIR = SANDBOX + r"\llama-b12606-bin-win-cpu-x64"
ROUTER = SANDBOX + r"\models\gemma-3-270m-it-router-Q4_K_M.gguf"
GRANITE = SANDBOX + r"\models-new\granite-4.0-h-micro-Q4_K_M.gguf"
OUT = os.path.join(HERE, "out", "soak")

PICK = "Pick the tool number for the request, or 0 if no tool fits.\n1: Send an email\n2: Set a reminder\n3: Play music\n4: Search the web"
FILL = 'Fill in the values for the tool "Send an email" from the request.\n\nValues:\n- to: who\n- body: the text'
USERS = ["email priya the notes", "remind me to stretch", "play lofi", "search flights to goa", "what's 2+2", "email raj that I'm late"]
SCHEMA = {"type": "object", "properties": {"to": {"type": "string"}, "body": {"type": "string"}}, "required": ["to", "body"]}


class PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]


def proc_mem(pid):
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x1000 | 0x0010, False, pid)
    if not h:
        return None
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
    handles = wt.DWORD()
    k32.GetProcessHandleCount(h, ctypes.byref(handles))
    k32.CloseHandle(h)
    return {"ws_mb": round(c.WorkingSetSize / 2**20, 1), "private_mb": round(c.PrivateUsage / 2**20, 1), "handles": handles.value} if ok else None


def req(base, method, path, body=None, headers=None, timeout=300):
    data = json.dumps(body).encode() if body is not None else (b"" if method == "POST" else None)
    h = {"Content-Type": "application/json"} if body is not None else {}
    h.update(headers or {})
    r = urllib.request.Request(base + path, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            raw = resp.read()
            return resp.status, (json.loads(raw) if raw[:1] == b"{" else {})
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except ValueError:
            return e.code, {}
    except Exception as e:
        return 0, {"error": {"code": "client", "message": str(e)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=3.0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    out = open(os.path.join(OUT, time.strftime("%Y%m%d-%H%M%S") + ".jsonl"), "w")
    log = lambda rec: (out.write(json.dumps(rec) + "\n"), out.flush())
    tmp = tempfile.mkdtemp(prefix="soak-")
    cfg = os.path.join(tmp, "soak.toml")
    open(cfg, "w").write(f"""[server]
port = 0
[budget]
reserve_free_mb = 512
idle_unload_secs = 60
[[models]]
name = "inproc"
engine = "inproc"
pinned = true
path = '{ROUTER}'
llama_server = '{CPU_DIR}\\llama-server.exe'
ctx_size = 2048
log_file = '{tmp}\\inproc.log'
[[models]]
name = "server"
path = '{ROUTER}'
llama_server = '{CPU_DIR}\\llama-server.exe'
ctx_size = 2048
log_file = '{tmp}\\server.log'
[[models]]
name = "granite"
engine = "inproc"
path = '{GRANITE}'
llama_server = '{CPU_DIR}\\llama-server.exe'
ctx_size = 2048
log_file = '{tmp}\\granite.log'
""")
    pf = os.path.join(tmp, "port")
    proc = subprocess.Popen([EXE, "--config", cfg, "--port", "0", "--parent-pid", str(os.getpid()), "--port-file", pf,
                             "--log-file", os.path.join(tmp, "runtime.log")], stdout=subprocess.DEVNULL)
    for _ in range(100):
        if os.path.exists(pf):
            break
        time.sleep(0.1)
    base = "http://127.0.0.1:" + open(pf).read().split("port=")[1].strip()
    print("soak:", a.hours, "h; runtime at", base, "logs in", tmp, flush=True)
    req(base, "POST", "/admin/load", {"model": "inproc"})

    end = time.time() + a.hours * 3600
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            _, s = req(base, "GET", "/stats")
            children = {m["name"]: {"state": m.get("state"), **((m.get("child") or {}) and {k: (m["child"] or {}).get(k) for k in ("pid", "working_set_mb", "private_mb")})}
                        for m in s.get("models", [])}
            log({"t": time.time(), "kind": "sample", "runtime": proc_mem(proc.pid), "children": children,
                 "counters": {k: v for k, v in s.items() if isinstance(v, (int, float))} | (s.get("counters") or {})})
            stop.wait(30)

    threading.Thread(target=sampler, daemon=True).start()
    rng = random.Random(1)
    next_kill = time.time() + 1800
    n = 0
    while time.time() < end:
        n += 1
        kind = rng.choices(["pick", "fill", "stream", "cancel"], [0.6, 0.3, 0.07, 0.03])[0]
        model = "granite" if kind == "fill" else ("inproc" if rng.random() < 0.8 else "server")
        u = rng.choice(USERS)
        body = {"model": model, "temperature": 0, "messages": [{"role": "system", "content": PICK if kind == "pick" else FILL}, {"role": "user", "content": u}]}
        if kind == "pick":
            body.update(max_tokens=1, grammar="root ::= [0-4]")
        elif kind == "fill":
            body.update(max_tokens=40, response_format={"type": "json_schema", "json_schema": {"name": "v", "schema": SCHEMA}})
        else:
            body.update(max_tokens=200, stream=(kind == "stream"))
        t0 = time.perf_counter()
        if kind == "cancel":
            rid = f"soak-{n}"
            th = threading.Thread(target=lambda: req(base, "DELETE", f"/v1/requests/{rid}") if not time.sleep(0.5) else None)
            th.start()
            code, v = req(base, "POST", "/v1/chat/completions", body, headers={"X-Jitmo-Request-Id": rid})
            th.join()
        elif kind == "stream":
            try:
                r = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(r, timeout=300) as resp:
                    sse = resp.read().decode()
                code, v = (200 if "[DONE]" in sse and '"error"' not in sse else 599), {}
            except Exception as e:
                code, v = 0, {"error": {"code": "client", "message": str(e)}}
        else:
            code, v = req(base, "POST", "/v1/chat/completions", body)
        log({"t": time.time(), "kind": "req", "type": kind, "model": model, "status": code, "ms": round((time.perf_counter() - t0) * 1000, 1),
             "err": (v.get("error") or {}).get("code") if isinstance(v, dict) else None})
        if time.time() > next_kill:
            next_kill += 1800
            _, s = req(base, "GET", "/stats")
            pid = [(m.get("child") or {}).get("pid") for m in s.get("models", []) if m["name"] == "inproc"][0]
            if pid:
                os.kill(pid, signal.SIGTERM)
                log({"t": time.time(), "kind": "kill", "pid": pid})
        # Mostly busy, sometimes idle long enough for the unpinned model to unload.
        time.sleep(rng.choice([0.2, 0.5, 1.0, 2.0]) if rng.random() > 0.01 else 75)
    stop.set()
    time.sleep(1)
    proc.terminate()
    out.close()
    summarize(out.name)


def summarize(path):
    rows = [json.loads(l) for l in open(path)]
    reqs = [r for r in rows if r["kind"] == "req"]
    samples = [r for r in rows if r["kind"] == "sample" and r.get("runtime")]
    kills = [r for r in rows if r["kind"] == "kill"]
    t0 = rows[0]["t"]
    by = {}
    for r in reqs:
        key = r["status"] if r["status"] == 200 else f'{r["status"]} {r["err"]}'
        by[key] = by.get(key, 0) + 1
    print(f"\n{(rows[-1]['t'] - t0) / 3600:.2f} h, {len(reqs)} requests, {len(kills)} injected crashes")
    print("statuses:", by)
    for typ in ("pick", "fill"):
        ms = [r["ms"] for r in reqs if r["type"] == typ and r["status"] == 200]
        if ms:
            half = len(ms) // 2
            print(f"{typ}: p50 {st.median(ms):.0f} ms (first half {st.median(ms[:half] or ms):.0f}, second half {st.median(ms[half:]):.0f}), p99 {sorted(ms)[int(len(ms) * 0.99)]:.0f} ms")
    if len(samples) >= 4:
        q = max(1, len(samples) // 6)
        first, last = samples[:q], samples[-q:]
        for k in ("private_mb", "ws_mb", "handles"):
            f, l = st.mean(s["runtime"][k] for s in first), st.mean(s["runtime"][k] for s in last)
            print(f"runtime {k}: first sixth {f:.1f}, last sixth {l:.1f} ({l - f:+.1f})")
        ip = [s["children"].get("inproc", {}).get("private_mb") for s in samples]
        ip = [x for x in ip if x]
        if ip:
            print(f"inproc worker private_mb: min {min(ip):.0f}, max {max(ip):.0f}, last {ip[-1]:.0f}")
    print("data:", path)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--summary":
        summarize(sys.argv[2])
    else:
        main()
