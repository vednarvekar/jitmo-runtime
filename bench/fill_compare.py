"""Value fill (jitmo-style system prompt + JSON schema), llama-server vs inproc, same model.

  python bench/fill_compare.py [model.gguf]   (default: Granite 4.0-H Micro)
"""
import json, os, statistics as st, subprocess, sys, tempfile, time, urllib.request
EXE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runtime", "target", "release", "jitmo-runtime.exe")
SANDBOX = os.environ.get("JITMO_SANDBOX") or next((p for p in (r"V:\jitmo-sandbox", r"C:\V\jitmo-sandbox") if os.path.isdir(p)), r"V:\jitmo-sandbox")
CPU = SANDBOX + r"\llama-b12606-bin-win-cpu-x64"
M = sys.argv[1] if len(sys.argv) > 1 else SANDBOX + r"\models-new\granite-4.0-h-micro-Q4_K_M.gguf"
tmp = tempfile.mkdtemp(); cfg = os.path.join(tmp, "c.toml")
open(cfg, "w").write(f"""[server]\nport = 0\n[pacer]\nmode = "off"\n[budget]\nreserve_free_mb = 512\nidle_unload_secs = 0\n
[[models]]\nname = "inproc"\nengine = "inproc"\npath = '{M}'\nllama_server = '{CPU}\\llama-server.exe'\nctx_size = 2048\nlog_file = '{tmp}\\i.log'\n
[[models]]\nname = "server"\npath = '{M}'\nllama_server = '{CPU}\\llama-server.exe'\nctx_size = 2048\nlog_file = '{tmp}\\s.log'\n""")
pf = os.path.join(tmp, "p")
p = subprocess.Popen([EXE, "--config", cfg, "--port", "0", "--parent-pid", str(os.getpid()), "--port-file", pf, "--log-file", os.path.join(tmp, "r.log")], stdout=subprocess.DEVNULL)
while not os.path.exists(pf): time.sleep(0.1)
base = "http://127.0.0.1:" + open(pf).read().split("port=")[1].strip()
def post(path, b):
    r = urllib.request.Request(base + path, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))
SYS = ('Fill in the values for the tool "Send an email" from the user\'s request. Copy the words the user said; do not invent anything. '
       'Use an empty string for anything the user did not say.\n\nValues:\n- to: who the email is for\n- subject: what the email is about\n- body: the text of the email')
S = {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["to", "subject", "body"], "additionalProperties": False}
USERS = ["email priya that the meeting moved to 3pm", "send an email to raj saying I'll be late", "email the team about friday's demo",
         "mail mom that I reached home", "email sam the report is ready", "write to anna about the budget"]
for name in ("server", "inproc"):
    post("/admin/load", {"model": name})
    rows = []
    for k, u in enumerate(USERS):
        t0 = time.perf_counter()
        v = post("/v1/chat/completions", {"model": name, "temperature": 0, "max_tokens": 60, "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": u}],
                                          "response_format": {"type": "json_schema", "json_schema": {"name": "v", "schema": S}}})
        t = v["timings"]
        rows.append({"wall": (time.perf_counter() - t0) * 1000, "prompt_ms": t["prompt_ms"], "read": t["prompt_n"], "cache": t.get("cache_n", 0), "out": v["choices"][0]["message"]["content"]})
    w = rows[1:]  # first request is cold
    print(f"{name:7} fill p50 {st.median(r['wall'] for r in w):6.0f} ms | prompt p50 {st.median(r['prompt_ms'] for r in w):6.0f} ms | "
          f"tokens read {[r['read'] for r in w]} reused {[r['cache'] for r in w]}")
    print("        ", rows[1]["out"][:90])
    post("/admin/unload?model=" + name, None) if False else None
p.terminate()
