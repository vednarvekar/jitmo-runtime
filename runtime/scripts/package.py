"""Build a one-folder release: dist/jitmo-runtime-<version>-win-x64/ and a .zip of it.

Contents:
  jitmo-runtime.exe        the runtime (also the in-process engine worker)
  jitmo-runtime.toml       a portable config: every path is relative to this folder
  llama/                   llama.cpp b12606 (CPU build): llama.dll + ggml DLLs for engine = "inproc",
                           llama-server.exe for engine = "llama-server"; licenses included
  models/                  put the .gguf files here (not shipped: see README.txt)
  README.txt

  python runtime/scripts/package.py [--no-build] [--llama <b12606 build dir>] [--models-from <dir>]
--models-from copies the config's model files in too (a fully offline bundle).
"""
import argparse, os, re, shutil, subprocess, sys, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.normpath(os.path.join(HERE, ".."))
REPO = os.path.normpath(os.path.join(RUNTIME, ".."))
SANDBOX = os.environ.get("JITMO_SANDBOX") or next((p for p in (r"V:\jitmo-sandbox", r"C:\V\jitmo-sandbox") if os.path.isdir(p)), r"V:\jitmo-sandbox")

# What the runtime needs from a llama.cpp b12606 Windows release (the other tools are left out).
LLAMA_FILES = ["llama.dll", "ggml.dll", "ggml-base.dll", "ggml-rpc.dll", "libomp.dll", "llama-server.exe",
               "llama-server-impl.dll", "llama-common.dll", "mtmd.dll", "LICENSE-LLVM-OpenMP"]
LLAMA_GLOBS = [r"^ggml-cpu-.*\.dll$"]

MODELS = {
    "router": "gemma-3-270m-it-router-Q4_K_M.gguf",
    "values": "granite-4.0-h-micro-Q4_K_M.gguf",
}

CONFIG = """# jitmo-runtime: portable config. Every path is relative to this file's folder.
# Reference: docs/06-runtime-api.md in https://github.com/vednarvekar/jitmo-runtime

[server]
host = "127.0.0.1"
port = 8090                # 0 = any free port (printed as JITMO_RUNTIME_LISTENING port=<n>)

[budget]
memory_cap_mb = "auto"
reserve_free_mb = 1024     # refuse to load if less than this would stay free
pressure_free_mb = 1024
critical_free_mb = 500
idle_unload_secs = 90

[pacer]
mode = "auto"

# Tool picks: the small tuned router, always loaded.
[[models]]
name = "router"
engine = "inproc"
pinned = true
path = 'models\\{router}'
llama_server = 'llama\\llama-server.exe'
ctx_size = 2048

# Value fills: Granite 4.0-H Micro (best at filling values in jitmo's bake-off).
[[models]]
name = "values"
engine = "inproc"
path = 'models\\{values}'
llama_server = 'llama\\llama-server.exe'
ctx_size = 2048
"""

README = """jitmo-runtime {version} (Windows x64)
=====================================

Runs small language models locally, inside a RAM budget, without freezing the PC.
OpenAI-style API on http://127.0.0.1:8090/v1 (chat completions, embeddings, chains).

1. Put the model files in models\\ (names as in jitmo-runtime.toml):
     {router}   (the tuned router, from the jitmo project)
     {values}   (https://huggingface.co/ibm-granite, Q4_K_M GGUF)
2. Run jitmo-runtime.exe (it reads jitmo-runtime.toml next to it).
3. Check http://127.0.0.1:8090/health

As a child of your app: jitmo-runtime.exe --port 0 --parent-pid <pid> --port-file <file>
Docs: https://github.com/vednarvekar/jitmo-runtime/tree/main/docs

Third-party: llama.cpp (MIT, llama\\LICENSE-llama.cpp), LLVM OpenMP (llama\\LICENSE-LLVM-OpenMP).
"""


def version():
    m = re.search(r'^version\s*=\s*"([^"]+)"', open(os.path.join(RUNTIME, "Cargo.toml"), encoding="utf-8").read(), re.M)
    return m.group(1) if m else "0.0.0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--llama", default=os.path.join(SANDBOX, "llama-b12606-bin-win-cpu-x64"))
    ap.add_argument("--models-from", help="folder(s) to copy the config's model files from (searched recursively)")
    ap.add_argument("--out", default=os.path.join(REPO, "dist"))
    a = ap.parse_args()

    if not a.no_build:
        subprocess.run(["cargo", "build", "--release"], cwd=RUNTIME, check=True)
    ver = version()
    name = f"jitmo-runtime-{ver}-win-x64"
    dest = os.path.join(a.out, name)
    if os.path.exists(dest):
        shutil.rmtree(dest)
    os.makedirs(os.path.join(dest, "llama"))
    os.makedirs(os.path.join(dest, "models"))

    shutil.copy2(os.path.join(RUNTIME, "target", "release", "jitmo-runtime.exe"), dest)
    have = os.listdir(a.llama)
    files = [f for f in have if f in LLAMA_FILES or any(re.match(g, f) for g in LLAMA_GLOBS)]
    missing = [f for f in LLAMA_FILES if f not in have]
    if missing:
        sys.exit(f"missing in {a.llama}: {missing} (needs the llama.cpp b12606 Windows CPU release)")
    for f in files:
        shutil.copy2(os.path.join(a.llama, f), os.path.join(dest, "llama"))
    lic = next((p for p in (os.path.join(a.llama, "LICENSE"), os.path.join(SANDBOX, "llama.cpp", "LICENSE")) if os.path.exists(p)), None)
    if lic:
        shutil.copy2(lic, os.path.join(dest, "llama", "LICENSE-llama.cpp"))
    else:
        print("warning: llama.cpp LICENSE not found; add it as llama\\LICENSE-llama.cpp")

    open(os.path.join(dest, "jitmo-runtime.toml"), "w", encoding="utf-8").write(CONFIG.format(**MODELS))
    # A zip can't hold an empty folder, so models\ gets a note of what goes in it.
    open(os.path.join(dest, "models", "PUT-MODELS-HERE.txt"), "w", encoding="utf-8").write(
        "Put the .gguf files named in ..\\jitmo-runtime.toml here:\n" + "".join(f"  {m}\n" for m in MODELS.values()))
    open(os.path.join(dest, "README.txt"), "w", encoding="utf-8").write(README.format(version=ver, **MODELS))

    if a.models_from:
        for want in MODELS.values():
            found = None
            for root, _, fs in os.walk(a.models_from):
                if want in fs:
                    found = os.path.join(root, want)
                    break
            if found:
                shutil.copy2(found, os.path.join(dest, "models"))
            else:
                print(f"warning: {want} not found under {a.models_from}")

    z = dest + ".zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, fs in os.walk(dest):
            for f in fs:
                p = os.path.join(root, f)
                zf.write(p, os.path.relpath(p, a.out))
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(dest) for f in fs)
    print(f"{dest}  ({len(files)} llama files, {size / 2**20:.0f} MB)\n{z}  ({os.path.getsize(z) / 2**20:.0f} MB)")


if __name__ == "__main__":
    main()
