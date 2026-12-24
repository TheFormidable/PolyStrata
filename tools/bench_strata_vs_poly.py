#!/usr/bin/env python3
"""Intel Mac + XNU-NVG: Strata (engine strata, q4_lite) against PolyStrata (strata-poly) on the same Qwen4-35B-A3B GGUF,
one after the other, with the same context, prompts, token counts and no drafting. Prints read / generation tok/s, time
to first token, peak VRAM (NVML) and peak engine RAM (RSS, which counts mapped file pages), and Xid lines.

  python3 tools/bench_strata_vs_poly.py            the real run (takes ~/xnu-nvg-work/.gpu-lock)
  python3 tools/bench_strata_vs_poly.py --mock     both servers with the scripted engine: tests the script, no GPU
The model must have been installed once with the Strata app (it downloads it and writes the Strata run config)."""
import argparse, ctypes, glob, json, os, pathlib, subprocess, sys, threading, time, urllib.request

W = pathlib.Path(os.environ.get("NVG_WORK", pathlib.Path.home() / "xnu-nvg-work"))
POLY, STRATA = W / "wt-polycuda", W / "wt-strata"
PY = POLY / "terminal/.venv/bin/python"
NVML = os.environ.get("NVG_NVML", str(pathlib.Path.home() / "xnu-nvg/build/libnvg_nvml.dylib"))
BUILD = os.environ.get("QWEN4_BUILD", "AD-Uncensored-IQ2_XXS")
SHARD = f"Qwen4-35B-A3B-{BUILD.replace('AD-Uncensored-', 'Uncensored-AD-')}-00001-of-00002.gguf"

ap = argparse.ArgumentParser()
ap.add_argument("--mock", action="store_true")
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--tokens", type=int, default=256)
ap.add_argument("--paragraphs", type=int, default=40, help="size of the long prompt (about 100 tokens each)")
ap.add_argument("--order", default="poly,strata")
ap.add_argument("--out", default=str(W / "bench-qwen4"))
a = ap.parse_args()
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)


def fail(msg):
    sys.exit("bench: " + msg)


def busy():
    """Programs that must not share the card with a measurement."""
    r = subprocess.run(["pgrep", "-ifl", r"no man's sky|nomanssky|strata-poly|engine/local-cuda/strata|Strata\.app/Contents/MacOS"],
                       capture_output=True, text=True).stdout.strip()
    return r


SAME = (("--max-context", a.ctx), ("--kv", "int8"), ("--vram-reserve-mib", 512))


def strata_config():
    """The run config the Strata app wrote for this build."""
    for p in sorted(glob.glob(str(STRATA / "app/desktop/intel-install/strata-*.json")), key=os.path.getmtime, reverse=True):
        text = pathlib.Path(p).read_text()
        if "qwen4" in (p + text).lower() and (BUILD.lower() in (p + text).lower() or SHARD in text):
            return json.loads(text)
    fail(f"Strata has no run config for Qwen4 {BUILD}: download it in the Strata app first")


def set_arg(args, flag, value=None):
    args = list(args)
    if flag in args:
        i = args.index(flag)
        del args[i:i + (1 if value is None else 2)]
    return args + [flag] + ([] if value is None else [str(value)])


def configs():
    s = strata_config()
    args = list(s["args"])
    for f in ("--mtp", "--kv-resident", "--draft-model"):       # Strata: no drafter; its IQ pack needs --spec 2
        if f in args:
            del args[args.index(f):args.index(f) + 2]
    for k in [k for k in s if k.startswith("qwen4_mtp") or k in ("args_written", "user_args", "port")]:
        del s[k]
    for flag, value in SAME:
        args = set_arg(args, flag, value)
    s["args"], s["drafting"], s["log"] = args, "off", str(out / "strata-engine.log")
    shard = next((p for p in (x for x in map(pathlib.Path, s["args"]) if x.name == SHARD) if p.is_file()), None)
    if shard is None:
        hit = [os.environ["QWEN4_SHARD"]] if os.environ.get("QWEN4_SHARD") else glob.glob(str(pathlib.Path.home() / "Documents/Strata/[Mm]odels/*" / SHARD))
        if not hit:
            fail(f"cannot find {SHARD}; set QWEN4_SHARD")
        shard = pathlib.Path(hit[0])
    pack = out / "poly-pack"
    if not (pack / "tokenizer/vocab.json").exists():
        subprocess.run([str(PY), str(POLY / "terminal/tools/strata_tokenizer.py"), "--gguf", str(shard), "--out", str(pack)], check=True)
    pargs = ["--model", str(shard), "--no-draft"]
    for flag, value in SAME:
        pargs = set_arg(pargs, flag, "q8_0" if flag == "--kv" else value)   # PolyStrata's name for an 8-bit KV on qwen4
    if "--ple-gguf" in s["args"]:                             # the word table Strata downloaded: same bytes PolyStrata
        pargs += ["--ple-gguf", s["args"][s["args"].index("--ple-gguf") + 1]]     # pins as ngram-Q8_0, under another name
    elif not shard.with_name(SHARD.replace("00001-of", "00002-of")).is_file():
        fail("no PLE table: neither --ple-gguf in Strata's config nor shard 2 beside shard 1")
    profile = POLY / "terminal/data/expert-profile-qwen4.txt"
    if profile.is_file():
        pargs += ["--expert-profile", str(profile)]
    p = {"exe": str(POLY / "engine/build-cuda/strata-poly"), "cwd": str(POLY), "tokenizer": str(pack / "tokenizer"),
         "arch": "qwen4exp", "model_name": "qwen4-35b-a3b", "args": pargs, "mtp": False}
    return {"poly": (POLY, p), "strata": (STRATA, s)}


class Peaks(threading.Thread):
    def __init__(self, pid, nvml):
        super().__init__(daemon=True)
        self.pid, self.nvml, self.vram, self.rss, self.stop = pid, nvml, 0, 0, threading.Event()

    def run(self):
        while not self.stop.wait(0.5):
            if self.nvml:
                self.vram = max(self.vram, self.nvml())
            rows = [l.split() for l in subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout.splitlines()]
            tree = {self.pid}
            for _ in range(4):
                tree |= {int(p) for p, pp, _r in rows if int(pp) in tree}
            self.rss = max(self.rss, sum(int(r) for p, _pp, r in rows if int(p) in tree) * 1024)


def vram_reader():
    """A function returning the card's used bytes, or None."""
    try:
        lib = ctypes.CDLL(NVML)
        h = ctypes.c_void_p()
        if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)):
            return None

        class Mem(ctypes.Structure):
            _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

        def read():
            m = Mem()
            return 0 if lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(m)) else m.used
        return read
    except (OSError, AttributeError):
        return None


def ask(port, prompt, tokens):
    body = {"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    t0, first, last, usage, text = time.time(), None, None, {}, ""
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            for c in d.get("choices") or []:
                piece = (c.get("delta") or {}).get("content") or (c.get("delta") or {}).get("reasoning_content")
                if piece:
                    first = first or time.time()
                    last = time.time()
                    text += piece
    if first is None:
        fail("the server answered without any text")
    n_in, n_out = usage.get("prompt_tokens"), usage.get("completion_tokens")
    return {"prompt_tokens": n_in, "output_tokens": n_out, "ttft_s": round(first - t0, 2),
            "read_tok_s": round(n_in / (first - t0), 1) if n_in else None,
            "gen_tok_s": round((n_out - 1) / (last - first), 1) if n_out and n_out > 1 and last > first else None, "text": text[:200]}


def run(name, root, cfg, port, nvml):
    path = out / f"{name}-run.json"; path.write_text(json.dumps(cfg, indent=1))
    env = dict(os.environ, STRATA_COMPONENTS_DIR=str(STRATA / "app/desktop/intel-install/components"),
               STRATA_ENGINE_BACKEND="cuda", PYTHONDONTWRITEBYTECODE="1")
    log = open(out / f"{name}-server.log", "w")
    cmd = [str(PY), "-m", "serve.server", "--port", str(port)] + (["--engine", "mock"] if a.mock else ["--engine", "strata", "--config", str(path)])
    base = nvml() if nvml else 0
    srv = subprocess.Popen(cmd, cwd=root / "terminal", env=env, stdout=log, stderr=subprocess.STDOUT)
    peaks = Peaks(srv.pid, nvml); peaks.start()
    try:
        t0 = time.time()
        while True:
            if srv.poll() is not None:
                fail(f"{name}: the server ended, see {out}/{name}-server.log")
            try:
                st = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/status", timeout=5))
                if st.get("loaded"):
                    break
            except (OSError, ValueError):
                pass
            if time.time() - t0 > 900:
                fail(f"{name}: not loaded after 15 minutes")
            time.sleep(1)
        load_s = round(time.time() - t0, 1)
        ask(port, " ".join(f"Aviso {i}: la sala {i % 31} cerró a las {i % 24} horas." for i in range(a.paragraphs * 4)) + "\nResume.", 32)
        ask(port, "Di hola.", 8)                                   # warm-up (first CUDA compilation), not counted
        long = " ".join(f"Nota {i}: el nodo {i * 7 % 101} envió {i * 13 % 997} paquetes por el enlace {i % 9}." for i in range(a.paragraphs * 4))
        r = ask(port, long + "\nResume las notas y explica qué enlaces se usan más.", a.tokens)
        short = ask(port, "Explica en detalle cómo funciona una caché de CPU.", a.tokens)
    finally:
        peaks.stop.set(); peaks.join(5)
        srv.terminate()
        try:
            srv.wait(30)
        except subprocess.TimeoutExpired:
            srv.kill()
    return {"engine": name, "load_s": load_s, "long": r, "short": short,
            "vram_peak_GiB": round((peaks.vram - base) / 2**30, 2) if nvml else None, "ram_peak_GiB": round(peaks.rss / 2**30, 2)}


lock, mine = W / ".gpu-lock", f"bench-qwen4-{os.getpid()}"
if a.mock:
    cfg = {"poly": (POLY, {}), "strata": (STRATA, {})}
else:
    cfg = configs()                                            # fails here while the model is not downloaded and prepared
    while True:                                                # wait for the app, engines and games to be gone; nothing is killed
        who = busy()
        if not who:
            try:
                lock.mkdir()
                break
            except FileExistsError:
                who = "GPU lock: " + (lock / "owner").read_text().strip() if (lock / "owner").exists() else "GPU lock held"
        print("bench: waiting, the card is in use:\n" + who, flush=True)
        time.sleep(30)
    (lock / "owner").write_text(mine + "\n")
start = time.strftime("%Y-%m-%d %H:%M:%S")
try:
    nvml = None if a.mock else vram_reader()
    results = []
    for i, name in enumerate(a.order.split(",")):
        if not a.mock and busy():
            fail("something started using the card:\n" + busy())
        results.append(run(name, *cfg[name], 8198 + i, nvml))
        (out / f"{name}-result.json").write_text(json.dumps(results[-1], indent=1))
        time.sleep(0 if a.mock else 15)
finally:
    if not a.mock and (lock / "owner").exists() and (lock / "owner").read_text().strip() == mine:
        (lock / "owner").unlink(); lock.rmdir()
xid = 0 if a.mock else subprocess.run(["log", "show", "--start", start, "--predicate", 'processID == 0 AND (eventMessage CONTAINS "Xid")'],
                                      capture_output=True, text=True).stdout.count("Xid (")
(out / "results.json").write_text(json.dumps({"ctx": a.ctx, "tokens": a.tokens, "mock": a.mock, "xid": xid, "runs": results}, indent=1))
print(f"\n{'motor':8}{'carga s':>9}{'leídos':>8}{'lect t/s':>10}{'TTFT s':>8}{'gen t/s':>9}{'gen corto':>11}{'VRAM GiB':>10}{'RAM GiB':>9}")
for r in results:
    l = r["long"]
    print(f"{r['engine']:8}{r['load_s']:>9}{str(l['prompt_tokens']):>8}{str(l['read_tok_s']):>10}{l['ttft_s']:>8}{str(l['gen_tok_s']):>9}"
          f"{str(r['short']['gen_tok_s']):>11}{str(r['vram_peak_GiB']):>10}{r['ram_peak_GiB']:>9}")
print(f"Xid: {xid}   detalles: {out}/results.json")
