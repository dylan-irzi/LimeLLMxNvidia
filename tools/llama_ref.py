"""Arranca un llama-server con las mismas condiciones, mide su velocidad y compara respuestas con LimeLLM.

python tools/llama_ref.py --server llama-server --exe target/release/limellm --model m.gguf [--draft d.gguf] [--quality] [--speed]
"""
import argparse, json, os, statistics, subprocess, sys, tempfile, time, urllib.request, array, math

p = argparse.ArgumentParser()
p.add_argument("--server", required=True); p.add_argument("--exe", required=True); p.add_argument("--model", required=True)
p.add_argument("--path", default="", help="carpetas extra de bibliotecas para llama-server")
p.add_argument("--draft"); p.add_argument("--quality", action="store_true"); p.add_argument("--speed", action="store_true")
p.add_argument("--ctx", type=int, default=4096); p.add_argument("--port", type=int, default=18431)
p.add_argument("--only", type=int, nargs="*", help="solo estas peticiones (0 a 5; la 5 es la larga)")
p.add_argument("--n", type=int, default=160, help="tokens de respuesta")
p.add_argument("--extra", default="", help="opciones extra para llama-server")
a = p.parse_args(); a.exe = os.path.abspath(a.exe)
env = dict(os.environ)
env["PATH"] = os.pathsep.join([a.path, env["PATH"]]); env["LD_LIBRARY_PATH"] = os.pathsep.join([a.path, env.get("LD_LIBRARY_PATH", "")])

PROMPTS = [
    "¿Por qué se forman las nubes?",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "Explica la diferencia entre TCP y UDP en una tabla.",
    "List the planets of the solar system with one fact about each.",
    "Cuenta una historia corta sobre un faro abandonado.",
]
LONG = "".join(f"Registro {i}. El almacén {i * 7 % 91} recibió {i * 37 % 1000} cajas y envió {i * 53 % 800}.\n" for i in range(110)) + "\nResume los registros anteriores en tres frases."

def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))

def server(extra):
    cmd = [a.server, "-m", a.model, "-c", str(a.ctx), "-ngl", "99", "-np", "1", "--port", str(a.port), "--no-webui", "-b", "512", "-ub", "512", "-fa", "auto", "--cache-ram", "0"] + extra + a.extra.split()
    log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
    s = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
    for _ in range(240):
        if s.poll() is not None: break
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=1); return s
        except Exception: time.sleep(.25)
    s.kill(); sys.exit("llama-server no arranca: " + open(log.name, errors="replace").read()[-2500:])

def lime(args, text=None):
    r = subprocess.run([a.exe, "--model", a.model, "--ctx", str(a.ctx)] + args, capture_output=True)
    if r.returncode: sys.exit(r.stderr.decode(errors="replace"))
    return r

def tokens(text):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf8", newline="") as f: f.write(text)
    return f.name, json.loads(lime(["--file", f.name, "--tokens"]).stdout)

def answer(name, draft, n=160):
    r = lime(["--file", name, "--max-new", str(n), "--draft", draft or "off"])
    return r.stdout.decode("utf8", "replace").rstrip("\r\n"), json.loads(r.stderr.decode().strip().splitlines()[-1])

def ref(ids, n=160, **k):
    return post("/completion", dict(prompt=ids, n_predict=n, temperature=0, top_k=1, cache_prompt=False, samplers=["top_k"], **k))

files = [tokens(t) for i, t in enumerate(PROMPTS + [LONG]) if a.only is None or i in a.only]
for draft in [None] + ([a.draft] if a.draft else []):
    s = server(["--model-draft", draft, "-ngld", "99", "--spec-type", "draft-mtp", "--spec-draft-n-max", "4"] if draft else [])
    print("==", "con borrador" if draft else "sin borrador")
    try:
        if a.quality and not draft:
            same = top = 0; worst = []
            for name, ids in files:
                r = ref(ids, 1, n_probs=20)
                lp = {x["id"]: x["logprob"] for x in r["completion_probabilities"][0]["top_logprobs"]}
                out = name + ".bin"; lime(["--file", name, "--draft", "off", "--logits", out])
                l = array.array("f"); l.frombytes(open(out, "rb").read())
                m = max(l); z = m + math.log(sum(math.exp(x - m) for x in l))
                best = l.index(m); top += best == max(lp, key=lp.get)
                worst.append(max(abs(l[i] - z - v) * math.exp(v) for i, v in lp.items()))
            print(f"  primer token igual {top}/{len(files)}; mayor diferencia de probabilidad {max(worst):.4f}")
        rows = []
        for name, ids in files:
            runs = [ref(ids, a.n) for _ in range(3 if a.speed else 1)]
            mine = [answer(name, draft, a.n) for _ in range(3 if a.speed else 1)]
            r, (text, st) = runs[-1], mine[-1]
            i = next((i for i, (x, y) in enumerate(zip(r["content"], text)) if x != y), min(len(text), len(r["content"])))
            med = lambda f, l: statistics.median(map(f, l))
            rows.append((len(ids), med(lambda r: r["timings"]["prompt_per_second"], runs), med(lambda m: m[1]["prefill_tps"], mine),
                med(lambda r: r["timings"]["predicted_per_second"], runs), med(lambda m: m[1]["generation_tps"] or 0, mine), i, len(r["content"])))
            print("  %5d tokens | lectura llama %7.1f lime %7.1f | escritura llama %6.1f lime %6.1f | texto igual %d/%d caracteres" % rows[-1])
        print("  escritura: lime / llama = %.3f" % (statistics.mean(r[4] for r in rows) / statistics.mean(r[3] for r in rows)))
    finally:
        s.terminate(); s.wait()
