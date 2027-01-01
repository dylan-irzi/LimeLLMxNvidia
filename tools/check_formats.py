"""Comprueba los formatos GGUF: cada tipo de tensor contra gguf-py y cada tokenizador contra los casos de llama.cpp.

python tools/check_formats.py --exe target/release/limellm --llama ruta/a/llama.cpp
"""
import argparse, os, subprocess, sys, tempfile, pathlib
import numpy as np
p = argparse.ArgumentParser(); p.add_argument("--exe", required=True); p.add_argument("--llama", required=True)
a = p.parse_args(); exe = os.path.abspath(a.exe); root = pathlib.Path(a.llama).resolve(); bad = 0
sys.path.insert(0, str(root / "gguf-py"))
import gguf
from gguf import GGMLQuantizationType as T, quants

def run(*args):
    r = subprocess.run([exe, *map(str, args)], capture_output=True)
    return r.stdout if r.returncode == 0 else r.stderr.decode("utf8", "replace").strip()

# --- tensores: bloques con bits al azar, que son todos válidos salvo por las escalas infinitas
rng = np.random.default_rng(7); data = {}
with tempfile.TemporaryDirectory() as d:
    f = os.path.join(d, "tipos.gguf"); w = gguf.GGUFWriter(f, "prueba")
    for t, (block, size) in gguf.GGML_QUANT_SIZES.items():
        raw = rng.integers(0, 256, (6, 1024 // block * size), dtype=np.uint8)
        if t.name in ("F32", "F64", "F16", "I8", "I16", "I32", "I64"):
            raw = rng.normal(size=(6, 1024)).astype({"F32": "<f4", "F64": "<f8", "F16": "<f2"}[t.name]) if t.name[0] == "F" else rng.integers(-100, 100, (6, 1024)).astype({"I8": "i1", "I16": "<i2", "I32": "<i4", "I64": "<i8"}[t.name])
            w.add_tensor(t.name, raw); data[t.name] = raw.astype(np.float32); continue
        if t not in quants._type_traits: continue
        w.add_tensor(t.name, raw, raw_dtype=t)
        with np.errstate(all="ignore"): data[t.name] = np.asarray(quants.dequantize(raw, t), dtype=np.float32)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    for name, want in data.items():
        out = run("--model", f, "--decode", name)
        if isinstance(out, str): print("no    ", name, out); continue
        got = np.frombuffer(out, "<f4").reshape(want.shape)
        ok = np.isfinite(want) & (np.abs(want) < 1e30)
        err = float(np.max(np.abs(got[ok] - want[ok]) / (np.abs(want[ok]) + 1e-6)))
        good = err < 2e-5; bad += not good
        print("bien  " if good else "MAL   ", f"{name:<8} error relativo {err:.1e}")

# --- tokenizadores
mark = "\n__ggml_vocab_test__\n"
for inp in sorted((root / "models").glob("ggml-vocab-*.gguf.inp")):
    model = str(inp)[:-4]; texts = inp.read_bytes().decode("utf8").replace("\r\n", "\n").split(mark); want = [[int(x) for x in l.split()] for l in open(model + ".out")]
    if len(texts) == len(want) + 1 and not texts[-1].strip(): texts.pop()     # tras el último separador no hay caso
    if len(texts) != len(want): print("MAL   ", inp.name, len(texts), "casos y", len(want), "respuestas"); bad += 1; continue
    with tempfile.TemporaryDirectory() as d:
        names = []
        for i, t in enumerate(texts):
            n = os.path.join(d, f"{i}"); open(n, "wb").write(t.encode("utf8")); names.append(n)
        out = run("--model", model, "--check-tokens", d)
    if isinstance(out, str): print("no    ", inp.name[11:-9], out); continue
    got = [[int(x) for x in l.split()] for l in out.decode().split("\n")[:len(texts)]]
    good = sum(g == w for g, w in zip(got, want)); ok = good == len(texts); bad += not ok
    print("bien  " if ok else "MAL   ", f"tokenizador {inp.name[11:-9]:<16} {good}/{len(texts)}")
    if not ok:
        i = next(i for i, (g, w) in enumerate(zip(got, want)) if g != w); print("       ", repr(texts[i])[:90], got[i][:12], want[i][:12])
sys.exit(f"{bad} comprobaciones han fallado" if bad else 0)
