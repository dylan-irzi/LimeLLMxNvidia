"""Compara los logits con llama.cpp en modelos pequeños de pesos al azar, uno por variante de arquitectura.

python tools/check_models.py --exe target/release/limellm --llama ruta/a/llama.cpp --ref ruta/a/ref
--ref: ejecutable que escribe en $DUMP los logits de la última posición (tools/ref.cpp).
"""
import argparse, os, subprocess, sys, tempfile, pathlib
import numpy as np
p = argparse.ArgumentParser(); p.add_argument("--exe", required=True); p.add_argument("--llama", required=True); p.add_argument("--ref", required=True)
p.add_argument("--only", default=""); a = p.parse_args(); bad = 0
sys.path.insert(0, str(pathlib.Path(a.llama).resolve() / "gguf-py"))
import gguf
from gguf import GGMLQuantizationType as T, quants

VOCAB, EMBD, FF, LAYERS = 1024, 512, 1024, 7
def build(path, arch, heads, kv, dim, kind=T.F16, bias=False, norms=False, freqs=False, tied=True, linear=False, window=0, exact=False):
    rng = np.random.default_rng(3); w = gguf.GGUFWriter(path, arch)
    w.add_block_count(LAYERS); w.add_context_length(4096); w.add_embedding_length(EMBD); w.add_feed_forward_length(FF)
    w.add_head_count(heads); w.add_head_count_kv(kv); w.add_key_length(dim); w.add_value_length(dim); w.add_rope_dimension_count(dim)
    w.add_layer_norm_rms_eps(1e-6); w.add_rope_freq_base(1e6 if arch == "gemma3" else 10000.); w.add_vocab_size(VOCAB)
    if linear: w.add_rope_scaling_type(gguf.RopeScalingType.LINEAR); w.add_rope_scaling_factor(4.)
    if window: w.add_sliding_window(window)
    w.add_tokenizer_model("llama"); toks = [b"<unk>", b"<s>", b"</s>"] + [f"<0x{i:02X}>".encode() for i in range(256)]
    toks += [f"t{i}".encode() for i in range(VOCAB - len(toks))]
    w.add_token_list(toks); w.add_token_scores([0.] * VOCAB); w.add_token_types([2, 3, 3] + [6] * 256 + [1] * (VOCAB - 259))
    w.add_bos_token_id(1); w.add_eos_token_id(2)
    def mat(name, rows, cols, gain=1.):
        m = (rng.normal(size=(rows, cols)) * gain / cols ** .5).astype(np.float32)
        if kind == T.F16: w.add_tensor(name, m.astype(np.float16))
        elif exact: w.add_tensor(name, quants.dequantize(quants.quantize(m, kind), kind))
        else: w.add_tensor(name, quants.quantize(m, kind), raw_dtype=kind)
    vec = lambda name, n, c=1., s=.2: w.add_tensor(name, (c + s * rng.normal(size=n)).astype(np.float32))
    mat("token_embd.weight", VOCAB, EMBD, 1. if arch == "gemma3" else 8.); vec("output_norm.weight", EMBD)
    if not tied: mat("output.weight", VOCAB, EMBD, 4.)
    if freqs: w.add_tensor("rope_freqs.weight", np.linspace(1, 8, dim // 2, dtype=np.float32))
    for i in range(LAYERS):
        b = f"blk.{i}."
        vec(b + "attn_norm.weight", EMBD); vec(b + "ffn_norm.weight", EMBD)
        for n, r in (("q", heads), ("k", kv), ("v", kv)):
            mat(b + f"attn_{n}.weight", r * dim, EMBD, 2.)
            if bias: vec(b + f"attn_{n}.bias", r * dim, 0.)
        mat(b + "attn_output.weight", EMBD, heads * dim, 2.)
        for n in ("gate", "up"): mat(b + f"ffn_{n}.weight", FF, EMBD, 2.)
        mat(b + "ffn_down.weight", EMBD, FF, 2.)
        if norms or arch == "gemma3": vec(b + "attn_q_norm.weight", dim); vec(b + "attn_k_norm.weight", dim)
        if arch == "gemma3": vec(b + "post_attention_norm.weight", EMBD); vec(b + "post_ffw_norm.weight", EMBD)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

CASES = {
    "llama": dict(arch="llama", heads=4, kv=2, dim=64),
    "llama, rope_freqs y cabeza aparte": dict(arch="llama", heads=4, kv=1, dim=64, freqs=True, tied=False),
    "llama, RoPE lineal": dict(arch="llama", heads=2, kv=2, dim=128, linear=True),
    "qwen2": dict(arch="qwen2", heads=8, kv=2, dim=64, bias=True),
    "qwen2, cabeza aparte": dict(arch="qwen2", heads=4, kv=1, dim=128, bias=True, tied=False),
    "qwen3": dict(arch="qwen3", heads=4, kv=2, dim=128, norms=True),
    "gemma3": dict(arch="gemma3", heads=4, kv=1, dim=256, window=64),
    "llama Q8_0": dict(arch="llama", heads=4, kv=2, dim=64, kind=T.Q8_0),
    "qwen3 Q4_0": dict(arch="qwen3", heads=4, kv=2, dim=128, norms=True, kind=T.Q4_0),
}
with tempfile.TemporaryDirectory() as d:
    at = lambda n: os.path.join(d, n)
    def llama(f):
        r = subprocess.run([os.path.abspath(a.ref), f, "1024", "1", at("ids"), "0"], env=dict(os.environ, DUMP=at("ref.bin"), NGL="0"), capture_output=True, text=True, errors="replace")
        if r.returncode: raise RuntimeError("llama.cpp: " + r.stderr[-300:])
        x = np.fromfile(at("ref.bin"), "<f4"); return x - x.mean()
    def lime(f, ids, tail):
        r = subprocess.run([os.path.abspath(a.exe), "--model", f, "--ctx", "1024", "--draft", "off", "--ids", ",".join(map(str, ids)), "--logits", at("out.bin"), "--tail", str(tail)], capture_output=True, text=True, errors="replace")
        if r.returncode: raise RuntimeError("limellm: " + r.stderr[-300:])
        x = np.fromfile(at("out.bin"), "<f4"); return x - x.mean()
    far = lambda x, y: float(np.linalg.norm(x - y) / np.linalg.norm(y))
    for name, c in CASES.items():
        if a.only not in name: continue
        quant = c.get("kind", T.F16) != T.F16; build(at("m.gguf"), **c)
        if quant: build(at("exact.gguf"), **c, exact=True)
        mine, theirs, top, runs = [], [], 0, ((1, 0), (7, 4), (40, 0), (300, 8))
        try:
            for n, tail in runs:      # tail: tokens finales en un lote corto, como al escribir
                ids = [(i * 7919 + 13) % (VOCAB - 300) + 260 for i in range(n)]; open(at("ids"), "w").write(" ".join(map(str, ids)))
                x, y = llama(at("m.gguf")), lime(at("m.gguf"), ids, tail); top += int(x.argmax() == y.argmax())
                # Con pesos cuantizados los dos redondean las activaciones: se comparan con el cálculo sin ese redondeo.
                truth = llama(at("exact.gguf")) if quant else x
                mine.append(far(y, truth)); theirs.append(far(x, truth))
        except RuntimeError as e: print("FALLO ", name, e); bad += 1; continue
        good = np.mean(mine) < np.mean(theirs) * 1.25 if quant else max(mine) < .01; bad += not good
        print("bien  " if good else "MAL   ", f"{name:<36} error medio {np.mean(mine):.4f}" + (f" (llama.cpp {np.mean(theirs):.4f})" if quant else "") + f", mismo token {top}/{len(runs)}")
sys.exit(f"{bad} modelos no coinciden" if bad else 0)
