//! Del GGUF a la GPU: parámetros de la arquitectura y capas.
use crate::{cuda::{Gpu, Ptr}, gguf::Gguf, pack::{self, Form, Matrix}};
use anyhow::{bail, ensure, Context, Result};

pub const SUPPORTED: [&str; 5] = ["gemma4", "gemma3", "llama", "qwen2", "qwen3"];

/// Matrices que reciben la misma entrada. Las del mismo formato se calculan de una vez.
#[derive(Default)]
pub struct Fused {
    pub parts: Vec<(Matrix, usize)>, // matriz y columna de la salida donde empieza
    pub at: Vec<usize>,              // columna donde empieza cada tensor pedido
    pub stride: usize,
    pub width: usize,
}
impl Fused {
    pub fn load(gpu: &Gpu, g: &Gguf, names: &[String]) -> Result<Self> {
        let list = names.iter().map(|n| g.tensor(n)).collect::<Result<Vec<_>>>()?;
        let mut f = Self { width: list[0].width(), ..Default::default() };
        let mut i = 0;
        while i < list.len() {
            let form = Form::of(list[i].kind);
            let (from, base) = (i, f.stride);
            let mut rows = 0;
            while i < list.len() && Form::of(list[i].kind) == form && rows % 32 == 0 {
                f.at.push(base + rows);
                rows += list[i].rows();
                i += 1;
            }
            f.parts.push((pack::upload(gpu, &list[from..i])?, base));
            f.stride += rows.next_multiple_of(32);
        }
        Ok(f)
    }
    pub fn one(gpu: &Gpu, g: &Gguf, name: &str) -> Result<Self> {
        Self::load(gpu, g, &[name.to_owned()])
    }
    pub fn chunks(&self) -> usize { self.width.div_ceil(32) }
    /// Necesita la entrada en int8 y en f32.
    pub fn needs(&self) -> (bool, bool) {
        (self.parts.iter().any(|p| p.0.form != Form::F16), self.parts.iter().any(|p| p.0.form == Form::F16))
    }
}

pub struct Kv { pub k: Ptr, pub v: Ptr, pub ring: usize, pub bytes: usize }

pub struct Layer {
    pub heads: usize, pub kvh: usize, pub dim: usize, pub ff: usize,
    pub window: usize,      // 0: todo el contexto
    pub kv: usize,          // KV que lee
    pub own: bool,          // y escribe
    pub freq: Ptr,
    pub attn_norm: Ptr, pub q_norm: Ptr, pub k_norm: Ptr, pub post_attn: Ptr,
    pub ffn_norm: Ptr, pub post_ffn: Ptr, pub ple_norm: Ptr,
    pub qkv: Fused, pub out: Fused, pub gate_up: Fused, pub down: Fused,
    pub ple: Option<(Fused, Fused)>,
    pub qkv_bias: [Ptr; 3], pub out_bias: Ptr,     // 0: sin sesgo
    pub scale: f32,
}

pub struct Params {
    pub arch: String,
    pub embd: usize, pub vocab: usize, pub eps: f32, pub train_ctx: usize,
    pub emb_scale: f32, pub softcap: f32, pub kq_scale: Option<f32>,
    pub silu: bool, pub pairs: bool, pub vnorm: bool, pub own_layers: usize, pub ple: usize,
}

pub struct Model { pub p: Params, pub layers: Vec<Layer>, pub out_norm: Ptr }

fn vector(gpu: &Gpu, g: &Gguf, name: &str, n: usize) -> Result<Ptr> {
    let v = g.tensor(name)?.floats()?;
    ensure!(v.len() == n, "{name}: {} valores en lugar de {n}", v.len());
    gpu.store(&v)
}
fn optional(gpu: &Gpu, g: &Gguf, name: &str, n: usize) -> Result<Ptr> {
    if g.tensors.contains_key(name) { vector(gpu, g, name, n) } else { Ok(0) }
}

impl Model {
    /// `kvs`: la KV de cada capa. Con `draft`, las capas leen la KV del modelo grande: {local, global}.
    pub fn load(gpu: &Gpu, g: &Gguf, draft: Option<[usize; 2]>) -> Result<Self> {
        let arch = g.text("general.architecture").context("El GGUF no dice su arquitectura")?;
        ensure!(draft.is_some() || SUPPORTED.contains(&arch), "Arquitectura «{arch}» no admitida todavía. Admitidas: {}", SUPPORTED.join(", "));
        let key = |k: &str| format!("{arch}.{k}");
        let need = |k: &str| g.int(&key(k)).with_context(|| format!("Falta {arch}.{k}"));
        let n = need("block_count")? as usize;
        ensure!((1..=1024).contains(&n), "Número de capas imposible");
        let layered = |k: &str| g.per_layer(&key(k), n);
        let embd = need("embedding_length")? as usize;
        ensure!(g.int(&key("expert_count")).unwrap_or(0) == 0, "Los modelos MoE no están admitidos todavía");
        ensure!((32..=32768).contains(&embd) && embd % 32 == 0, "Ancho {embd} no admitido: debe ser múltiplo de 32");
        let heads = layered("attention.head_count")?.context("Falta head_count")?;
        ensure!(heads.iter().all(|&h| h > 0), "Capas sin atención no admitidas");
        let kvh = layered("attention.head_count_kv")?.unwrap_or_else(|| heads.clone());
        let ff = layered("feed_forward_length")?.context("Falta feed_forward_length")?;
        let gemma = arch.starts_with("gemma");
        let g4 = arch.starts_with("gemma4");
        let dim = g.int(&key("attention.key_length")).unwrap_or(embd as i64 / heads[0]) as usize;
        ensure!(g.int(&key("attention.value_length")).is_none_or(|v| v as usize == dim), "K y V de distinto tamaño no admitidas");
        let window = if gemma { g.int(&key("attention.sliding_window")).unwrap_or(0) as usize } else { 0 };
        let local: Vec<bool> = match layered("attention.sliding_window_pattern")? {
            _ if window == 0 => vec![false; n],
            Some(v) if g.ints(&key("attention.sliding_window_pattern")).is_some() => v.iter().map(|&x| x != 0).collect(),
            v => { let p = v.map_or(6, |v| v[0].max(1) as usize); (0..n).map(|i| i % p < p - 1).collect() }
        };
        let dim_swa = if g4 { g.int(&key("attention.key_length_swa")).unwrap_or(dim as i64) as usize } else { dim };
        let base = g.real(&key("rope.freq_base")).unwrap_or(10000.);
        let base_swa = g.real(&key("rope.freq_base_swa")).unwrap_or(10000.);
        let kind = g.text(&key("rope.scaling.type")).unwrap_or("none");
        let factor = match kind {
            "none" => 1.,
            "linear" => g.real(&key("rope.scaling.factor")).unwrap_or(1.),
            _ => bail!("Escalado RoPE «{kind}» no admitido todavía"),
        };
        ensure!(g.int(&key("rope.dimension_count")).is_none_or(|v| v as usize == dim), "RoPE parcial no admitido");
        let freqs = match g.tensors.get("rope_freqs.weight") { Some(t) => Some(t.floats()?), None => None };
        let rotation = |local: bool| -> Result<Ptr> {
            let d = if local { dim_swa } else { dim };
            let mut v: Vec<f32> = (0..d / 2).map(|j| {
                let b = if local { base_swa } else { base };
                let f = if local { 1. } else { factor };
                ((b as f64).powf(-2. * j as f64 / d as f64) / f as f64) as f32
            }).collect();
            if let (false, Some(f)) = (local, &freqs) {
                ensure!(f.len() == v.len(), "rope_freqs de tamaño inesperado");
                for (a, b) in v.iter_mut().zip(f) { *a /= b; }
            }
            gpu.store(&v)
        };
        let (freq_full, freq_swa) = (rotation(false)?, if window > 0 { rotation(true)? } else { 0 });

        let shared = g.int(&key("attention.shared_kv_layers")).unwrap_or(0) as usize;
        let own_layers = if draft.is_some() { 0 } else { n.checked_sub(shared).context("shared_kv_layers imposible")? };
        ensure!(shared == 0 || draft.is_some() || own_layers >= 2, "KV compartida no compatible");
        let ple = if draft.is_some() { 0 } else { g.int(&key("embedding_length_per_layer_input")).unwrap_or(0) as usize };
        ensure!(ple % 32 == 0, "Ancho por capa no admitido");
        let eps = g.real(&key("attention.layer_norm_rms_epsilon")).context("Falta layer_norm_rms_epsilon")?;

        let mut layers = vec![];
        for i in 0..n {
            let name = |s: &str| format!("blk.{i}.{s}.weight");
            let has = |s: &str| g.tensors.contains_key(name(s).as_str());
            for bad in ["ffn_gate_exps", "ffn_gate_inp", "attn_qkv", "attn_sub_norm"] {
                ensure!(!has(bad), "{} no está admitido todavía", name(bad));
            }
            for bad in ["ffn_gate.bias", "ffn_up.bias", "ffn_down.bias"] {
                ensure!(!g.tensors.contains_key(format!("blk.{i}.{bad}").as_str()), "blk.{i}.{bad} no está admitido todavía");
            }
            let (h, k, d) = (heads[i] as usize, kvh[i] as usize, if local[i] { dim_swa } else { dim });
            ensure!(matches!(d, 64 | 128 | 256 | 512), "Cabezas de {d} no admitidas (64, 128, 256 o 512)");
            ensure!(k > 0 && h % k == 0, "Cabezas de KV incompatibles");
            let own = i < own_layers;
            let kv = match draft {
                Some(v) => v[!local[i] as usize],
                None if own => i,
                None => own_layers - if local[i] { 2 } else { 1 },
            };
            let v_own = own && has("attn_v");
            let mut names = vec![name("attn_q")];
            if own { names.push(name("attn_k")); }
            if v_own { names.push(name("attn_v")); }
            let mut qkv = Fused::load(gpu, g, &names)?;
            if own && !v_own { qkv.at.push(qkv.at[1]); } // V = K
            let sizes = [h * d, k * d, k * d];
            for (n, s) in names.iter().zip(sizes) {
                let t = g.tensor(n)?;
                ensure!(t.rows() == s && t.width() == embd, "{n}: forma inesperada {:?}", t.dims);
            }
            let mut qkv_bias = [0; 3];
            for (j, s) in ["attn_q", "attn_k", "attn_v"].iter().enumerate().take(names.len()) {
                qkv_bias[j] = optional(gpu, g, &format!("blk.{i}.{s}.bias"), sizes[j])?;
            }
            let out_bias = optional(gpu, g, &format!("blk.{i}.attn_output.bias"), embd)?;
            let vec = |s: &str, n: usize, must: bool| if must { vector(gpu, g, &name(s), n) } else { optional(gpu, g, &name(s), n) };
            let f = ff[i] as usize;
            ensure!(f % 32 == 0, "FFN de {f} no admitida: debe ser múltiplo de 32");
            let gate_up = Fused::load(gpu, g, &[name("ffn_gate"), name("ffn_up")])?;
            let (out, down) = (Fused::one(gpu, g, &name("attn_output"))?, Fused::one(gpu, g, &name("ffn_down"))?);
            ensure!(out.width == h * d && out.stride == embd && down.width == f && down.stride == embd
                && gate_up.width == embd && g.tensor(&name("ffn_gate"))?.rows() == f && g.tensor(&name("ffn_up"))?.rows() == f, "blk.{i}: formas inesperadas");
            layers.push(Layer {
                heads: h, kvh: k, dim: d, ff: f, window: if local[i] { window } else { 0 }, kv, own,
                freq: if local[i] { freq_swa } else { freq_full },
                attn_norm: vec("attn_norm", embd, true)?,
                q_norm: vec("attn_q_norm", d, false)?,
                k_norm: if own { vec("attn_k_norm", d, false)? } else { 0 },
                post_attn: vec("post_attention_norm", embd, gemma)?,
                ffn_norm: vec("ffn_norm", embd, true)?,
                post_ffn: vec("post_ffw_norm", embd, gemma)?,
                ple_norm: if ple > 0 { vec("post_norm", embd, true)? } else { 0 },
                qkv, out, gate_up, down,
                ple: if ple > 0 { Some((Fused::one(gpu, g, &name("inp_gate"))?, Fused::one(gpu, g, &name("proj"))?)) } else { None },
                qkv_bias, out_bias,
                scale: if has("layer_output_scale") { g.tensor(&name("layer_output_scale"))?.floats()?[0] } else { 1. },
            });
        }
        for l in layers.iter().filter(|l| !l.own && draft.is_none()) {
            let s = &layers[l.kv];
            ensure!(s.dim == l.dim && s.kvh == l.kvh && s.window == l.window, "KV compartida no compatible");
        }
        let vocab = g.tensor("token_embd.weight")?.rows();
        let p = Params {
            arch: arch.to_owned(), embd, vocab, eps, own_layers, ple,
            train_ctx: g.int(&key("context_length")).unwrap_or(4096) as usize,
            emb_scale: if gemma { (embd as f32).sqrt() } else { 1. },
            softcap: g.real(&key("final_logit_softcapping")).unwrap_or(0.),
            kq_scale: if g4 { Some(1.) } else if arch == "gemma3" && n == 62 { Some((embd as f32 / heads[0] as f32).powf(-0.5)) } else { None },
            silu: !gemma, pairs: arch == "llama", vnorm: g4,
        };
        Ok(Self { p, layers, out_norm: vector(gpu, g, "output_norm.weight", embd)? })
    }
}
