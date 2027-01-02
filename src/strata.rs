//! Lector de packs Strata v1 (.strata): secciones, manifiesto, tensores y expertos.
//!
//! Los pesos van en superbloques de 256 con una escala f16, cuatro correcciones de 8 bits y un código de 1,5 a 8 bits.
//! Aquí se reordenan en planos de 32 filas, como los lee kernels/qwen4.cu.
use crate::{gguf::{Gguf, Value}, quant};
use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use serde_json::Value as Json;
use std::{collections::HashMap, fs::File, io::Read, path::{Path, PathBuf}, sync::OnceLock};

pub const S15: u8 = 1;
pub const E8P: u8 = 7;
pub const S8: u8 = 8;
/// Nombre y bytes por superbloque de cada código.
const CODES: [(&str, usize); 9] = [("S1.25", 0), ("S1.5", 58), ("S2_K", 70), ("S3_K", 102), ("S4_K", 134), ("S5_K", 166), ("S6_K", 198), ("S2_E8P", 70), ("S8_K", 262)];
pub fn block(code: u8) -> Result<usize> {
    CODES.get(code as usize).map(|c| c.1).filter(|&b| b > 0).with_context(|| format!("Código Strata {code} no admitido"))
}
/// Bytes de una matriz en planos.
pub fn size(code: u8, rows: usize, cols: usize) -> Result<usize> { Ok(rows.next_multiple_of(32) * (cols / 256) * block(code)?) }

pub struct Tensor { pub format: &'static str, pub shape: Vec<usize>, pub data: &'static [u8] }
impl Tensor {
    pub fn code(&self) -> Option<u8> { CODES.iter().position(|c| c.0 == self.format && c.1 > 0).map(|i| i as u8) }
    /// Valores sin deshacer el giro de las columnas.
    pub fn floats(&self) -> Result<Vec<f32>> {
        Ok(match self.format {
            "F32" => self.data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
            "BF16" => self.data.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes(b.try_into().unwrap()) as u32) << 16)).collect(),
            "F16" => self.data.chunks_exact(2).map(|b| half::f16::from_le_bytes(b.try_into().unwrap()).to_f32()).collect(),
            f => bail!("Formato {f} no admitido aquí"),
        })
    }
}
#[derive(Clone, Copy)]
pub struct Expert { pub up: u8, pub down: u8, pub at: usize, bytes: usize, up_at: usize, down_at: usize }

pub struct Pack {
    pub config: Json,
    pub name: String,
    pub bytes: usize,
    pub tensors: HashMap<&'static str, Tensor>,
    /// Por capa y número.
    pub experts: Vec<Expert>,
    bodies: &'static [u8],
}

pub fn is_strata(path: &Path) -> bool {
    let mut b = [0; 8];
    File::open(path).and_then(|mut f| f.read_exact(&mut b)).is_ok() && b == *b"STRATA\0\x01"
}
fn part(all: &'static [u8], at: u64, n: u64, what: &str) -> Result<&'static [u8]> {
    at.checked_add(n).filter(|&e| e <= all.len() as u64).map(|e| &all[at as usize..e as usize]).with_context(|| format!("{what}: fuera del archivo (¿descarga incompleta?)"))
}
impl Pack {
    pub fn open(path: &Path) -> Result<Self> {
        let all: &'static [u8] = Box::leak(Box::new(unsafe { Mmap::map(&File::open(path).with_context(|| path.display().to_string())?)? }));
        ensure!(all.len() > 16384 && all[..8] == *b"STRATA\0\x01", "No es un archivo Strata");
        let word = |at: usize| u64::from_le_bytes(all[at..at + 8].try_into().unwrap());
        ensure!(u16::from_le_bytes([all[14], all[15]]) == 6, "Número de secciones Strata no admitido");
        // Hay dos cabeceras: con páginas de 4 KiB la tabla empieza en 0x10 y con 16 KiB, en 0x20.
        let table = [0x20, 0x10].into_iter().find(|t| (0..6).all(|i| {
            let e = t + i * 64;
            word(e + 48) as u32 == i as u32 && word(e) % 4096 == 0 && word(e).saturating_add(word(e + 8)) <= all.len() as u64
        }) && word(t + 8) > 0).context("Tabla de secciones Strata no válida (¿descarga incompleta?)")?;
        let section = |i: usize| part(all, word(table + i * 64), word(table + i * 64 + 8), "Sección Strata");
        let mut text = vec![];
        ruzstd::decoding::StreamingDecoder::new(section(0)?).map_err(|e| anyhow::anyhow!("Manifiesto Strata: {e}"))?.take(1 << 28).read_to_end(&mut text)?;
        let m: Json = serde_json::from_slice(&text).context("Manifiesto Strata")?;
        let (trunk, bodies) = (section(1)?, section(4)?);
        let mut tensors = HashMap::new();
        for t in m["trunk_tensors"].as_array().context("El pack no trae la lista de tensores")? {
            let name: &'static str = Box::leak(t["name"].as_str().context("Tensor sin nombre")?.to_owned().into_boxed_str());
            let format: &'static str = Box::leak(t["format"].as_str().context("Tensor sin formato")?.to_owned().into_boxed_str());
            let shape: Vec<usize> = t["shape"].as_array().context("Tensor sin forma")?.iter().map(|d| d.as_u64().map(|d| d as usize)).collect::<Option<_>>().context("Forma no válida")?;
            let data = part(trunk, t["offset"].as_u64().context("offset")?, t["bytes"].as_u64().context("bytes")?, name)?;
            let t = Tensor { format, shape, data };
            let count = t.shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).context("Forma no válida")?;
            let want = match t.code() {
                Some(c) => { ensure!(t.shape.last().is_some_and(|k| k % 256 == 0), "{name}: columnas no múltiplo de 256"); Some(count / 256 * block(c)?) }
                None => match format { "F32" => Some(count * 4), "BF16" | "F16" => Some(count * 2), _ => None },
            };
            ensure!(want.is_none_or(|w| w == data.len()), "{name}: el tamaño no corresponde a su formato");
            tensors.insert(name, t);
        }
        let config = m["config"].clone();
        let t = &config["text_config"];
        // El borrador MTP es una sola capa y no trae configuración.
        let draft = m["shard_role"] == "mtp_drafter_1L";
        let n = if draft { m["num_experts"].as_u64().unwrap_or(0) } else { t["num_hidden_layers"].as_u64().unwrap_or(0) * t["num_experts"].as_u64().unwrap_or(0) } as usize;
        let dir = section(3)?;
        ensure!(n <= dir.len() / 32, "Directorio de expertos incompleto");
        let (d, inner) = if draft { (2048, 512) } else { (t["hidden_size"].as_u64().unwrap_or(0) as usize, t["moe_intermediate_size"].as_u64().unwrap_or(0) as usize) };
        let experts = dir.chunks_exact(32).take(n).map(|e| {
            let int = |a: usize| u32::from_le_bytes(e[a..a + 4].try_into().unwrap()) as usize;
            let mut x = Expert { up: e[2], down: e[3], at: u64::from_le_bytes(e[8..16].try_into().unwrap()) as usize, bytes: int(16), up_at: inner * 2, down_at: int(20) };
            part(bodies, x.at as u64, x.bytes as u64, "Experto")?;
            let (up, down) = (inner * 2 * d / 256 * block(x.up)?, d * inner / 256 * block(x.down)?);
            if draft && x.down_at < x.up_at + up { x.up_at = 0; }      // sin reescalado
            ensure!(x.up_at + up <= x.down_at && x.down_at + down <= x.bytes, "Experto con tamaño no válido");
            Ok(x)
        }).collect::<Result<_>>()?;
        Ok(Self { config, name: m["model_name"].as_str().unwrap_or("?").to_owned(), bytes: all.len(), tensors, experts, bodies })
    }
    pub fn tensor(&self, name: &str) -> Result<&Tensor> { self.tensors.get(name).with_context(|| format!("El pack no trae {name}")) }
    pub fn int(&self, key: &str) -> Result<usize> { self.config["text_config"][key].as_u64().map(|v| v as usize).with_context(|| format!("Falta {key} en la configuración")) }
    /// Bytes del experto en la memoria de la GPU.
    pub fn expert_size(x: &Expert) -> usize { 1024 + size(x.up, 1024, 2048).unwrap() + size(x.down, 2048, 512).unwrap() }
    /// Escribe en `out` el experto en planos: reescalado, puerta y subida, y bajada.
    pub fn expert(&self, x: &Expert, out: &mut [u8]) -> Result<()> {
        let b = &self.bodies[x.at..x.at + x.bytes];
        let up = size(x.up, 1024, 2048)?;
        if x.up_at == 0 { ones(&mut out[..1024]) } else { out[..1024].copy_from_slice(&b[..1024]); }
        planes(x.up, &[&b[x.up_at..]], 1024, 2048, &mut out[1024..1024 + up])?;
        planes(x.down, &[&b[x.down_at..]], 2048, 512, &mut out[1024 + up..])
    }
    /// Filas de una matriz como números reales, con las columnas ya sin girar.
    pub fn row(&self, t: &Tensor, i: usize, out: &mut [f32]) -> Result<()> {
        let code = t.code().filter(|&c| c != E8P).context("La tabla de tokens tiene un formato no admitido")?;
        let n = out.len() / 256 * block(code)?;
        decode(code, &t.data[i * n..(i + 1) * n], &[], out)?;
        out.chunks_exact_mut(128).for_each(hadamard);
        Ok(())
    }
}
/// Pesos tal como están guardados, es decir, con las columnas giradas. `table`: magnitudes de E8P.
pub fn decode(code: u8, data: &[u8], table: &[u8], out: &mut [f32]) -> Result<()> {
    let mut q = [0u8; 256];
    for (b, o) in data.chunks_exact(block(code)?).zip(out.chunks_exact_mut(256)) {
        let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
        if code != E8P { codes(code, &b[6..], &mut q); }
        for (j, o) in o.iter_mut().enumerate() {
            let v = match code {
                S8 => q[j] as i8 as f32,
                S15 => q[j] as f32 - 1.,
                E8P => {
                    let (i, s) = (b[6 + j / 8 * 2] as usize, b[7 + j / 8 * 2] >> (j % 8) & 1);
                    table[i * 8 + j % 8] as f32 * if s == 1 { -1. } else { 1. }
                }
                c => q[j] as f32 - ((1u32 << c) - 1) as f32 / 2.,
            };
            *o = v * d * (b[2 + j / 64] as f32 / 255.);
        }
    }
    Ok(())
}
/// Reescalado neutro de un experto.
pub fn ones(out: &mut [u8]) { out.chunks_exact_mut(2).for_each(|b| b.copy_from_slice(&half::f16::ONE.to_le_bytes())); }
/// Pasa pesos sin girar a S8_K.
pub fn to_s8(v: &mut [f32]) -> Vec<u8> {
    use rayon::prelude::*;
    let mut out = vec![0; v.len() / 256 * 262];
    v.par_chunks_exact_mut(256).zip(out.par_chunks_exact_mut(262)).for_each(|(v, o)| {
        v.chunks_exact_mut(128).for_each(hadamard);
        let top = |v: &[f32]| v.iter().fold(0f32, |a, b| a.max(b.abs()));
        let d = half::f16::from_f32(top(v) / 127.);
        o[..2].copy_from_slice(&d.to_le_bytes());
        for h in 0..4 {
            let part = &v[h * 64..h * 64 + 64];
            let u = (top(part) / 127. / d.to_f32().max(1e-12) * 255.).ceil().clamp(1., 255.);
            o[2 + h] = u as u8;
            let s = d.to_f32() * u / 255.;
            for (o, x) in o[6 + h * 64..].iter_mut().zip(part) { *o = if s > 0. { (x / s).round().clamp(-127., 127.) as i8 as u8 } else { 0 }; }
        }
    });
    out
}
pub fn hadamard(v: &mut [f32]) {
    let mut h = 1;
    while h < v.len() {
        for c in v.chunks_exact_mut(2 * h) {
            let (a, b) = c.split_at_mut(h);
            for (a, b) in a.iter_mut().zip(b) { (*a, *b) = (*a + *b, *a - *b); }
        }
        h *= 2;
    }
    let s = 1. / (v.len() as f32).sqrt();
    v.iter_mut().for_each(|x| *x *= s);
}

/// Códigos sin signo de un superbloque, en orden (S8_K: con signo; E8P no pasa por aquí).
fn codes(code: u8, p: &[u8], q: &mut [u8; 256]) {
    let bits = |from: &[u8], width: usize, shift: usize, q: &mut [u8; 256]| {
        let per = 8 / width;
        for (i, &b) in from.iter().enumerate() { for j in 0..per { q[i * per + j] |= (b >> (j * width) & ((1 << width) - 1)) << shift; } }
    };
    q.fill(0);
    match code {
        S15 => {
            static TABLE: OnceLock<[[u8; 5]; 256]> = OnceLock::new();
            let t = TABLE.get_or_init(|| std::array::from_fn(|v| std::array::from_fn(|j| if v < 243 { (v / 3usize.pow(j as u32) % 3) as u8 } else { 1 })));
            for (c, b) in q.chunks_mut(5).zip(p) { let n = c.len(); c.copy_from_slice(&t[*b as usize][..n]); }
        }
        2 => bits(&p[..64], 2, 0, q),
        3 => { bits(&p[..64], 2, 0, q); bits(&p[64..96], 1, 2, q); }
        4 => bits(&p[..128], 4, 0, q),
        5 => { bits(&p[..128], 4, 0, q); bits(&p[128..160], 1, 4, q); }
        6 => { bits(&p[..128], 4, 0, q); bits(&p[128..192], 2, 4, q); }
        _ => q.copy_from_slice(&p[..256]),
    }
}
/// Planos de 4, 2 o 1 bits: el byte b de cada palabra lleva los pesos b, b + 4, b + 8...
fn pack(q: &[u8; 256], width: usize, shift: usize, w: &mut [u32]) {
    let per = 8 / width;
    let mask = ((1u32 << width) - 1) * 0x0101_0101;
    for (w, q) in w.iter_mut().zip(q.chunks_exact(4 * per)) {
        *w = (0..per).map(|k| (u32::from_le_bytes(q[4 * k..4 * k + 4].try_into().unwrap()) >> shift & mask) << (k * width)).fold(0, |a, b| a | b);
    }
}
/// Las palabras de un superbloque en el orden de la GPU y, en S1.5, la palabra suelta.
fn words(code: u8, p: &[u8], w: &mut [u32; 64]) -> (usize, u32) {
    let mut q = [0u8; 256];
    if code == E8P {
        // Cada pareja de bytes lleva el índice de la tabla y los signos de 8 pesos.
        for i in 0..32 { for j in 0..8 { q[8 * i + j] = p[2 * i + 1] >> j & 1; } }
        for i in 0..8 { w[i] = u32::from_le_bytes([p[8 * i], p[8 * i + 2], p[8 * i + 4], p[8 * i + 6]]); }
        pack(&q, 1, 0, &mut w[8..16]);
        return (16, 0);
    }
    codes(code, p, &mut q);
    match code {
        S15 => {
            let mut e = 0;
            for h in 0..4 {
                for j in 0..3 {
                    let g = &q[64 * h + 20 * j..64 * h + 20 * j + 20];
                    w[3 * h + j] = u32::from_le_bytes(std::array::from_fn(|b| {
                        let v = (0..5).fold(0u32, |v, k| v * 3 + g[4 * k + b] as u32);
                        ((v * 256 + 242) / 243) as u8
                    }));
                }
                e |= u32::from_le_bytes(q[64 * h + 60..64 * h + 64].try_into().unwrap()) << (2 * h);
            }
            return (12, e);
        }
        2 => pack(&q, 2, 0, &mut w[..16]),
        3 => { pack(&q, 2, 0, &mut w[..16]); pack(&q, 1, 2, &mut w[16..24]); }
        4 => pack(&q, 4, 0, &mut w[..32]),
        5 => { pack(&q, 4, 0, &mut w[..32]); pack(&q, 1, 4, &mut w[32..40]); }
        6 => { pack(&q, 4, 0, &mut w[..32]); pack(&q, 2, 4, &mut w[32..48]); }
        _ => pack(&q, 8, 0, w),
    }
    (if code == 8 { 64 } else { 8 * code as usize }, 0)
}
/// Apila las filas de varias matrices del mismo código y las escribe en planos.
pub fn planes(code: u8, from: &[&[u8]], rows: usize, cols: usize, out: &mut [u8]) -> Result<()> {
    let (sb, per) = (block(code)?, cols / 256);
    let n = rows.next_multiple_of(32) * per;            // superbloques
    ensure!(out.len() == n * sb, "Tamaño de matriz no válido");
    let quads = (sb - 6) / 16;
    let (a, rest) = out.split_at_mut(n * 16 * quads);
    let (u, rest) = rest.split_at_mut(n * 4);
    let (e, d) = rest.split_at_mut(if code == S15 { n * 4 } else { 0 });
    let mut w = [0u32; 64];
    let blocks = from.iter().flat_map(|f| f.chunks_exact(sb).take(f.len() / (sb * per) * per)).take(rows * per);
    for (i, b) in blocks.enumerate() {
        let (row, s) = (i / per, i % per);
        let (at, lane) = (row / 32 * per + s, row % 32);
        let (count, last) = words(code, &b[6..], &mut w);
        for (j, w) in w[..count].iter().enumerate() {
            let o = (((at * quads + j / 4) * 32 + lane) * 4 + j % 4) * 4;
            a[o..o + 4].copy_from_slice(&w.to_le_bytes());
        }
        let o = at * 32 + lane;
        u[o * 4..o * 4 + 4].copy_from_slice(&b[2..6]);
        d[o * 2..o * 2 + 2].copy_from_slice(&b[..2]);
        if code == S15 { e[o * 4..o * 4 + 4].copy_from_slice(&last.to_le_bytes()); }
    }
    Ok(())
}

/// Archivos que acompañan al pack: el tokenizador y la tabla de n-gramas.
pub fn beside(path: &Path, what: impl Fn(&str) -> bool) -> Option<PathBuf> {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut list: Vec<PathBuf> = [dir.to_path_buf(), dir.join("tokenizer")].iter().filter_map(|d| std::fs::read_dir(d).ok())
        .flatten().flatten().map(|e| e.path()).filter(|p| p.file_name().is_some_and(|n| what(&n.to_string_lossy()))).collect();
    list.sort();
    list.into_iter().next()
}
/// Vocabulario y plantilla de tokenizer.json con los nombres de un GGUF, para usar el mismo tokenizador.
pub fn vocabulary(path: &Path) -> Result<Gguf> {
    let file = beside(path, |n| n == "tokenizer.json").context("Falta tokenizer.json junto al pack (está en la carpeta tokenizer del repositorio)")?;
    let mut j: Json = serde_json::from_slice(&std::fs::read(&file)?).with_context(|| file.display().to_string())?;
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let pattern = j["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"].as_str().unwrap_or("").to_owned();
    ensure!(j["model"]["type"] == "BPE" && pattern.contains(r"[\p{L}\p{M}]+|\p{N}|"), "Tokenizador no admitido todavía");
    let vocab = j["model"]["vocab"].as_object().context("vocab")?;
    let added = j["added_tokens"].as_array().cloned().unwrap_or_default();
    let id = |v: &Json| v.as_u64().map(|v| v as usize).filter(|&v| v < 1 << 24).context("Número de token no válido");
    let n = vocab.values().chain(added.iter().map(|a| &a["id"])).map(id).collect::<Result<Vec<_>>>()?.into_iter().max().context("Vocabulario vacío")? + 1;
    let (mut text, mut kind) = (vec![""; n], vec![5i64; n]);
    for (k, v) in vocab { let i = id(v)?; text[i] = leak(k.clone()); kind[i] = 1; }
    for a in &added { let i = id(&a["id"])?; text[i] = leak(a["content"].as_str().context("added_tokens")?.to_owned()); kind[i] = if a["special"] == true { 3 } else { 4 }; }
    let merges = j["model"]["merges"].take();
    let merges = merges.as_array().context("merges")?.iter().map(|m| match m {
        Json::String(s) => Ok(leak(s.clone())),
        m => Ok(leak(format!("{} {}", m[0].as_str().context("merges")?, m[1].as_str().context("merges")?))),
    }).collect::<Result<Vec<_>>>()?;
    let eos = text.iter().position(|t| *t == "<|im_end|>").context("Falta <|im_end|>")?;
    let mut kv = HashMap::from([
        ("general.architecture", Value::Str("qwen4_moe")), ("tokenizer.ggml.model", Value::Str("gpt2")), ("tokenizer.ggml.pre", Value::Str("qwen35")),
        ("tokenizer.ggml.tokens", Value::Strs(text)), ("tokenizer.ggml.token_type", Value::Ints(kind)), ("tokenizer.ggml.merges", Value::Strs(merges)),
        ("tokenizer.ggml.eos_token_id", Value::U(eos as u64)), ("tokenizer.ggml.add_bos_token", Value::Bool(false)),
    ]);
    if let Some(f) = beside(path, |n| n == "chat_template.jinja") { kv.insert("tokenizer.chat_template", Value::Str(leak(std::fs::read_to_string(f)?))); }
    Ok(Gguf { version: 0, keys: vec![], kv, tensors: Default::default(), unknown: Default::default(), bytes: 0 })
}

/// Tabla de n-gramas (PLE): 16 filas por token, elegidas con dos funciones de dispersión sobre 2 y 3 tokens.
pub struct Ngrams { table: crate::gguf::Tensor, mult: [u64; 3], sizes: Vec<u64>, offsets: Vec<u64>, eos: u32 }
impl Ngrams {
    pub fn open(path: &Path, eos: u32) -> Result<Self> {
        let g = Gguf::open(path)?;
        let get = |k: &str| g.kv.iter().find(|(n, _)| n.ends_with(k)).and_then(|(_, v)| match v { Value::Ints(v) => Some(v.iter().map(|&x| x as u64).collect::<Vec<_>>()), _ => None }).with_context(|| format!("La tabla PLE no trae {k}"));
        let table = g.tensor("per_layer_token_embd.weight")?.clone();
        let (mult, sizes, offsets) = (get("ple.layer_multipliers")?, get("ple.head_vocab_sizes")?, get("ple.head_offsets")?);
        ensure!(table.width() == 128 && mult.len() == 3 && sizes.len() == 16 && offsets.len() == 16, "Tabla PLE con una forma no admitida");
        ensure!(sizes.iter().zip(&offsets).all(|(s, o)| *s > 0 && o.checked_add(*s).is_some_and(|e| e <= table.rows() as u64)), "Tabla PLE incompleta");
        Ok(Self { table, mult: [mult[0], mult[1], mult[2]], sizes, offsets, eos })
    }
    /// `back`: los dos tokens anteriores, el más cercano primero. Un fin de texto corta el contexto.
    pub fn rows(&self, id: u32, back: [Option<u32>; 2]) -> [usize; 16] {
        let first = back[0].filter(|&t| t != self.eos);
        let second = first.and(back[1]).filter(|&t| t != self.eos);
        let pair = (id as u64).wrapping_mul(self.mult[0]) ^ (first.unwrap_or(self.eos) as u64).wrapping_mul(self.mult[1]);
        let three = pair ^ (second.unwrap_or(self.eos) as u64).wrapping_mul(self.mult[2]);
        std::array::from_fn(|h| ((if h < 8 { pair } else { three }) % self.sizes[h] + self.offsets[h]) as usize)
    }
    pub fn read(&self, rows: &[usize; 16], out: &mut [f32]) -> Result<()> {
        rows.iter().zip(out.chunks_exact_mut(128)).try_for_each(|(&r, o)| quant::decode(self.table.kind, self.table.row(r), o))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Como `unpack` en qwen4.cu: de los planos a los códigos en orden.
    fn back(code: u8, w: &[u32; 64], e: u32) -> Vec<u8> {
        let mut q = vec![];
        let bytes = |v: u32| v.to_le_bytes();
        for h in 0..4 {
            let mut g = [0u32; 16];
            for i in 0..16 {
                let two = |at: usize| w[at + 4 * h + i / 4] >> (2 * (i % 4)) & 0x0303_0303;
                let one = |at: usize| w[at + 2 * h + i / 8] >> (i % 8) & 0x0101_0101;
                let four = || w[8 * h + i / 2] >> (4 * (i % 2)) & 0x0F0F_0F0F;
                g[i] = match code { 2 => two(0), 3 => two(0) | one(16) << 2, 4 => four(), 5 => four() | one(32) << 4, 6 => four() | two(32) << 4, 8 => w[16 * h + i], _ => 0 };
            }
            if code == S15 {
                for j in 0..3 {
                    let mut f = bytes(w[3 * h + j]);
                    for k in 0..5 { g[5 * j + k] = u32::from_le_bytes(std::array::from_fn(|b| { let v = f[b] as u32 * 3; f[b] = v as u8; (v >> 8) as u8 })); }
                }
                g[15] = e >> (2 * h) & 0x0303_0303;
            }
            g.iter().for_each(|&v| q.extend(bytes(v)));
        }
        q
    }
    #[test]
    fn codes_survive_the_planes() {
        let mut seed = 1u32;
        let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 16) as u8 };
        for code in [1u8, 2, 3, 4, 5, 6, 8] {
            for _ in 0..50 {
                let p: Vec<u8> = (0..block(code).unwrap() - 6).map(|_| if code == S15 { next() % 243 } else { next() }).collect();
                let (mut q, mut w) = ([0; 256], [0; 64]);
                codes(code, &p, &mut q);
                let (_, e) = words(code, &p, &mut w);
                assert_eq!(back(code, &w, e), q, "código {code}");
            }
        }
    }
}
