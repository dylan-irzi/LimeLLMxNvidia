//! Qwen4 MoE (35B-A3B) con pesos Strata. El tronco vive en la GPU; los expertos, todos en la RAM y los más usados también
//! en la GPU. En cada capa la GPU elige los expertos y la CPU sube los que falten mientras se calculan los que ya están.
use crate::{cuda::{Gpu, Lane, Ptr, Staging}, engine::Guess, launch, strata::{self, Ngrams, Pack, S8}};
use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;
use std::{io::Write, path::Path, time::Instant};

/// Tokens por lote al leer y al escribir.
pub const BATCH: usize = 256;     // múltiplo de 8: algunos kernels escriben grupos completos
pub const ROWS: usize = 8;
const HEADS: usize = 32;            // tokens por lanzamiento de la atención
const D: usize = 2048;
const HC: usize = 4;
const X: usize = HC * D;
const TOP: usize = 8;
const PAIRS: usize = TOP + 1;
const KEEP: usize = 512;            // grupos de 4 tokens que mira la atención
const SPAN: usize = 16384;
const LO: usize = 288;              // 256 de la mezcla y 4 puertas, en grupos de 32
const QKVZ: usize = 12288;
const ATTN: usize = 9856;           // q y puerta 8192, k 512, v 512, índice 640
const HIST: usize = 9 + 2 * BATCH;

#[repr(C)] #[derive(Clone, Copy)]
struct Mat { a: Ptr, u: Ptr, e: Ptr, d: Ptr, code: i32, groups: i32, sbs: i32, pad: i32 }
#[repr(C)] #[derive(Clone, Copy)]
struct Mul { m: Mat, x: Ptr, z: Ptr, out: Ptr, e8p: Ptr, stride: i32, segs: i32 }
#[repr(C)] #[derive(Clone, Copy)]
struct Mulf { a: Ptr, x: Ptr, out: Ptr, groups: i32, planes: i32, stride: i32, xstride: i32 }
#[repr(C)] #[derive(Clone, Copy)]
struct Mix { x: Ptr, y: Ptr, wy: Ptr, inject: Ptr, norm: Ptr, xn: Ptr, q: Ptr, z: Ptr, parts: i32, istride: i32, pad: [i32; 2] }
#[repr(C)] #[derive(Clone, Copy)]
struct Conv { input: Ptr, old: Ptr, next: Ptr, w: Ptr, out: Ptr, stride: i32, n: i32 }
#[repr(C)] #[derive(Clone, Copy)]
struct Delta { c: Ptr, gates: Ptr, zin: Ptr, decay: Ptr, bias: Ptr, norm: Ptr, from: Ptr, state: Ptr, q: Ptr, z: Ptr, gstride: i32, zstride: i32, n: i32, pad: i32 }
#[repr(C)] #[derive(Clone, Copy)]
struct Store { input: Ptr, knorm: Ptr, qnorm: Ptr, iqnorm: Ptr, table: Ptr, k: Ptr, v: Ptr, raw: Ptr, q: Ptr, iq: Ptr, stride: i32, p0: i32 }
#[repr(C)] #[derive(Clone, Copy)]
struct Attn { q: Ptr, input: Ptr, k: Ptr, v: Ptr, list: Ptr, part: Ptr, meta: Ptr, qout: Ptr, z: Ptr, p0: i32, lstride: i32, tiles: i32, stride: i32, keepn: i32, pad: i32 }
#[repr(C)] #[derive(Clone, Copy)]
struct Group { body: Ptr, gu: u8, dn: u8, pad: [u16; 3], out: [u16; 8] }
#[repr(C)] #[derive(Clone, Copy)]
struct Experts { x: Ptr, z: Ptr, out: Ptr, e8p: Ptr, count: i32, k: i32, p: [Group; 120] }
#[repr(C)] #[derive(Clone, Copy)]
struct Ngram { x: Ptr, key: Ptr, value: Ptr, nkey: Ptr, nquery: Ptr, nconv: Ptr, w: Ptr, gated: Ptr, hist: Ptr }
#[repr(C)] #[derive(Clone, Copy)]
struct Enter { embed: Ptr, resid: Ptr, nembed: Ptr, nresid: Ptr, q: Ptr, z: Ptr }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct Best { p: f32, id: i32, sum: f32, pad: i32 }

/// Matrices del tronco: las del mismo formato que leen la misma entrada se apilan en una.
struct Loader<'a> { gpu: &'a Gpu, pack: &'a Pack }
impl Loader<'_> {
    fn mat(&self, names: &[String], rows: usize, cols: usize) -> Result<Mat> {
        let t = names.iter().map(|n| self.pack.tensor(n)).collect::<Result<Vec<_>>>()?;
        ensure!(t.iter().map(|t| t.shape[0]).sum::<usize>() == rows && t.iter().all(|t| t.shape[1..] == [cols]), "{}: forma no admitida", names[0]);
        if t.iter().all(|t| t.format == "BF16") {
            let mut v = vec![];
            for t in t { v.extend(t.floats()?); }
            return self.s8(&mut v, cols);
        }
        let code = t[0].code().with_context(|| format!("{}: formato {} no admitido", names[0], t[0].format))?;
        ensure!(t.iter().all(|t| t.code() == Some(code)), "{}: formatos mezclados", names[0]);
        self.place(code, &t.iter().map(|t| t.data).collect::<Vec<_>>(), rows, cols)
    }
    /// Pesos sin girar, que se guardan en S8_K.
    fn s8(&self, v: &mut [f32], cols: usize) -> Result<Mat> { let rows = v.len() / cols; self.place(S8, &[&strata::to_s8(v)], rows, cols) }
    fn place(&self, code: u8, parts: &[&[u8]], rows: usize, cols: usize) -> Result<Mat> {
        let mut v = vec![0; strata::size(code, rows, cols)?];
        strata::planes(code, parts, rows, cols, &mut v)?;
        let (groups, sbs) = (rows.div_ceil(32), cols / 256);
        let n = (groups * sbs * 32) as u64;
        let a = self.gpu.store(&v)?;
        let u = a + n * ((strata::block(code)? as u64 - 6) / 16 * 16);
        let e = u + n * 4;
        Ok(Mat { a, u, e, d: if code == strata::S15 { e + n * 4 } else { e }, code: code as i32, groups: groups as i32, sbs: sbs as i32, pad: 0 })
    }
    /// Matrices pequeñas sin girar, en f16.
    fn half(&self, names: &[String], rows: usize) -> Result<(Ptr, i32)> {
        let mut f = vec![];
        for n in names { let t = self.pack.tensor(n)?; ensure!(t.shape.len() == 2 && t.shape[1] == D, "{n}: forma no admitida"); f.extend(t.floats()?); }
        ensure!(f.len() == rows * D, "{}: forma no admitida", names[0]);
        let mut v = vec![half::f16::ZERO; rows.next_multiple_of(32) * D];
        for (i, &x) in f.iter().enumerate() {
            let (r, c) = (i / D, i % D);
            v[((r / 32 * (D / 8) + c / 8) * 32 + r % 32) * 8 + c % 8] = half::f16::from_f32(x);
        }
        Ok((self.gpu.store(&v)?, rows.div_ceil(32) as i32))
    }
    fn floats(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let v = self.pack.tensor(name)?.floats()?;
        ensure!(v.len() == n, "{name}: forma no admitida");
        Ok(v)
    }
    fn vec(&self, name: &str, n: usize) -> Result<Ptr> { self.gpu.store(&self.floats(name, n)?) }
}

impl Loader<'_> {
    fn attention(&self, p: &str, ctx: usize) -> Result<(Mixer, Mat)> {
        let s = |s: &str| format!("{p}self_attn.{s}.weight");
        let zeros = |n: usize| self.gpu.alloc(n * 4);
        Ok((Mixer::Full {
            all: self.mat(&[s("q_proj"), s("k_proj"), s("v_proj"), s("indexer.index_qk_proj")], ATTN, D)?,
            qnorm: self.vec(&s("q_norm"), 256)?, knorm: self.vec(&s("k_norm"), 256)?, iqnorm: self.vec(&s("indexer.q_layernorm"), 128)?, iknorm: self.vec(&s("indexer.k_layernorm"), 128)?,
            k: zeros(ctx * 256)?, v: zeros(ctx * 256)?, raw: zeros(ctx * 128)?, pool: zeros(ctx / 4 * 128 + 128)?,
        }, self.mat(&[s("o_proj")], D, 4096)?))
    }
    /// El experto compartido se guarda como uno más, con reescalado 1.
    fn common(&self, p: &str) -> Result<Ptr> {
        let s8 = |names: &[&str], rows: usize, cols: usize| -> Result<Vec<u8>> {
            let mut v = vec![];
            for n in names {
                let t = self.pack.tensor(&format!("{p}mlp.shared_expert.{n}.weight"))?;
                ensure!(t.shape.len() == 2 && t.shape[1] == cols && t.shape[0] * names.len() == rows, "{n}: forma no admitida");
                match t.format { "S8_K" => v.extend(t.data), "BF16" => v.extend(strata::to_s8(&mut t.floats()?)), f => bail!("Experto compartido en {f}: no admitido") }
            }
            Ok(v)
        };
        let up = strata::size(S8, 1024, D)?;
        let mut v = vec![0; 1024 + up + strata::size(S8, D, 512)?];
        strata::ones(&mut v[..1024]);
        strata::planes(S8, &[&s8(&["gate_proj", "up_proj"], 1024, D)?], 1024, D, &mut v[1024..1024 + up])?;
        strata::planes(S8, &[&s8(&["down_proj"], D, 512)?], D, 512, &mut v[1024 + up..])?;
        self.gpu.store(&v)
    }
}

/// Borrador MTP: una capa que, con el residuo del modelo en la posición i y el token i + 1, propone el token i + 2.
struct Draft {
    join: Mat,
    norms: [Ptr; 2],
    layer: Layer,
    end: Hyper,
    head: Mat,
    /// Todos sus expertos están en la GPU.
    bodies: Vec<Group>,
    /// Residuos del modelo que aún no ha leído, desde la posición `done`.
    wait: Ptr,
    rows: usize,
    done: usize,
    /// Dónde está el residuo del último token propuesto y en qué posición iría el siguiente.
    chain: Option<(Ptr, usize)>,
}
/// Filas de la cabeza que mira el borrador: los tokens están en orden de frecuencia y el vocabulario entero cuesta 2,4 ms.
const COMMON: usize = 98304;
impl Draft {
    fn load(gpu: &Gpu, pack: &Pack, ctx: usize, head: &Mat) -> Result<Self> {
        let l = Loader { gpu, pack };
        let (a, b) = (l.floats("mtp.fc_embedding.weight", D * D)?, l.floats("mtp.fc_hidden.weight", D * D)?);
        let mut v: Vec<f32> = a.chunks_exact(D).zip(b.chunks_exact(D)).flat_map(|(a, b)| a.iter().chain(b).copied()).collect();
        let p = "mtp.layers.0.";
        let (mixer, out) = l.attention(p, ctx)?;
        let sizes: Vec<usize> = pack.experts.iter().map(Pack::expert_size).collect();
        ensure!(sizes.len() == 256, "El borrador no tiene 256 expertos");
        let base = gpu.alloc(sizes.iter().sum())?;
        let mut at = base;
        let mut bodies = vec![];
        for (x, &n) in pack.experts.iter().zip(&sizes) {
            let mut v = vec![0; n];
            pack.expert(x, &mut v)?;
            gpu.upload(at, &v)?;
            bodies.push(Group { body: at, gu: x.up, dn: x.down, pad: [0; 3], out: [0; 8] });
            at += n as u64;
        }
        Ok(Self {
            join: l.s8(&mut v, 2 * D)?, norms: [l.vec("mtp.pre_fc_norm_embedding.weight", D)?, l.vec("mtp.pre_fc_norm_hidden.weight", X)?],
            layer: Layer {
                mix: [Hyper::load(&l, &format!("{p}attn_hyper_connection"), true)?, Hyper::load(&l, &format!("{p}mlp_hyper_connection"), true)?],
                mixer, out, route: l.half(&[format!("{p}mlp.gate.weight"), format!("{p}mlp.shared_expert_gate.weight")], 257)?, common: l.common(p)?,
            },
            end: Hyper::load(&l, "mtp.hyper_connection_mixer", false)?, head: Mat { groups: head.groups.min(COMMON as i32 / 32), ..*head },
            bodies, wait: gpu.alloc((BATCH + ROWS) * X * 4)?, rows: 0, done: 0, chain: None,
        })
    }
}

struct Hyper { norm: Ptr, down: Mat, up: Mat }
impl Hyper {
    fn load(l: &Loader, name: &str, inject: bool) -> Result<Self> {
        let mut down = vec![format!("{name}.input_mix_weight_down.weight")];
        if inject { down.push(format!("{name}.block_inject_weight.weight")); }
        Ok(Self { norm: l.vec(&format!("{name}.hc_norm.weight"), X)?, down: l.mat(&down, 256 + 4 * inject as usize, X)?, up: l.mat(&[format!("{name}.input_mix_weight_up.weight")], X, 256)? })
    }
}
enum Mixer {
    Linear { qkvz: Mat, gates: (Ptr, i32), conv: Ptr, decay: Ptr, bias: Ptr, norm: Ptr, tail: [Ptr; 2], state: [Ptr; 2], kept: [Ptr; 3] },
    Full { all: Mat, qnorm: Ptr, knorm: Ptr, iqnorm: Ptr, iknorm: Ptr, k: Ptr, v: Ptr, raw: Ptr, pool: Ptr },
}
struct Layer { mix: [Hyper; 2], mixer: Mixer, out: Mat, route: (Ptr, i32), common: Ptr }
struct Table { rows: Ngrams, key: Mat, value: Mat, norms: [Ptr; 3], conv: Ptr, hist: Ptr, base: usize }

/// Buffers de trabajo: se reutilizan en todas las capas.
struct Work { x: Ptr, xn: Ptr, q: Ptr, z: Ptr, lo: Ptr, gate: Ptr, mixed: Ptr, big: Ptr, c: Ptr, gates: Ptr, y: Ptr, gu: Ptr, w: Ptr, qs: Ptr, iq: Ptr, rates: Ptr, list: Ptr, part: Ptr, meta: Ptr, key: Ptr, value: Ptr, logits: Ptr, best: Ptr, input: Ptr }

/// Expertos en la GPU: un grupo de huecos por tamaño.
struct Pool { base: Ptr, size: usize, slots: Vec<Slot> }
/// `id`: el experto que hay; `rank`: cuanto menor, antes sale; `seen`: última capa que lo usó.
#[derive(Clone, Copy)]
struct Slot { id: u32, rank: u64, seen: u64 }
struct Cache { ram: &'static [u8], at: Vec<(usize, usize, usize)>, pools: Vec<Pool>, place: Vec<u32>, tick: u64, lane: Lane }
const NONE: u32 = u32::MAX;
#[derive(Default, Clone, Copy)]
pub struct Traffic { pub asked: u64, pub missed: u64, pub bytes: u64, pub wait_s: f64 }

pub struct Engine {
    pub gpu: Gpu,
    pub ctx: usize,
    pub vocab: usize,
    pub traffic: Traffic,
    pub resident: (usize, usize),
    pos: usize,
    odd: usize,
    past: Vec<u32>,
    pack: Pack,
    layers: Vec<Layer>,
    table: Table,
    draft: Option<Draft>,
    /// Último lote: posición y tokens.
    last: (usize, usize),
    end: Hyper,
    head: Mat,
    e8p: Ptr,
    rope: Ptr,
    w: Work,
    cache: Cache,
    ids: (&'static mut [i32], Ptr),
    staging: Staging,
    /// LIMELLM_TRACE=archivo: el residuo después de cada capa, en f32 [lote][capa][token][4][2048].
    trace: Option<std::fs::File>,
}

const LM: &str = "model.language_model.";
impl Engine {
    pub fn new(gpu: Gpu, pack: Pack, path: &Path, ctx: usize, draft: Option<&Pack>) -> Result<Self> {
        let t = &pack.config["text_config"];
        let (layers, vocab) = (pack.int("num_hidden_layers")?, pack.int("vocab_size")?);
        for (k, v) in [("hidden_size", D), ("num_attention_heads", 16), ("num_key_value_heads", 2), ("head_dim", 256), ("num_experts", 256), ("num_experts_per_tok", TOP), ("moe_intermediate_size", 512)] {
            ensure!(pack.int(k)? == v, "{k} = {}: solo se admite Qwen4-35B-A3B", pack.int(k)?);
        }
        let eos = t["eos_token_id"].as_u64().or(t["eos_token_id"][0].as_u64()).unwrap_or(248044) as u32;
        let file = strata::beside(path, |n| n.contains("PLE") && n.ends_with(".gguf")).context("Falta junto al pack la tabla PLE: Qwen4-35B-A3B-PLE-Q4.gguf")?;
        let rows = Ngrams::open(&file, eos).with_context(|| file.display().to_string())?;
        let l = Loader { gpu: &gpu, pack: &pack };
        let codes: Vec<u8> = match pack.tensors.get("sq.e8p_tables") { Some(t) => t.data.to_vec(), None => vec![0; 2048] };
        ensure!(codes.len() == 2048, "sq.e8p_tables: forma no admitida");
        let e8p = gpu.store(&codes)?;
        let zeros = |n: usize| gpu.alloc(n * 4);
        let mut list = vec![];
        for i in 0..layers {
            let p = format!("{LM}layers.{i}.");
            let n = |s: &str| format!("{p}{s}.weight");
            let mix = [Hyper::load(&l, &format!("{p}attn_hyper_connection"), true)?, Hyper::load(&l, &format!("{p}mlp_hyper_connection"), true)?];
            let (mixer, out) = if pack.tensors.contains_key(n("self_attn.q_proj").as_str()) {
                l.attention(&p, ctx)?
            } else {
                let s = |s: &str| n(&format!("linear_attn.{s}"));
                let decay: Vec<f32> = l.floats(&format!("{p}linear_attn.A_log"), 32)?.iter().map(|a| -a.exp()).collect();
                (Mixer::Linear {
                    qkvz: l.mat(&[s("in_proj_qkv"), s("in_proj_z")], QKVZ, D)?, gates: l.half(&[s("in_proj_a"), s("in_proj_b")], 64)?,
                    conv: l.vec(&s("conv1d"), X * 4)?, decay: gpu.store(&decay)?, bias: l.vec(&format!("{p}linear_attn.dt_bias"), 32)?, norm: l.vec(&s("norm"), 128)?,
                    tail: [zeros(3 * X)?, zeros(3 * X)?], state: [zeros(32 * 128 * 128)?, zeros(32 * 128 * 128)?],
                    kept: [zeros(ROWS * QKVZ)?, zeros(ROWS * X)?, zeros(ROWS * LO)?],
                }, l.mat(&[s("out_proj")], D, 4096)?)
            };
            list.push(Layer { mix, mixer, out, route: l.half(&[n("mlp.gate"), n("mlp.shared_expert_gate")], 257)?, common: l.common(&p)? });
        }
        let p = format!("{LM}layers.1.ple.");
        let table = Table {
            rows, key: l.mat(&[format!("{p}key_proj.weight")], X, D)?, value: l.mat(&[format!("{p}value_proj.weight")], D, D)?,
            norms: [l.vec(&format!("{p}norm_key.weight"), X)?, l.vec(&format!("{p}norm_query.weight"), X)?, l.vec(&format!("{p}norm_conv.weight"), X)?],
            conv: l.vec(&format!("{p}conv1d.weight"), X * 4)?, hist: zeros(HIST * X)?, base: 0,
        };
        let end = Hyper::load(&l, &format!("{LM}hyper_connection_mixer"), false)?;
        let head = l.mat(&["lm_head.weight".into()], vocab, D)?;
        let draft = draft.map(|d| Draft::load(&gpu, d, ctx, &head)).transpose()?;
        let mut turns = vec![0f32; ctx * 64];
        for (i, v) in turns.chunks_exact_mut(2).enumerate() {
            let a = (i / 32) as f64 / 1e7f64.powf((i % 32) as f64 / 32.);
            (v[0], v[1]) = (a.cos() as f32, a.sin() as f32);
        }
        let b = BATCH;
        let tiles = (KEEP * 4 + 3usize).div_ceil(128);
        let w = Work {
            x: zeros(b * X)?, xn: zeros(b * X)?, q: zeros(b * X / 4)?, z: zeros(b * X / 32)?, lo: zeros(b * LO)?, gate: zeros(b * X)?, mixed: zeros(b * D)?, big: zeros(b * QKVZ)?, c: zeros(b * X)?,
            gates: zeros(b * LO)?, y: zeros(b * PAIRS * D)?, gu: zeros(b * PAIRS * 1024)?, w: zeros(b * PAIRS)?, qs: zeros(b * 4096)?, iq: zeros(b * 512)?, rates: zeros(b * (ctx / 4 + 128))?, list: zeros(b * KEEP)?,
            part: zeros((HEADS * tiles * 4096).max(b * PAIRS * 16))?, meta: zeros(HEADS * tiles * 32)?, key: zeros(b * X)?, value: zeros(b * D)?, logits: zeros(ROWS * vocab.next_multiple_of(32))?, best: zeros(ROWS * vocab.div_ceil(SPAN) * 4)?, input: zeros(b * D)?,
        };
        let rope = gpu.store(&turns)?;
        let staging = Staging::new(&gpu, b * D * 4, 3)?;
        let ids = gpu.shared(b * TOP)?;
        let cache = Cache::new(&gpu, &pack)?;
        let resident = (cache.pools.iter().map(|p| p.slots.len()).sum(), cache.pools.iter().map(|p| p.slots.len() * p.size).sum());
        Ok(Self { ctx, vocab, traffic: Default::default(), resident, pos: 0, odd: 0, past: vec![], layers: list, table, draft, last: (0, 0), end, head, e8p, rope, w, cache, ids, staging, pack, gpu, trace: std::env::var_os("LIMELLM_TRACE").map(std::fs::File::create).transpose()? })
    }

    fn mul(&self, m: &Mat, k: usize, x: Ptr, z: Ptr, out: Ptr, stride: usize) -> Result<()> {
        let few = m.groups < 32 && m.sbs >= 16;
        if k > ROWS && !few {
            let a = Mul { m: *m, x, z, out, e8p: self.e8p, stride: stride as i32, segs: k as i32 };
            return launch!(self.gpu, &format!("mm_{}", m.code), ((m.groups as usize).div_ceil(8), k.div_ceil(64)), 256, a);
        }
        // Con pocas filas, cada grupo se reparte entre varios warps para ocupar toda la GPU.
        let mut segs = 1;
        while segs < 8 && segs < m.sbs && m.groups * segs < 200 { segs *= 2; }
        let a = Mul { m: *m, x, z, out, e8p: self.e8p, stride: stride as i32, segs };
        launch!(self.gpu, &format!("mv_{}_{}", m.code, k.min(ROWS)), (((m.groups * segs) as usize).div_ceil(8), k.div_ceil(ROWS)), 256, a)
    }
    /// Suma la salida anterior al residuo y normaliza cada corriente.
    fn add(&self, h: &Hyper, n: usize, skip: usize, y: Option<(Ptr, usize)>) -> Result<()> {
        let w = &self.w;
        let parts = y.map_or(1, |y| y.1);
        let m = Mix {
            x: w.x + (skip * X * 4) as u64, y: y.map_or(0, |y| y.0 + (skip * parts * D * 4) as u64), wy: if parts > 1 { w.w + (skip * parts * 4) as u64 } else { 0 },
            inject: w.lo + (skip * LO + 256) as u64 * 4, norm: h.norm, xn: w.xn, q: w.q, z: w.z, parts: parts as i32, istride: LO as i32, pad: [0; 2],
        };
        launch!(self.gpu, "mix", (HC, n), 512, m)
    }
    /// Además, deja en `mixed` (y girada en q, z) la entrada del bloque siguiente.
    fn mix(&self, h: &Hyper, n: usize, skip: usize, y: Option<(Ptr, usize)>) -> Result<()> {
        let w = &self.w;
        self.add(h, n, skip, y)?;
        self.mul(&h.down, n, w.q, w.z, w.lo, LO)?;
        launch!(self.gpu, "low", (n, 1), 64, w.lo, w.q, w.z, LO as i32)?;
        self.mul(&h.up, n, w.q, w.z, w.gate, X)?;
        launch!(self.gpu, "gate", (2, n), 256, w.xn, w.gate, w.mixed, w.q, w.z)
    }
    fn half(&self, m: (Ptr, i32), n: usize, out: Ptr) -> Result<()> {
        let k = if n < 4 { 1 } else { 8 };
        launch!(self.gpu, &format!("mf_{k}"), (m.1 as usize, n.div_ceil(k)), 256, Mulf { a: m.0, x: self.w.mixed, out, groups: m.1, planes: (D / 8) as i32, stride: LO as i32, xstride: D as i32 })
    }
    fn mixer(&self, l: &Layer, n: usize, p0: usize) -> Result<()> {
        let (w, g) = (&self.w, &self.gpu);
        match &l.mixer {
            Mixer::Linear { qkvz, gates, kept, .. } => {
                // En los lotes cortos las entradas se guardan por capa, por si luego hay que quitar tokens del final.
                let [big, _, side] = if n <= ROWS { *kept } else { [w.big, w.c, w.gates] };
                self.mul(qkvz, n, w.q, w.z, big, QKVZ)?;
                self.half(*gates, n, side)?;
                self.linear(l, n, n, self.odd)?;
            }
            Mixer::Full { all, qnorm, knorm, iqnorm, iknorm, k, v, raw, pool } => {
                self.mul(all, n, w.q, w.z, w.big, QKVZ)?;
                let s = Store { input: w.big, knorm: *knorm, qnorm: *qnorm, iqnorm: *iqnorm, table: self.rope, k: *k, v: *v, raw: *raw, q: w.qs, iq: w.iq, stride: QKVZ as i32, p0: p0 as i32 };
                launch!(g, "keep", (n, 1), 128, s)?;
                launch!(g, "query", (4, n), 256, s)?;
                let (g0, g1) = (p0 / 4, (p0 + n) / 4);
                launch!(g, "pool", (g1 - g0, 1), 32, *raw, *iknorm, self.rope, *pool, g0 as i32)?;
                let pick = g1 > KEEP;
                if pick {
                    let stride = (self.ctx / 4 + 128) as i32;
                    launch!(g, "rate", (g1.div_ceil(128), n), 256, w.iq, *pool, w.rates, stride, p0 as i32)?;
                    launch!(g, "choose", (n, 1), 256, w.rates, w.list, stride, KEEP as i32, p0 as i32, KEEP as i32)?;
                }
                for t in (0..n).step_by(HEADS) {
                    let (m, p0) = ((n - t).min(HEADS), p0 + t);
                    let tiles = (p0 + m).min(KEEP * 4 + 3).div_ceil(128);
                    let by = |p: Ptr, words: usize| p + (t * words * 4) as u64;
                    let a = Attn {
                        q: by(w.qs, 4096), input: by(w.big, QKVZ), k: *k, v: *v, list: if pick { by(w.list, KEEP) } else { 0 }, part: w.part, meta: w.meta, qout: by(w.q, 1024), z: by(w.z, 128),
                        p0: p0 as i32, lstride: KEEP as i32, tiles: tiles as i32, stride: QKVZ as i32, keepn: KEEP as i32, pad: 0,
                    };
                    launch!(g, "attend", (tiles * 2, m), 256, a)?;
                    launch!(g, "join", (4, m), 256, a)?;
                }
            }
        }
        self.mul(&l.out, n, w.q, w.z, w.y, D)
    }
    /// Convolución y estado de la atención lineal con los `n` primeros tokens de un lote de `of`.
    fn linear(&self, l: &Layer, n: usize, of: usize, odd: usize) -> Result<()> {
        let (w, g) = (&self.w, &self.gpu);
        let Mixer::Linear { conv, decay, bias, norm, tail, state, kept, .. } = &l.mixer else { return Ok(()) };
        let [big, c, side] = if of <= ROWS { *kept } else { [w.big, w.c, w.gates] };
        launch!(g, "conv", (8, n), 256, Conv { input: big, old: tail[odd], next: tail[odd ^ 1], w: *conv, out: c, stride: QKVZ as i32, n: n as i32 })?;
        // Al escribir, token a token: así la respuesta no depende de cómo se repartan los lotes, haya borrador o no.
        launch!(g, if of <= ROWS { "delta_1" } else { "delta_8" }, (32, 1), 128, Delta {
            c, gates: side, zin: big + X as u64 * 4, decay: *decay, bias: *bias, norm: *norm, from: state[odd], state: state[odd ^ 1], q: w.q, z: w.z, gstride: LO as i32, zstride: QKVZ as i32, n: n as i32, pad: 0,
        })
    }
    /// `list`: cada experto con los sitios de sus tokens en la mezcla.
    fn run_experts(&self, list: &[(Group, Vec<u16>)]) -> Result<()> {
        let (w, g) = (&self.w, &self.gpu);
        // Los tokens de un experto van de 8 en 8, de 4 en 4... para leer sus pesos las menos veces posibles.
        let mut groups: [Vec<Group>; 4] = Default::default();
        for (x, out) in list {
            let mut rest = &out[..];
            for s in (0..4).rev() {
                while rest.len() >= 1 << s {
                    let mut x = *x;
                    x.out[..1 << s].copy_from_slice(&rest[..1 << s]);
                    groups[s].push(x);
                    rest = &rest[1 << s..];
                }
            }
        }
        for (s, list) in groups.iter().enumerate() {
            let k = 1 << s;
            // Grupos de filas que lleva cada warp: más cuando hay más tokens (véase EXPERT en qwen4.cu).
            let warps = [32, 16, 8, 8][s];
            for c in list.chunks(120) {
                let mut a = Experts { x: w.q, z: w.z, out: w.gu, e8p: self.e8p, count: c.len() as i32, k, p: [Group { body: 0, gu: 0, dn: 0, pad: [0; 3], out: [0; 8] }; 120] };
                a.p[..c.len()].copy_from_slice(c);
                launch!(g, &format!("expert_up_{k}"), ((c.len() * warps).div_ceil(8), 1), 256, a)?;
                launch!(g, "expert_act", (c.len() * k as usize, 1), 128, a, w.qs, w.part)?;
                (a.x, a.z, a.out) = (w.qs, w.part, w.y);
                launch!(g, &format!("expert_down_{k}"), ((c.len() * warps * 2).div_ceil(8), 1), 256, a)?;
            }
        }
        Ok(())
    }
    fn group(&self, id: usize) -> Group { let x = self.pack.experts[id]; Group { body: self.cache.ptr(id), gu: x.up, dn: x.down, pad: [0; 3], out: [0; 8] } }
    /// `layer`: la capa del modelo, o `None` para la del borrador.
    fn experts(&mut self, layer: Option<usize>, n: usize) -> Result<()> {
        let l = match layer { Some(i) => &self.layers[i], None => &self.draft.as_ref().context("Sin borrador")?.layer };
        let (route, shared, i) = (l.route, l.common, layer.unwrap_or(0));
        self.half(route, n, self.w.gates)?;
        let ids = self.ids.0.as_mut_ptr();
        for k in 0..n * TOP { unsafe { ids.add(k).write_volatile(-1) } }
        launch!(self.gpu, "route", (n, 1), 32, self.w.gates, self.ids.1, self.w.w, LO as i32)?;
        self.gpu.flush();
        let t = Instant::now();
        let mut got = vec![0usize; n * TOP];
        for (k, v) in got.iter_mut().enumerate() {
            let mut spins = 0u32;
            *v = loop {
                let v = unsafe { ids.add(k).read_volatile() };
                if v >= 0 { break v as usize; }
                spins += 1;
                if spins % 4096 == 0 { self.gpu.flush(); if t.elapsed().as_secs() > 20 { self.gpu.sync()?; bail!("La GPU no responde"); } }
                std::hint::spin_loop();
            };
            ensure!(*v < 256, "Experto no válido");
        }
        self.traffic.wait_s += t.elapsed().as_secs_f64();
        // Los tokens de cada experto, en el orden en que aparecen.
        let mut spot = [usize::MAX; 256];
        let mut list: Vec<(usize, Vec<u16>)> = vec![];
        for (k, &e) in got.iter().enumerate() {
            if spot[e] == usize::MAX { spot[e] = list.len(); list.push((i * 256 + e, vec![])); }
            list[spot[e]].1.push((k / TOP * PAIRS + k % TOP) as u16);
        }
        let blank = Group { body: shared, gu: S8, dn: S8, pad: [0; 3], out: [0; 8] };
        let mut hits = vec![(blank, (0..n).map(|t| (t * PAIRS + TOP) as u16).collect())];
        if layer.is_none() {
            let all = &self.draft.as_ref().unwrap().bodies;
            hits.extend(list.into_iter().map(|(id, out)| (all[id], out)));
            return self.run_experts(&hits);
        }
        self.cache.tick += 1;
        self.traffic.asked += list.len() as u64;
        // Primero se marcan los que ya están, para no echar a ninguno que haga falta en esta capa.
        let (here, away): (Vec<_>, Vec<_>) = list.into_iter().partition(|(id, _)| self.cache.place[*id] != NONE);
        // Al leer un lote grande, los de uso raro no desplazan a los habituales.
        let common = |out: &Vec<u16>| n <= ROWS || out.len() * 16 >= n;
        for (id, out) in here { self.cache.touch(id, common(&out)); hits.push((self.group(id), out)); }
        let mut misses = vec![];
        for (id, out) in away {
            self.traffic.missed += 1;
            self.traffic.bytes += self.cache.fetch(&self.gpu, id, common(&out))? as u64;
            misses.push((self.group(id), out));
        }
        self.run_experts(&hits)?;
        if !misses.is_empty() {
            self.cache.lane.join(&self.gpu)?;
            self.run_experts(&misses)?;
        }
        Ok(())
    }
    fn ngrams(&mut self, n: usize) -> Result<()> {
        let (t, w, g) = (&mut self.table, &self.w, &self.gpu);
        if t.base + 9 + n > HIST {
            g.copy(t.hist, t.hist + (t.base * X * 4) as u64, 9 * X * 4)?;
            t.base = 0;
        }
        let rows: Vec<_> = (0..n).map(|i| { let at = self.pos + i; t.rows.rows(self.past[at], [1, 2].map(|k| at.checked_sub(k).map(|j| self.past[j]))) }).collect();
        self.staging.send(g, w.input, n * D, |v| rows.par_iter().zip(v.par_chunks_exact_mut(D)).try_for_each(|(r, v)| t.rows.read(r, v)))?;
        launch!(g, "turn", (n * 2, 1), 256, w.input, w.q, w.z)?;
        let a = Ngram { x: w.x, key: w.key, value: w.value, nkey: t.norms[0], nquery: t.norms[1], nconv: t.norms[2], w: t.conv, gated: w.gate, hist: t.hist + (t.base * X * 4) as u64 };
        t.base += n;
        let t = &self.table;
        self.mul(&t.key, n, w.q, w.z, w.key, X)?;
        self.mul(&t.value, n, w.q, w.z, w.value, D)?;
        launch!(g, "ngram_gate", (HC, n), 512, a)?;
        launch!(g, "ngram_add", (8, n), 256, a)
    }
    fn step(&mut self, ids: &[u32], outputs: usize) -> Result<()> {
        let n = ids.len();
        ensure!(n > 0 && n <= BATCH && outputs <= ROWS && self.pos + n <= self.ctx, "El contexto de {} tokens está lleno", self.ctx);
        self.embed(ids)?;
        self.past.truncate(self.pos);
        self.past.extend(ids);
        launch!(self.gpu, "spread", (8, n), 256, self.w.input, self.w.x)?;
        let mut y = None;
        for i in 0..self.layers.len() {
            if i == 1 {
                // La tabla de n-gramas actúa sobre el residuo: antes hay que sumarle la salida de la capa 0.
                self.add(&self.layers[1].mix[0], n, 0, y.take())?;
                self.ngrams(n)?;
            }
            self.mix(&self.layers[i].mix[0], n, 0, y)?;
            self.mixer(&self.layers[i], n, self.pos)?;
            self.mix(&self.layers[i].mix[1], n, 0, Some((self.w.y, 1)))?;
            self.experts(Some(i), n)?;
            y = Some((self.w.y, PAIRS));
            if let Some(mut f) = self.trace.take() {
                // Cada capa deja el residuo a falta de su última suma: se cierra aquí para poder compararlo.
                self.add(&self.end, n, 0, y.take())?;
                let mut v = vec![0f32; n * X];
                self.gpu.download(&mut v, self.w.x)?;
                f.write_all(&v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>())?;
                self.trace = Some(f);
            }
        }
        if self.draft.is_some() && n > outputs { self.add(&self.end, n - outputs, 0, y)?; }
        if outputs > 0 {
            self.mix(&self.end, outputs, n - outputs, y)?;
            self.mul(&self.head, outputs, self.w.q, self.w.z, self.w.logits, self.vocab.next_multiple_of(32))?;
        }
        self.last = (self.pos, n);
        self.pos += n;
        self.odd ^= 1;
        if let Some(d) = &mut self.draft {
            ensure!(d.done + d.rows + n == self.pos, "El borrador ha perdido la cuenta");
            self.gpu.copy(d.wait + (d.rows * X * 4) as u64, self.w.x, n * X * 4)?;
            d.rows += n;
            d.chain = None;
            // El último residuo espera a conocer el token que le sigue.
            if d.rows > ROWS { let ids = self.past[d.done + 1..self.pos].to_vec(); self.feed(&ids)?; }
        }
        Ok(())
    }
    /// El borrador lee los residuos pendientes; `ids` son los tokens que siguen a cada uno. Deja sin cerrar la última suma.
    fn feed(&mut self, ids: &[u32]) -> Result<()> {
        for c in ids.chunks(BATCH / 2) {
            let d = self.draft.as_ref().context("Sin borrador")?;
            let (from, at) = (d.wait, d.done);
            self.draft_layer(c, from, at)?;
            let d = self.draft.as_mut().unwrap();
            // Los que quedan pasan al principio, por partes para que origen y destino no se pisen.
            let (rest, n) = (d.rows - c.len(), c.len());
            for s in (0..rest).step_by(n) { self.gpu.copy(d.wait + (s * X * 4) as u64, d.wait + ((s + n) * X * 4) as u64, (rest - s).min(n) * X * 4)?; }
            d.rows = rest;
            d.done += n;
        }
        Ok(())
    }
    fn draft_layer(&mut self, ids: &[u32], from: Ptr, at: usize) -> Result<()> {
        let n = ids.len();
        ensure!(at + n <= self.ctx, "El contexto de {} tokens está lleno", self.ctx);
        self.embed(ids)?;
        let (w, d) = (&self.w, self.draft.as_ref().context("Sin borrador")?);
        launch!(self.gpu, "enter", (HC, n), 512, Enter { embed: w.input, resid: from, nembed: d.norms[0], nresid: d.norms[1], q: w.q, z: w.z })?;
        self.mul(&d.join, n * HC, w.q, w.z, w.x, D)?;
        self.mix(&d.layer.mix[0], n, 0, None)?;
        self.mixer(&d.layer, n, at)?;
        self.mix(&d.layer.mix[1], n, 0, Some((w.y, 1)))?;
        self.experts(None, n)
    }
    fn embed(&mut self, ids: &[u32]) -> Result<()> {
        ensure!(ids.iter().all(|&t| (t as usize) < self.vocab), "Token fuera del vocabulario");
        let table = self.pack.tensor("model.language_model.embed_tokens.weight")?;
        self.staging.send(&self.gpu, self.w.input, ids.len() * D, |v| ids.iter().zip(v.chunks_exact_mut(D)).try_for_each(|(&t, v)| self.pack.row(table, t as usize, v)))
    }
    fn best(&self, rows: usize, vocab: usize, stride: usize) -> Result<Vec<Guess>> {
        let spans = vocab.div_ceil(SPAN);
        launch!(self.gpu, "argmax", (spans, rows), 256, self.w.logits, self.w.best, stride as i32, vocab as i32, SPAN as i32)?;
        let mut all = vec![Best::default(); spans * rows];
        self.gpu.download(&mut all, self.w.best)?;
        all.chunks(spans).map(|r| {
            let b = r.iter().fold(r[0], |a, b| if b.p > a.p { *b } else { a });
            if self.gpu.measuring() { return Ok(Guess { id: 1000, p: 1. }); }
            ensure!(b.id >= 0 && b.p.is_finite(), "Logits no válidos");
            let sum: f32 = r.iter().map(|x| x.sum * (x.p - b.p).exp()).sum();
            Ok(Guess { id: b.id as u32, p: 1. / sum })
        }).collect()
    }
}
impl crate::generate::Lm for Engine {
    fn gpu(&self) -> &Gpu { &self.gpu }
    fn ctx(&self) -> usize { self.ctx }
    fn pos(&self) -> usize { self.pos }
    fn batch(&self) -> usize { BATCH }
    fn vocab(&self) -> usize { self.vocab }
    fn eval(&mut self, ids: &[u32], outputs: usize) -> Result<()> {
        let last = ids.len().div_ceil(BATCH);
        for (i, c) in ids.chunks(BATCH).enumerate() { self.step(c, if i + 1 == last { outputs.min(c.len()).min(ROWS) } else { 0 })?; }
        Ok(())
    }
    fn greedy(&self, rows: usize) -> Result<Vec<Guess>> { self.best(rows, self.vocab, self.vocab.next_multiple_of(32)) }
    fn logits(&self, row: usize) -> Result<Vec<f32>> {
        let mut v = vec![0.; self.vocab];
        self.gpu.download(&mut v, self.w.logits + (row * self.vocab.next_multiple_of(32) * 4) as u64)?;
        Ok(v)
    }
    fn report(&mut self) -> Option<String> {
        let t = std::mem::take(&mut self.traffic);
        Some(format!("Expertos: {} usos, {:.1} % en la GPU, {} MiB subidos, {:.0} ms esperando la elección", t.asked, 100. * (t.asked - t.missed) as f64 / t.asked.max(1) as f64, t.bytes >> 20, t.wait_s * 1e3))
    }
    fn has_draft(&self) -> bool { self.draft.is_some() }
    fn drafting(&self) -> (usize, f32) { (2, 0.5) }
    fn propose(&mut self, id: u32) -> Result<Guess> {
        let d = self.draft.as_ref().context("Sin borrador")?;
        let n = match d.chain {
            // Después de la primera propuesta, el borrador sigue con su propio residuo.
            Some((from, at)) => { self.draft_layer(&[id], from, at)?; 1 }
            None => {
                let mut ids = self.past[d.done + 1..self.pos].to_vec();
                ids.push(id);
                self.feed(&ids)?;
                ids.len()
            }
        };
        let d = self.draft.as_ref().unwrap();
        self.mix(&d.end, 1, n - 1, Some((self.w.y, PAIRS)))?;
        let common = d.head.groups as usize * 32;
        self.mul(&d.head, 1, self.w.q, self.w.z, self.w.logits, common)?;
        let at = d.chain.map_or(self.pos, |c| c.1 + 1);
        self.draft.as_mut().unwrap().chain = Some((self.w.x + ((n - 1) * X * 4) as u64, at));
        Ok(self.best(1, common.min(self.vocab), common)?[0])
    }
    /// Vuelve al principio o quita tokens del final del último lote, si fue corto.
    fn rewind(&mut self, p: usize) -> Result<()> {
        if p == self.pos { return Ok(()); }
        if p > 0 {
            let (start, n) = self.last;
            ensure!(p > start && p < start + n && n <= ROWS, "Qwen4 solo puede deshacer tokens del último lote");
            // El estado de antes del lote sigue en el otro búfer: se repite con los tokens que quedan.
            for l in &self.layers { self.linear(l, p - start, n, self.odd ^ 1)?; }
            self.table.base -= self.pos - p;
            if let Some(d) = &mut self.draft { d.rows -= self.pos - p; }
            self.pos = p;
            self.last.1 = n;
            return Ok(());
        }
        for l in &self.layers {
            if let Mixer::Linear { tail, state, .. } = &l.mixer {
                self.gpu.clear(tail[0], 3 * X * 4)?;
                self.gpu.clear(state[0], 32 * 128 * 128 * 4)?;
            }
        }
        self.gpu.clear(self.table.hist, 9 * X * 4)?;
        if let Some(d) = &mut self.draft { (d.rows, d.done, d.chain) = (0, 0, None); }
        (self.table.base, self.pos, self.odd, self.last) = (0, 0, 0, (0, 0));
        Ok(())
    }
}

impl Cache {
    fn new(gpu: &Gpu, pack: &Pack) -> Result<Self> {
        let sizes: Vec<usize> = pack.experts.iter().map(Pack::expert_size).collect();
        let total: usize = sizes.iter().map(|s| s.next_multiple_of(256)).sum();
        let ram = match gpu.pinned(total) { Some(m) => m, None => { eprintln!("Aviso: no se puede fijar {} MiB de RAM; las copias a la GPU irán más lentas", total >> 20); Box::leak(vec![0u8; total].into_boxed_slice()) } };
        let (mut at, mut from, mut rest, mut jobs) = (vec![], 0, &mut *ram, vec![]);
        for (x, &n) in pack.experts.iter().zip(&sizes) {
            let (a, b) = rest.split_at_mut(n.next_multiple_of(256));
            jobs.push((x, &mut a[..n]));
            rest = b;
            at.push((from, n, 0));
            from += n.next_multiple_of(256);
        }
        // En el orden del archivo, para leer el disco seguido.
        jobs.sort_by_key(|j| j.0.at);
        jobs.into_par_iter().with_max_len(8).try_for_each(|(x, o)| pack.expert(x, o))?;
        let mut kinds = sizes.clone();
        kinds.sort(); kinds.dedup();
        for (a, s) in at.iter_mut().zip(&sizes) { a.2 = kinds.binary_search(s).unwrap(); }
        // Reparto: se llena la GPU con los más usados por byte según el perfil del pack.
        let mut order: Vec<u32> = (0..sizes.len() as u32).collect();
        if let Some(t) = pack.tensors.get("sq.expert_profile_strp").filter(|t| t.data.starts_with(b"STRP") && t.data.len() == 8 + sizes.len() * 16) {
            let list: Vec<u32> = t.data[8..].chunks_exact(16).map(|r| u16::from_le_bytes([r[0], r[1]]) as u32 * 256 + u16::from_le_bytes([r[2], r[3]]) as u32).collect();
            let mut seen = vec![false; sizes.len()];
            if list.iter().all(|&i| (i as usize) < seen.len() && !std::mem::replace(&mut seen[i as usize], true)) { order = list; }
        }
        let (free, _) = gpu.memory()?;
        let spare: usize = std::env::var("LIMELLM_EXPERTS_MB").ok().and_then(|v| v.parse::<usize>().ok()).map_or(free.saturating_sub(96 << 20), |v| (v << 20).min(free));
        let (mut used, mut count) = (0, vec![0; kinds.len()]);
        // Como mínimo, todos los de una capa a la vez.
        for (c, k) in count.iter_mut().zip(0..) { *c = at.chunks(256).map(|l| l.iter().filter(|a| a.2 == k).count()).max().unwrap_or(0); used += *c * kinds[k]; }
        ensure!(used <= spare, "No cabe ni la caché mínima de expertos: faltan {} MiB de GPU", (used - spare.min(used)) >> 20);
        let mut taken = vec![0; kinds.len()];
        let mut chosen = vec![];
        for &id in &order {
            let k = at[id as usize].2;
            if taken[k] == count[k] { if used + kinds[k] > spare { continue; } count[k] += 1; used += kinds[k]; }
            taken[k] += 1;
            chosen.push(id);
        }
        let mut pools = vec![];
        for (k, &size) in kinds.iter().enumerate() { pools.push(Pool { base: gpu.alloc(count[k] * size)?, size, slots: vec![Slot { id: NONE, rank: 0, seen: 0 }; count[k]] }); }
        let mut c = Self { ram, at, pools, place: vec![NONE; sizes.len()], tick: 1, lane: Lane::new(gpu)? };
        // Los más usados entran los últimos: son los que más tardarán en salir.
        for &id in chosen.iter().rev() { c.tick += 1; c.fetch(gpu, id as usize, true)?; }
        c.lane.join(gpu)?;
        gpu.sync()?;
        Ok(c)
    }
    fn ptr(&self, id: usize) -> Ptr { let p = &self.pools[self.at[id].2]; p.base + self.place[id] as u64 * p.size as u64 }
    fn touch(&mut self, id: usize, common: bool) {
        let s = &mut self.pools[self.at[id].2].slots[self.place[id] as usize];
        s.seen = self.tick;
        if common { s.rank = self.tick; }
    }
    /// Sube un experto al hueco que lleva más tiempo sin usarse. Si no es `common`, será el primero en salir.
    fn fetch(&mut self, gpu: &Gpu, id: usize, common: bool) -> Result<usize> {
        let (from, n, k) = self.at[id];
        let p = &mut self.pools[k];
        let (i, s) = p.slots.iter_mut().enumerate().filter(|(_, s)| s.seen < self.tick).min_by_key(|(_, s)| s.rank).context("La caché de expertos es demasiado pequeña")?;
        if s.id != NONE { self.place[s.id as usize] = NONE; }
        *s = Slot { id: id as u32, rank: if common { self.tick } else { 0 }, seen: self.tick };
        self.place[id] = i as u32;
        let ram: &'static [u8] = self.ram;
        self.lane.send(gpu, p.base + (i * n) as u64, &ram[from..from + n])?;
        Ok(n)
    }
}

/// Comprueba en esta GPU el producto con los ocho códigos frente a la CPU, con datos al azar.
pub fn selftest(gpu: &Gpu) -> Result<()> {
    let mut seed = 7u64;
    let mut next = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 33) as u32 };
    let codes: Vec<u8> = (0..2048).map(|_| (next() % 8) as u8).collect();
    let e8p = gpu.store(&codes)?;
    let (rows, cols, most) = (64, 2048, 70);
    let x: Vec<f32> = (0..most * cols).map(|_| (next() % 2001) as f32 / 1000. - 1.).collect();
    let (from, q, z, out) = (gpu.store(&x)?, gpu.alloc(most * cols)?, gpu.alloc(most * cols / 8)?, gpu.alloc(most * rows * 4)?);
    launch!(gpu, "turn", (most * 2, 1), 256, from, q, z)?;
    let mut turned = x.clone();
    turned.chunks_exact_mut(128).for_each(strata::hadamard);
    let (mut bad, mut count, mut worst) = (0, 0, 0f32);
    for code in 1..=8u8 {
        let sb = strata::block(code)?;
        let mut data: Vec<u8> = (0..rows * cols / 256 * sb).map(|_| if code == strata::S15 { next() % 243 } else { next() % 256 } as u8).collect();
        for b in data.chunks_exact_mut(sb) { b[..2].copy_from_slice(&half::f16::from_f32((next() % 1000 + 1) as f32 * 1e-5).to_le_bytes()); }
        let mut w = vec![0f32; rows * cols];
        strata::decode(code, &data, &codes, &mut w)?;
        let want: Vec<f32> = turned.par_chunks_exact(cols).flat_map_iter(|x| w.chunks_exact(cols).map(move |w| w.iter().zip(x).map(|(a, b)| a * b).sum::<f32>())).collect();
        let mut v = vec![0; strata::size(code, rows, cols)?];
        strata::planes(code, &[&data], rows, cols, &mut v)?;
        let n = (rows * cols / 256) as u64;
        let a = gpu.store(&v)?;
        let u = a + n * ((sb as u64 - 6) / 16 * 16);
        let m = Mat { a, u, e: u + n * 4, d: u + n * if code == strata::S15 { 8 } else { 4 }, code: code as i32, groups: (rows / 32) as i32, sbs: (cols / 256) as i32, pad: 0 };
        for k in (1..=8).chain([17, 64, most]) {
            gpu.clear(out, most * rows * 4)?;
            for segs in if k <= 8 { vec![1, 4] } else { vec![1] } {
                if k <= 8 { launch!(gpu, &format!("mv_{code}_{k}"), (1, 1), 256, Mul { m, x: q, z, out, e8p, stride: rows as i32, segs })?; }
                else { launch!(gpu, &format!("mm_{code}"), (1, k.div_ceil(64)), 256, Mul { m, x: q, z, out, e8p, stride: rows as i32, segs: k as i32 })?; }
                let mut got = vec![0f32; k * rows];
                gpu.download(&mut got, out)?;
                // Error relativo por vector: el redondeo a int8 deja un 0,6 %; un peso mal leído, mucho más.
                let error = got.chunks(rows).zip(want.chunks(rows)).map(|(g, w)| (g.iter().zip(w).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / w.iter().map(|v| v * v).sum::<f32>()).sqrt()).fold(0., f32::max);
                count += 1;
                worst = worst.max(error);
                if !(error < 0.015) { bad += 1; println!("Strata código {code}, {k} vectores, {segs} partes: error {error:.3}"); }
            }
        }
    }
    println!("Strata: {} de {count} pruebas correctas, error máximo {:.2} %", count - bad, worst * 100.);
    ensure!(bad == 0, "Hay kernels de Strata que fallan en esta GPU");
    Ok(())
}
