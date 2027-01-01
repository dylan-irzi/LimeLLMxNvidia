//! Ejecuta el modelo en la GPU. Las operaciones pequeñas entre dos matrices van juntas en un solo kernel
//! y su salida ya sale cuantizada para la matriz siguiente.
use crate::{cuda::{Gpu, Ptr, Staging}, gguf::{Gguf, Tensor}, launch, model::*, pack::{Form, Mat}, quant};
use std::cell::Cell;
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;

pub const BATCH: usize = 1024;       // tokens por lote de lectura
pub const ROWS: usize = 8;          // filas con logits por lote
pub const MM_GROUPS: usize = 8;   // grupos de 32 filas por bloque de mm (MMR en kernels.cu)
const SEGS: usize = 8;              // máximo de sumas parciales por matriz
const SPAN: usize = 16384;          // tramo del vocabulario por bloque en argmax

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Best { p: f32, id: i32, sum: f32, pad: i32 }
/// Token más probable y la probabilidad que le da el modelo.
#[derive(Clone, Copy, Debug)]
pub struct Guess { pub id: u32, pub p: f32 }

/// Operaciones del grafo, con los mismos campos que en kernels.cu.
macro_rules! args { ($($name:ident { $($f:ident: $t:ty),* $(,)? })*) => { $(#[repr(C)] #[derive(Clone, Copy)] pub struct $name { $(pub $f: $t),* })* } }
args! {
    Mul { m: Mat, x: Ptr, side: Ptr, xf: Ptr, out: Ptr, stride: i32, segs: i32, segstep: i32, pad: i32 }
    Resid { x: Ptr, y: Ptr, bias: Ptr, post: Ptr, norm: Ptr, to: To, ystride: i32, embd: i32, chunks: i32, segs: i32, segstep: i32, scale: f32, eps: f32, pad: i32 }
    Act { g: Ptr, u: Ptr, to: To, gs: i32, us: i32, kind: i32, chunks: i32, segs: i32, segstep: i32, usegs: i32, pad: i32 }
    Heads { q: Ptr, k: Ptr, v: Ptr, qnorm: Ptr, knorm: Ptr, freq: Ptr, qb: Ptr, kb: Ptr, vb: Ptr, kk: Ptr, vv: Ptr, qs: i32, ks: i32, vs: i32, heads: i32, kv: i32, dim: i32, n: i32, p0: i32, ring: i32, vnorm: i32, pairs: i32, segs: i32, segstep: i32, eps: f32 }
    Attn { q: Ptr, out: Ptr, k: Ptr, v: Ptr, part: Ptr, to: To, qs: i32, os: i32, heads: i32, kv: i32, n: i32, p0: i32, ring: i32, window: i32, cap: i32, scale: f32 }
    PleArgs { proj: Ptr, rows: Ptr, norm: Ptr, out: Ptr, stride: i32, p: i32, l: i32, segs: i32, segstep: i32, eps: f32 }
    Argmax { logits: Ptr, out: Ptr, stride: i32, vocab: i32, span: i32, pad: i32 }
    To { x: Ptr, side: Ptr, xf: Ptr }       // entrada de la matriz siguiente: int8, escalas y f32 (0: no hace falta)
}
const NONE: To = To { x: 0, side: 0, xf: 0 };
const ANY: i32 = 1 << 30;                   // cap: sin límite

/// Una operación del programa de un solo lanzamiento.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Op { kind: i32, form: i32, units: i32, sync: i32, body: [u64; 22] }
impl Op {
    fn new<T: Copy>(kind: i32, form: i32, units: usize, body: T) -> Self {
        const { assert!(size_of::<T>() <= 176 && align_of::<T>() <= 8) };
        let mut op = Self { kind, form, units: units as i32, sync: 1, body: [0; 22] };
        unsafe { std::ptr::copy_nonoverlapping((&body as *const T).cast::<u8>(), op.body.as_mut_ptr().cast(), size_of::<T>()) };
        op
    }
}

/// Dónde va el grafo: cada operación a la GPU en cuanto llega, o a un programa para n tokens.
enum Run<'a> { Now(&'a Gpu), Later { ops: Vec<Op>, blocks: usize } }
impl Run<'_> {
    /// Devuelve en cuántas sumas parciales queda el resultado y su separación. Sin `split`, siempre una:
    /// los logits los lee quien no sabe juntarlas.
    fn mul(&mut self, w: &Work, f: &Fused, v: View, out: Ptr, split: bool) -> Result<(i32, i32)> {
        let c = f.chunks();
        let (act, side, af) = (w.act + (v.skip * c * 32) as u64, w.side + (v.skip * c * 8) as u64, w.af + (v.skip * c * 128) as u64);
        let (segs, step) = match self {
            Self::Now(_) => (1, 0),
            // Con pocas filas se reparten también las columnas: se elige el corte con menos bloques esperando a otros.
            Self::Later { blocks, .. } => {
                let cost = |s: &usize| f.parts.iter().map(|p| (p.0.mat.groups as usize * s).div_ceil(*blocks)).sum::<usize>() * (c.div_ceil(*s) + 4);
                ((1..=if split { SEGS.min(c / 8).max(1) } else { 1 }).min_by_key(cost).unwrap(), f.stride * v.n)
            }
        };
        let last = f.parts.len() - 1;
        for (i, (m, at)) in f.parts.iter().enumerate() {
            let (g, tag) = (m.mat.groups as usize, m.form.tag());
            let a = Mul { m: m.mat, x: act, side, xf: af, out: out + ((v.skip * f.stride + at) * 4) as u64, stride: f.stride as i32, segs: segs as i32, segstep: step as i32, pad: 0 };
            match self {
                Self::Later { ops, .. } => { let mut op = Op::new(0, m.form as i32, g * segs, a); op.sync = (i == last) as i32; ops.push(op); }
                Self::Now(gpu) if v.n <= 8 => launch!(gpu, &format!("mv_{tag}_{}", v.n), (g, 1), 256, a)?,
                Self::Now(gpu) => {
                    let (n, stride) = (v.n as i32, a.stride);
                    if m.form == Form::F16 { launch!(gpu, "mm_f16", (g.div_ceil(4), v.n.div_ceil(64)), 256, a.m, a.xf, a.out, stride, n)?; }
                    else { launch!(gpu, &format!("mm_{tag}"), (g.div_ceil(MM_GROUPS), v.n.div_ceil(64)), 256, a.m, a.x, a.side, a.out, stride, n)?; }
                }
            }
        }
        Ok((segs as i32, step as i32))
    }
    fn resid(&mut self, mut a: Resid, v: View) -> Result<()> {
        a.x += (v.skip * a.chunks as usize * 128) as u64;
        if a.y != 0 { a.y += (v.skip * a.ystride as usize * 4) as u64; }
        match self {
            Self::Now(gpu) => launch!(gpu, "resid", (v.n, 1), (a.chunks as usize * 2).next_multiple_of(32), a),
            Self::Later { ops, .. } => { ops.push(Op::new(1, 0, 0, a)); Ok(()) }
        }
    }
    fn act(&mut self, mut a: Act, v: View) -> Result<()> {
        a.g += (v.skip * a.gs as usize * 4) as u64;
        if a.u != 0 { a.u += (v.skip * a.us as usize * 4) as u64; }
        let n = v.n as i32;
        match self {
            Self::Now(gpu) => launch!(gpu, "act", ((v.n * a.chunks as usize).div_ceil(128), 1), 256, a, n),
            Self::Later { ops, .. } => { ops.push(Op::new(2, 0, 0, a)); Ok(()) }
        }
    }
    fn heads(&mut self, a: Heads) -> Result<()> {
        let units = (a.n * (a.heads + if a.k != 0 { 2 * a.kv } else { 0 })) as usize;
        match self {
            Self::Now(gpu) => launch!(gpu, "heads", (units.div_ceil(4), 1), 128, a),
            Self::Later { ops, .. } => { ops.push(Op::new(3, 0, units, a)); Ok(()) }
        }
    }
    fn attn(&mut self, a: Attn, dim: usize, v: View) -> Result<()> {
        match self {
            Self::Now(gpu) => {
                let (per, kv, (few, many)) = ((a.n * a.heads / a.kv) as usize, a.kv as usize, attn_rows(dim));
                if per <= 64 { launch!(gpu, &format!("attn_few_{dim}"), (per.div_ceil(few), kv), 256, a)?; }
                else { launch!(gpu, &format!("attn_many_{dim}"), (per.div_ceil(many), kv), 256, a)?; }
                self.act(Act { g: a.out, u: 0, to: a.to, gs: a.os, us: 0, kind: 2, chunks: a.os / 32, segs: 1, segstep: 0, usegs: 1, pad: 0 }, View { skip: 0, n: v.n })
            }
            Self::Later { ops, .. } => { ops.push(Op::new(4, dim as i32, 0, a)); ops.push(Op::new(5, dim as i32, 0, a)); Ok(()) }
        }
    }
    fn ple(&mut self, a: PleArgs, n: usize) -> Result<()> {
        let (units, ni) = (n * a.l as usize, n as i32);
        match self {
            Self::Now(gpu) => launch!(gpu, "ple", (units.div_ceil(8), 1), 256, a, ni),
            Self::Later { ops, .. } => { ops.push(Op::new(6, 0, units, a)); Ok(()) }
        }
    }
    fn argmax(&mut self, a: Argmax, rows: usize) -> Result<()> {
        let spans = (a.vocab as usize).div_ceil(SPAN);
        match self {
            Self::Now(gpu) => launch!(gpu, "argmax", (spans, rows), 256, a),
            Self::Later { ops, .. } => { ops.push(Op::new(7, 0, spans * rows, a)); Ok(()) }
        }
    }
}
/// Programa subido a la GPU: el mismo sirve para todas las posiciones.
struct Program { ops: Ptr, count: usize, n: usize, names: Vec<String> }

struct Work { x: Ptr, act: Ptr, side: Ptr, af: Ptr, y: Ptr, h: Ptr, ple: Ptr, ple_rows: Ptr, part: Ptr, hidden: Ptr, logits: Ptr, best: Ptr }

/// Filas [skip, skip + n) del lote, que empieza en la posición p0 + skip.
#[derive(Clone, Copy)]
struct View { skip: usize, n: usize }

struct Ple { embd: Tensor, proj: Fused, norm: Ptr, dim: usize }
pub struct Engine {
    pub gpu: Gpu,
    pub model: Model,
    embd: Tensor,
    ple: Option<Ple>,
    head: Fused,
    kv: Vec<Kv>,
    w: Work,
    stage: Staging,
    pub ctx: usize,
    pub pos: usize,
    draft: Option<Draft>,
    last: (usize, usize, bool),     // primera fila con logits del último lote, cuántas y si ya está el argmax
    heads: usize,                   // el máximo por capa
    blocks: usize,                  // bloques del programa de un solo lanzamiento; 0: no se usa
    programs: [Option<Program>; ROWS + 1],  // 0: borrador; n: n tokens
    base: Cell<u32>,                // barreras pasadas hasta ahora
    bar: Ptr,
    times: Ptr,
}
struct Draft { model: Model, before: Fused, after: Fused, head: Fused, state: Ptr, logits: Ptr }

/// Consultas por bloque de attn_few y attn_many.
pub fn attn_rows(dim: usize) -> (usize, usize) { (if dim == 64 { 4 } else { 2 }, 8 * 4 * 512 / dim) }

/// Una fila por token. Con pocas, en este mismo hilo: despertar a otros tarda más que el trabajo.
fn each_row(v: &mut [f32], width: usize, ids: &[u32], f: impl Fn(&mut [f32], usize) -> Result<()> + Sync) -> Result<()> {
    if ids.len() <= ROWS { return v.chunks_exact_mut(width).zip(ids).try_for_each(|(o, &i)| f(o, i as usize)); }
    v.par_chunks_exact_mut(width).with_min_len(8).zip(ids).try_for_each(|(o, &i)| f(o, i as usize))
}
/// Salidas que necesita la matriz siguiente.
fn outputs(w: &Work, f: &Fused, v: View) -> To {
    let (q, x) = f.needs();
    let at = v.skip * f.chunks();
    To { x: if q { w.act + (at * 32) as u64 } else { 0 }, side: if q { w.side + (at * 8) as u64 } else { 0 }, xf: if x { w.af + (at * 128) as u64 } else { 0 } }
}
/// Suma y a x (con su norma post) y prepara la entrada normalizada de la matriz siguiente.
#[allow(clippy::too_many_arguments)]
fn resid(run: &mut Run, w: &Work, p: &Params, v: View, y: Option<(&Fused, (i32, i32), Ptr, Ptr)>, scale: f32, norm: Ptr, to: To) -> Result<()> {
    let (y, ystride, (segs, segstep), bias, post) = y.map_or((0, 0, (1, 0), 0, 0), |(f, s, bias, post)| (w.y, f.stride as i32, s, bias, post));
    run.resid(Resid { x: w.x, y, bias, post, norm, to, ystride, embd: p.embd as i32, chunks: p.embd.div_ceil(32) as i32, segs, segstep, scale, eps: p.eps, pad: 0 }, v)
}
fn quantize(run: &mut Run, g: Ptr, width: usize, v: View, to: To) -> Result<()> { copy(run, g, width, (1, 0), v, to) }
/// Copia y cuantiza, juntando las sumas parciales.
fn copy(run: &mut Run, g: Ptr, width: usize, (segs, segstep): (i32, i32), v: View, to: To) -> Result<()> {
    run.act(Act { g, u: 0, to, gs: width as i32, us: 0, kind: 2, chunks: width.div_ceil(32) as i32, segs, segstep, usegs: 1, pad: 0 }, v)
}

/// Una capa. Su entrada normalizada ya está en w.act y deja ahí la de `next`.
#[allow(clippy::too_many_arguments)]
fn layer(run: &mut Run, w: &Work, p: &Params, l: &Layer, kv: &Kv, v: &mut View, p0: usize, cap: i32, keep: usize, ple: Option<(Ptr, usize)>, next: Ptr, c_next: impl Fn(View) -> To) -> Result<()> {
    let (segs, segstep) = run.mul(w, &l.qkv, *v, w.y, true)?;
    let qs = l.qkv.stride;
    let base = w.y + (v.skip * qs * 4) as u64;
    let at = |i: usize| if l.own { base + l.qkv.at[i] as u64 * 4 } else { 0 };
    let q = base + l.qkv.at[0] as u64 * 4;
    run.heads(Heads {
        q, k: at(1), v: at(2), qnorm: l.q_norm, knorm: l.k_norm, freq: l.freq, qb: l.qkv_bias[0], kb: l.qkv_bias[1], vb: l.qkv_bias[2], kk: kv.k, vv: kv.v,
        qs: qs as i32, ks: qs as i32, vs: qs as i32, heads: l.heads as i32, kv: l.kvh as i32, dim: l.dim as i32, n: v.n as i32,
        p0: (p0 + v.skip) as i32, ring: kv.ring as i32, vnorm: p.vnorm as i32, pairs: p.pairs as i32, segs, segstep, eps: p.eps,
    })?;
    run.attn(Attn {
        q, out: w.h, k: kv.k, v: kv.v, part: w.part, to: outputs(w, &l.out, *v), qs: qs as i32, os: (l.heads * l.dim) as i32, heads: l.heads as i32, kv: l.kvh as i32, n: v.n as i32,
        p0: (p0 + v.skip) as i32, ring: kv.ring as i32, window: l.window as i32, cap, scale: p.kq_scale.unwrap_or((l.dim as f32).powf(-0.5)),
    }, l.dim, *v)?;
    // De aquí en adelante solo hacen falta las filas que llegan a la salida.
    if keep < v.n { *v = View { skip: v.skip + v.n - keep, n: keep }; }
    let s = run.mul(w, &l.out, *v, w.y, true)?;
    resid(run, w, p, *v, Some((&l.out, s, l.out_bias, l.post_attn)), 1., l.ffn_norm, outputs(w, &l.gate_up, *v))?;
    let (segs, segstep) = run.mul(w, &l.gate_up, *v, w.y, true)?;
    let gs = l.gate_up.stride as i32;
    run.act(Act { g: w.y + l.gate_up.at[0] as u64 * 4, u: w.y + l.gate_up.at[1] as u64 * 4, to: outputs(w, &l.down, *v), gs, us: gs, kind: p.silu as i32, chunks: (l.ff / 32) as i32, segs, segstep, usegs: segs, pad: 0 }, *v)?;
    let s = run.mul(w, &l.down, *v, w.y, true)?;
    if let (Some((gate, proj)), Some((rows, step))) = (&l.ple, ple) {
        resid(run, w, p, *v, Some((&l.down, s, 0, l.post_ffn)), 1., 0, outputs(w, gate, *v))?;
        let (segs, segstep) = run.mul(w, gate, *v, w.y, true)?;
        run.act(Act { g: w.y, u: rows, to: outputs(w, proj, *v), gs: gate.stride as i32, us: step as i32, kind: 0, chunks: (p.ple / 32) as i32, segs, segstep, usegs: 1, pad: 0 }, *v)?;
        let s = run.mul(w, proj, *v, w.y, true)?;
        resid(run, w, p, *v, Some((proj, s, 0, l.ple_norm)), l.scale, next, c_next(*v))
    } else {
        resid(run, w, p, *v, Some((&l.down, s, 0, l.post_ffn)), l.scale, next, c_next(*v))
    }
}

impl Engine {
    pub fn new(gpu: Gpu, g: &Gguf, ctx: usize, draft: Option<&Gguf>) -> Result<Self> {
        let model = Model::load(&gpu, g, None)?;
        let p = &model.p;
        ensure!(ctx >= 16 && ctx <= p.train_ctx.max(16), "El contexto debe estar entre 16 y {}", p.train_ctx);
        let embd = g.tensor("token_embd.weight")?.clone();
        ensure!(embd.width() == p.embd, "token_embd de tamaño inesperado");
        let head = Fused::one(&gpu, g, if g.tensors.contains_key("output.weight") { "output.weight" } else { "token_embd.weight" })?;
        ensure!(head.width == p.embd && head.parts[0].0.mat.rows as usize == p.vocab, "Salida de tamaño inesperado");
        let ple = if p.ple > 0 {
            let e = g.tensor("per_layer_token_embd.weight")?.clone();
            ensure!(e.width() == p.ple * model.layers.len() && e.rows() == p.vocab, "per_layer_token_embd de tamaño inesperado");
            Some(Ple { embd: e, proj: Fused::one(&gpu, g, "per_layer_model_proj.weight")?, norm: gpu.store(&g.tensor("per_layer_proj_norm.weight")?.floats()?)?, dim: p.ple })
        } else { None };
        let mut kv = vec![];
        for l in &model.layers[..p.own_layers] {
            let ring = if l.window > 0 { ctx.min(l.window + BATCH) } else { ctx };
            let bytes = ring * l.kvh * l.dim * 2;
            kv.push(Kv { k: gpu.alloc(bytes)?, v: gpu.alloc(bytes)?, ring, bytes: 2 * bytes });
        }
        let draft = match draft {
            None => None,
            Some(d) => {
                let arch = d.text("general.architecture").unwrap_or("");
                ensure!(p.arch == "gemma4" && arch == "gemma4-assistant" && p.own_layers >= 2, "El borrador debe ser un gemma4-assistant y el modelo un Gemma 4 con KV compartida");
                ensure!(d.int("gemma4-assistant.embedding_length_out") == Some(p.embd as i64), "El borrador es de otro modelo");
                // Las últimas KV propias: la de ventana y la de todo el contexto.
                let m = Model::load(&gpu, d, Some([p.own_layers - 2, p.own_layers - 1]))?;
                for l in &m.layers {
                    let t = &model.layers[l.kv];
                    ensure!(t.dim == l.dim && t.kvh == l.kvh && t.window == l.window, "El borrador no puede leer la KV del modelo");
                }
                let pre = ["nextn.pre_projection.weight", "blk.0.nextn.pre_projection.weight", "mtp.pre_projection.weight"].into_iter().find(|n| d.tensors.contains_key(n)).context("Al borrador le falta pre_projection")?;
                let post = ["nextn.post_projection.weight", "mtp.post_projection.weight"].into_iter().find(|n| d.tensors.contains_key(n)).context("Al borrador le falta post_projection")?;
                let (before, after, head) = (Fused::one(&gpu, d, pre)?, Fused::one(&gpu, d, post)?, Fused::one(&gpu, d, "token_embd.weight")?);
                ensure!(before.width == 2 * p.embd && before.stride == m.p.embd && after.width == m.p.embd && after.stride == p.embd && m.p.vocab == p.vocab, "El borrador es de otro modelo");
                Some(Draft { before, after, head, state: gpu.alloc(p.embd * 4)?, logits: gpu.alloc(p.vocab.next_multiple_of(32) * 4)?, model: m })
            }
        };
        // Memoria de trabajo para el lote mayor.
        let all = || model.layers.iter().chain(draft.iter().flat_map(|d| &d.model.layers));
        let fused = || all().flat_map(|l| [&l.qkv, &l.out, &l.gate_up, &l.down].into_iter().chain(l.ple.iter().flat_map(|(a, b)| [a, b])))
            .chain(ple.iter().map(|p| &p.proj)).chain([&head]).chain(draft.iter().flat_map(|d| [&d.before, &d.after]));
        let width = fused().map(|f| f.chunks() * 32).max().unwrap();
        let float = fused().filter(|f| f.needs().1).map(|f| f.chunks() * 32).max().unwrap_or(0).max(p.embd);
        let stride = all().flat_map(|l| [&l.qkv, &l.out, &l.gate_up, &l.down].into_iter().chain(l.ple.iter().flat_map(|(a, b)| [a, b]))).chain(ple.iter().map(|p| &p.proj)).map(|f| f.stride).max().unwrap();
        let heads = all().map(|l| l.heads).max().unwrap();
        let hw = all().map(|l| l.heads * l.dim).max().unwrap();
        let extra = p.ple * model.layers.len();
        let spans = p.vocab.div_ceil(SPAN);
        // El programa hace cada suma y norma con un bloque de 256 hilos, a 16 valores por hilo.
        // El reparto supone al menos un bloque por token y un warp por cabeza y token (esto último lo mira eval).
        let blocks = if p.embd <= 4096 { gpu.together(&(1..=ROWS).map(|n| format!("program_{n}")).collect::<Vec<_>>(), 256)? } else { 0 };
        let blocks = if blocks < ROWS { 0 } else { blocks };
        let w = Work {
            x: gpu.alloc(BATCH * p.embd * 4)?, act: gpu.alloc(BATCH * width)?, side: gpu.alloc(BATCH * width / 4)?, af: gpu.alloc(BATCH * float * 4)?,
            y: gpu.alloc(BATCH * stride * 4)?, h: gpu.alloc(BATCH * hw * 4)?, ple: gpu.alloc(BATCH * extra * 4)?, ple_rows: gpu.alloc(BATCH * extra * 4)?,
            hidden: gpu.alloc(BATCH * p.embd * 4)?, logits: gpu.alloc(ROWS * head.stride * 4)?, best: gpu.alloc(ROWS * spans * 16)?, part: gpu.alloc(blocks * 8 * (512 + 2) * 4)?,
        };
        let (bar, times) = (gpu.alloc(64)?, gpu.alloc(8 * 4096)?);
        let stage = Staging::new(&gpu, BATCH * p.embd.max(extra) * 4, 4)?;
        gpu.sync()?;
        Ok(Self { model, embd, ple, head, kv, w, stage, ctx, pos: 0, draft, last: (0, 0, false), heads, blocks, programs: Default::default(), base: Cell::new(0), bar, times, gpu })
    }
    pub fn kv_bytes(&self) -> usize { self.kv.iter().map(|k| k.bytes).sum() }
    pub fn has_draft(&self) -> bool { self.draft.is_some() }
    /// Vuelve a la posición p. Solo puede deshacer lo último: las capas de ventana guardan lo justo.
    pub fn rewind(&mut self, p: usize) {
        assert!(p <= self.pos && (p == 0 || self.pos - p <= ROWS));
        self.pos = p;
    }

    pub fn rewind_all(&mut self) { self.pos = 0; }

    /// Filas del embedding, escaladas, a la memoria de la GPU.
    fn embed(&mut self, ids: &[u32], to: Ptr) -> Result<()> {
        let (t, e, s) = (&self.embd, self.model.p.embd, self.model.p.emb_scale);
        ensure!(ids.iter().all(|&i| (i as usize) < t.rows()), "Token fuera del vocabulario");
        self.stage.send(&self.gpu, to, ids.len() * e, |v| {
            each_row(v, e, ids, |o, i| {
                quant::decode(t.kind, t.row(i), o)?;
                if s != 1. { o.iter_mut().for_each(|x| *x *= s); }
                Ok(())
            })
        })
    }
    /// Filas propias de cada token para las capas [from, to), de las filas v del lote.
    fn ple_rows(&mut self, ids: &[u32], from: usize, to: usize) -> Result<()> {
        let Some(q) = &self.ple else { return Ok(()) };
        let (d, l) = (q.dim, to - from);
        let (t, s) = (&q.embd, (d as f32).sqrt());
        let (block, size, _) = quant::layout(t.kind)?;
        let whole = d % block != 0;
        self.stage.send(&self.gpu, self.w.ple_rows, ids.len() * l * d, |o| {
            each_row(o, l * d, ids, |o, i| {
                let row = t.row(i);
                if whole {
                    let mut all = vec![0.; t.width()];
                    quant::decode(t.kind, row, &mut all)?;
                    o.copy_from_slice(&all[from * d..to * d]);
                } else { quant::decode(t.kind, &row[from * d / block * size..to * d / block * size], o)?; }
                o.iter_mut().for_each(|x| *x *= s);
                Ok(())
            })
        })
    }
    /// Entrada por capa de las capas [from, to) para las filas v, a partir del embedding de w.x.
    fn ple_graph(&self, run: &mut Run, v: View, from: usize, to: usize, out: Ptr) -> Result<()> {
        let Some(q) = &self.ple else { return Ok(()) };
        let (d, l, e, w) = (q.dim, to - from, self.model.p.embd, &self.w);
        let part = Fused { parts: vec![(q.proj.parts[0].0.slice(from * d, to * d), 0)], at: vec![0], stride: l * d, width: e };
        let at = View { skip: 0, n: v.n };
        quantize(run, w.x + (v.skip * e * 4) as u64, e, at, outputs(w, &part, at))?;
        let (segs, segstep) = run.mul(w, &part, at, w.y, true)?;
        run.ple(PleArgs { proj: w.y, rows: w.ple_rows, norm: q.norm, out, stride: part.stride as i32, p: d as i32, l: l as i32, segs, segstep, eps: self.model.p.eps * e as f32 }, v.n)
    }
    /// Norma final: entrada de la cabeza y estado en f32 para el borrador.
    fn to_head(&self, v: View) -> To {
        let t = outputs(&self.w, &self.head, v);
        To { xf: self.w.hidden + (v.skip * self.model.p.embd * 4) as u64, ..t }
    }
    fn head_graph(&self, run: &mut Run, v: View) -> Result<()> {
        if self.head.needs().1 { quantize(run, self.w.hidden, self.model.p.embd, v, outputs(&self.w, &self.head, v))?; }
        run.mul(&self.w, &self.head, v, self.w.logits - (v.skip * self.head.stride * 4) as u64, false)?;
        Ok(())
    }
    fn argmax_graph(&self, run: &mut Run, logits: Ptr, stride: usize, rows: usize) -> Result<()> {
        run.argmax(Argmax { logits, out: self.w.best, stride: stride as i32, vocab: self.model.p.vocab as i32, span: SPAN as i32, pad: 0 }, rows)
    }

    /// Lee los tokens y deja los logits de los `outputs` últimos (0 a ROWS).
    pub fn eval(&mut self, ids: &[u32], outputs_n: usize) -> Result<()> {
        ensure!(!ids.is_empty() && ids.len() <= BATCH && outputs_n <= ROWS.min(ids.len()), "Lote no válido");
        ensure!(self.pos + ids.len() <= self.ctx, "El texto supera el contexto de {} tokens", self.ctx);
        let (n, count, own, d) = (ids.len(), self.model.layers.len(), self.model.p.own_layers, self.model.p.ple);
        self.embed(ids, self.w.x)?;
        if outputs_n == n && n * self.heads <= self.blocks * 8 {
            // Un solo lanzamiento, que incluye la elección del token más probable.
            self.ple_rows(ids, 0, count)?;
            if self.programs[n].is_none() {
                let mut run = Run::Later { ops: vec![], blocks: self.blocks };
                let v = View { skip: 0, n };
                self.ple_graph(&mut run, v, 0, count, self.w.ple)?;
                self.graph(&mut run, v, 0, v, count, [self.w.ple; 2])?;
                self.argmax_graph(&mut run, self.w.logits, self.head.stride, n)?;
                self.programs[n] = Some(self.assemble(run, n)?);
            }
            self.start(self.programs[n].as_ref().unwrap())?;
            self.last = (0, n, true);
            self.pos += n;
            return Ok(());
        }
        // Las capas que reutilizan KV solo hacen falta para las filas que llegan a la salida.
        let all = View { skip: 0, n };
        let tail = View { skip: n - outputs_n, n: outputs_n };
        let split = own < count && outputs_n < n;
        let first = if split { own } else { count };
        let late = self.w.ple + (n * first * d * 4) as u64;
        if split && outputs_n > 0 && d > 0 {
            self.ple_rows(&ids[tail.skip..], first, count)?;
            self.ple_graph(&mut Run::Now(&self.gpu), tail, first, count, late)?;
        }
        self.ple_rows(ids, 0, first)?;
        let run = &mut Run::Now(&self.gpu);
        self.ple_graph(run, all, 0, first, self.w.ple)?;
        self.graph(run, all, first, tail, if outputs_n == 0 { own } else { count }, [self.w.ple, late - (tail.skip * (count - first) * d * 4) as u64])?;
        self.last = (tail.skip, outputs_n, false);
        self.pos += n;
        Ok(())
    }
    /// Capas [0, end) y cabeza. Desde la capa `first` solo siguen las filas `tail`. `ple`: entradas por capa
    /// de antes y después de `first`. En un programa las posiciones son relativas a la de inicio.
    fn graph(&self, run: &mut Run, mut v: View, first: usize, tail: View, end: usize, ple: [Ptr; 2]) -> Result<()> {
        let (w, m, p, d, count) = (&self.w, &self.model, &self.model.p, self.model.p.ple, self.model.layers.len());
        let p0 = if matches!(run, Run::Now(_)) { self.pos } else { 0 };
        resid(run, w, p, v, None, 1., m.layers[0].attn_norm, outputs(w, &m.layers[0].qkv, v))?;
        for (i, l) in m.layers[..end].iter().enumerate() {
            if i == first { v = tail; }
            let (from, to) = if i < first { (0, first) } else { (first, count) };
            let rows = (d > 0).then(|| (ple[(i >= first) as usize] + ((i - from) * d * 4) as u64, (to - from) * d));
            let kv = &self.kv[l.kv];
            if i + 1 == count {
                layer(run, w, p, l, kv, &mut v, p0, ANY, tail.n, rows, m.out_norm, |v| self.to_head(v))?;
            } else if i + 1 == end {
                layer(run, w, p, l, kv, &mut v, p0, ANY, usize::MAX, rows, 0, |_| NONE)?;
            } else {
                let next = &m.layers[i + 1];
                layer(run, w, p, l, kv, &mut v, p0, ANY, usize::MAX, rows, next.attn_norm, |v| outputs(w, &next.qkv, v))?;
            }
        }
        if end == count { self.head_graph(run, v)?; }
        Ok(())
    }
    fn assemble(&self, run: Run, n: usize) -> Result<Program> {
        let Run::Later { ops, .. } = run else { unreachable!() };
        Ok(Program { ops: self.gpu.store(&ops)?, count: ops.len(), n, names: ops.iter().filter(|o| o.sync != 0).map(|o| {
            let name = ["mul", "resid", "act", "heads", "attn", "join", "ple", "argmax"][o.kind as usize];
            if o.kind == 0 { let m: Mat = unsafe { std::ptr::read(o.body.as_ptr().cast()) }; format!("mul {} {}x{} /{}", o.form, m.rows, m.chunks * 32, o.units / m.groups) } else { name.to_owned() }
        }).collect() })
    }
    fn start(&self, p: &Program) -> Result<()> {
        let (ops, count, p0, base, bar) = (p.ops, p.count as i32, self.pos as i32, self.base.get(), self.bar);
        let times = if self.gpu.tracing() { self.times } else { 0 };
        self.gpu.launch_together(&format!("program_{}", p.n), self.blocks, 256, &[&ops as *const _ as _, &count as *const _ as _, &p0 as *const _ as _, &base as *const _ as _, &bar as *const _ as _, &times as *const _ as _])?;
        self.base.set(base.wrapping_add((p.names.len() * self.blocks) as u32));
        if times != 0 {
            // Ciclos de GPU de cada operación, por tipo.
            let mut t = vec![0i64; p.count];
            self.gpu.download(&mut t, times)?;
            let (mut last, names) = (t[0], p.names[1..].iter());
            for (&t, name) in t[1..].iter().filter(|t| **t != 0).zip(names) {
                self.gpu.note(name, (t - last) as f64);
                last = t;
            }
        }
        Ok(())
    }
    /// El token más probable de cada fila de logits.
    pub fn greedy(&self, rows: usize) -> Result<Vec<Guess>> {
        if !self.last.2 { self.argmax_graph(&mut Run::Now(&self.gpu), self.w.logits, self.head.stride, rows)?; }
        self.best(rows)
    }
    fn best(&self, rows: usize) -> Result<Vec<Guess>> {
        let spans = self.model.p.vocab.div_ceil(SPAN);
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
    /// Logits completos de una fila.
    pub fn logits(&self, row: usize) -> Result<Vec<f32>> {
        let mut v = vec![0.; self.model.p.vocab];
        self.gpu.download(&mut v, self.w.logits + (row * self.head.stride * 4) as u64)?;
        let c = self.model.p.softcap;
        if c > 0. { v.iter_mut().for_each(|x| *x = c * (*x / c).tanh()); }
        Ok(v)
    }

    /// El borrador parte del estado de la fila `row` del último lote.
    pub fn observe(&self, row: usize) -> Result<()> {
        let Some(d) = &self.draft else { return Ok(()) };
        let e = self.model.p.embd;
        let from = self.w.hidden + ((self.last.0 + row) * e * 4) as u64;
        self.gpu.copy(d.state, from, e * 4)
    }
    /// Propuesta para el token que sigue a `id`. `id` ocupará la posición actual, aún sin KV.
    pub fn propose(&mut self, id: u32) -> Result<Guess> {
        ensure!(self.draft.is_some() && self.pos > 0, "No hay borrador");
        self.embed(&[id], self.w.hidden)?;
        if self.heads <= self.blocks * 8 {
            if self.programs[0].is_none() {
                let mut run = Run::Later { ops: vec![], blocks: self.blocks };
                self.draft_graph(&mut run)?;
                self.programs[0] = Some(self.assemble(run, 1)?);
            }
            self.start(self.programs[0].as_ref().unwrap())?;
        } else {
            self.draft_graph(&mut Run::Now(&self.gpu))?;
        }
        Ok(self.best(1)?[0])
    }
    fn draft_graph(&self, run: &mut Run) -> Result<()> {
        let (w, d) = (&self.w, self.draft.as_ref().unwrap());
        let (e, one, p) = (self.model.p.embd, View { skip: 0, n: 1 }, &d.model.p);
        let p0 = if matches!(run, Run::Now(_)) { self.pos } else { 0 };
        // Entrada: embedding y estado, uno tras otro.
        let to = outputs(w, &d.before, one);
        quantize(run, w.hidden, e, one, to)?;
        let half = |p: Ptr, n: usize| if p == 0 { 0 } else { p + (e / 32 * n) as u64 };
        quantize(run, d.state, e, one, To { x: half(to.x, 32), side: half(to.side, 8), xf: half(to.xf, 128) })?;
        let list = &d.model.layers;
        let s = run.mul(w, &d.before, one, w.y, true)?;
        copy(run, w.y, p.embd, s, one, To { x: 0, side: 0, xf: w.x })?;
        resid(run, w, p, one, None, 1., list[0].attn_norm, outputs(w, &list[0].qkv, one))?;
        for (i, l) in list.iter().enumerate() {
            let (mut v, kv) = (one, &self.kv[l.kv]);
            match list.get(i + 1) {
                Some(next) => layer(run, w, p, l, kv, &mut v, p0, p0 as i32 - 1, 1, None, next.attn_norm, |v| outputs(w, &next.qkv, v))?,
                None => layer(run, w, p, l, kv, &mut v, p0, p0 as i32 - 1, 1, None, d.model.out_norm, |_| To { x: w.act, side: w.side, xf: w.af })?,
            }
        }
        let s = run.mul(w, &d.after, one, w.y, true)?;
        copy(run, w.y, e, s, one, To { x: 0, side: 0, xf: d.state })?;
        run.mul(w, &d.head, one, d.logits, false)?;
        self.argmax_graph(run, d.logits, d.head.stride, 1)
    }
}
