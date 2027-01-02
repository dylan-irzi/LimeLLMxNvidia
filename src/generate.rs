//! Bucle de respuesta: lectura por lotes, elección del token y comprobación del borrador.
use crate::{cuda::Gpu, engine::{self, Engine, Guess, ROWS}};
use anyhow::{bail, ensure, Result};
use std::time::Instant;

/// Lo que el bucle necesita de un motor.
pub trait Lm {
    fn gpu(&self) -> &Gpu;
    fn ctx(&self) -> usize;
    fn pos(&self) -> usize;
    /// Tokens por lote al leer.
    fn batch(&self) -> usize;
    fn vocab(&self) -> usize;
    /// Añade tokens y deja los logits de los `outputs` últimos.
    fn eval(&mut self, ids: &[u32], outputs: usize) -> Result<()>;
    fn greedy(&self, rows: usize) -> Result<Vec<Guess>>;
    fn logits(&self, row: usize) -> Result<Vec<f32>>;
    fn rewind(&mut self, p: usize) -> Result<()>;
    fn has_draft(&self) -> bool { false }
    /// Propuestas por lote y confianza mínima con la que compensa comprobarlas (medido en la GTX 1070).
    fn drafting(&self) -> (usize, f32) { (4, 0.3) }
    fn observe(&mut self, _row: usize) -> Result<()> { Ok(()) }
    fn propose(&mut self, _id: u32) -> Result<Guess> { bail!("Sin borrador") }
    fn report(&mut self) -> Option<String> { None }
}
impl Lm for Engine {
    fn gpu(&self) -> &Gpu { &self.gpu }
    fn ctx(&self) -> usize { self.ctx }
    fn pos(&self) -> usize { self.pos }
    fn batch(&self) -> usize { engine::BATCH }
    fn vocab(&self) -> usize { self.model.p.vocab }
    fn eval(&mut self, ids: &[u32], outputs: usize) -> Result<()> { Engine::eval(self, ids, outputs) }
    fn greedy(&self, rows: usize) -> Result<Vec<Guess>> { Engine::greedy(self, rows) }
    fn logits(&self, row: usize) -> Result<Vec<f32>> { Engine::logits(self, row) }
    fn rewind(&mut self, p: usize) -> Result<()> { if p == 0 { self.rewind_all() } else { Engine::rewind(self, p) } Ok(()) }
    fn has_draft(&self) -> bool { Engine::has_draft(self) }
    fn observe(&mut self, row: usize) -> Result<()> { Engine::observe(self, row) }
    fn propose(&mut self, id: u32) -> Result<Guess> { Engine::propose(self, id) }
}

pub struct Sampling { pub temp: f32, pub top_k: usize, pub top_p: f32, pub min_p: f32, pub seed: u64 }
impl Sampling {
    fn random(&mut self) -> f32 { // splitmix64
        self.seed = self.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.seed;
        z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ z >> 31) >> 40) as f32 / (1u64 << 24) as f32
    }
    /// top-k, top-p, min-p y temperatura, en ese orden, como llama.cpp.
    fn pick(&mut self, logits: &[f32]) -> u32 {
        let mut v: Vec<(f32, u32)> = logits.iter().zip(0..).map(|(&l, i)| (l, i)).collect();
        let k = if self.top_k == 0 { v.len() } else { self.top_k.min(v.len()) };
        if k < v.len() { v.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0)); v.truncate(k); }
        v.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let top = v[0].0;
        let total: f32 = v.iter().map(|x| (x.0 - top).exp()).sum();
        let (mut keep, mut sum) = (0, 0.);
        for x in &v {
            let p = (x.0 - top).exp();
            if keep > 0 && (sum >= self.top_p || p < self.min_p) { break; }
            sum += p / total;
            keep += 1;
        }
        v.truncate(keep);
        let w: Vec<f32> = v.iter().map(|x| ((x.0 - top) / self.temp).exp()).collect();
        let mut r = self.random() * w.iter().sum::<f32>();
        for (x, w) in v.iter().zip(&w) { r -= w; if r < 0. { return x.1; } }
        v[0].1
    }
}

#[derive(Default)]
pub struct Stats { pub read: usize, pub wrote: usize, pub first_s: f64, pub write_s: f64, pub proposed: usize, pub accepted: usize, pub stop: &'static str }

pub struct Generator { pub engine: Box<dyn Lm>, pub batch: usize, sampling: Sampling, spec: usize }
impl Generator {
    /// `spec`: máximo de tokens que propone el borrador por lote.
    pub fn new(engine: Box<dyn Lm>, sampling: Sampling, spec: usize) -> Self { Self { batch: engine.batch(), engine, sampling, spec: spec.min(ROWS - 1) } }
    pub fn read(&mut self, ids: &[u32]) -> Result<()> {
        self.engine.rewind(0)?;
        ensure!(ids.len() < self.engine.ctx(), "La petición tiene {} tokens y el contexto es de {}", ids.len(), self.engine.ctx());
        let last = ids.len().div_ceil(self.batch);
        for (i, c) in ids.chunks(self.batch).enumerate() { self.engine.eval(c, (i + 1 == last) as usize)?; }
        Ok(())
    }
    fn choose(&mut self, rows: usize, expect: &[u32]) -> Result<Vec<u32>> {
        let mut v = vec![];
        let best = if self.sampling.temp <= 0. { self.engine.greedy(rows)? } else { vec![] };
        for r in 0..rows {
            v.push(match best.get(r) { Some(b) => b.id, None => { let l = self.engine.logits(r)?; self.sampling.pick(&l) } });
            if expect.get(r).is_some_and(|e| *e != v[r]) { break; }
        }
        Ok(v)
    }
    pub fn run(&mut self, ids: &[u32], max_new: usize, ends: impl Fn(u32) -> bool, mut emit: impl FnMut(u32) -> Result<()>) -> Result<Stats> {
        let mut s = Stats { read: ids.len(), stop: "limit", ..Default::default() };
        if max_new == 0 { return Ok(s); }
        let start = Instant::now();
        self.read(ids)?;
        let mut id = self.choose(1, &[])?[0];
        self.engine.observe(0)?;
        s.first_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let (draft, mut depth) = (self.engine.has_draft() && self.spec > 0, self.spec as f32);
        let least = self.engine.drafting().1;
        let mut queue = vec![id];
        'all: loop {
            for &t in &queue {
                if ends(t) { s.stop = "end"; break 'all; }
                emit(t)?;
                s.wrote += 1;
                if s.wrote == max_new { break 'all; }
            }
            id = *queue.last().unwrap();
            let room = (self.engine.ctx() - self.engine.pos()).min(max_new - s.wrote);
            if self.engine.pos() >= self.engine.ctx() { s.stop = "context"; break; }
            // El borrador propone mientras esté seguro; todo se comprueba en un solo lote.
            let mut batch = vec![id];
            if draft {
                let (mut sure, limit) = (1., (depth.round() as usize).clamp(1, self.spec).min(room.saturating_sub(1)));
                while batch.len() <= limit {
                    let g = self.engine.propose(*batch.last().unwrap())?;
                    sure *= g.p;
                    if sure < least { break; }
                    batch.push(g.id);
                }
            }
            let at = self.engine.pos();
            self.engine.eval(&batch, batch.len())?;
            queue = self.choose(batch.len(), &batch[1..])?;
            let good = queue.len() - 1;
            s.proposed += batch.len() - 1;
            s.accepted += good;
            if batch.len() > 1 { depth = (depth + if good + 1 == batch.len() { 1. } else { -0.5 }).clamp(1., self.spec as f32); }
            self.engine.rewind(at + queue.len())?;
            self.engine.observe(good)?;
        }
        s.write_s = start.elapsed().as_secs_f64();
        Ok(s)
    }
}
