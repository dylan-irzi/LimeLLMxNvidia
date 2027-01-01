//! Compara cada kernel con un cálculo directo en CPU (f64). Detecta errores de un driver o una GPU concretos.
use crate::{cuda::{Gpu, Ptr}, engine::{attn_rows, Act, Attn, Heads, Mul, Resid, To, MM_GROUPS}, gguf::Tensor, launch, pack, quant};
use anyhow::{ensure, Result};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); self.0 >> 33 }
    fn float(&mut self) -> f32 { (self.next() % 20001) as f32 / 10000. - 1. }
    fn floats(&mut self, n: usize) -> Vec<f32> { (0..n).map(|_| self.float()).collect() }
}
fn error(a: &[f32], b: &[f64]) -> f64 {
    let top = b.iter().fold(1e-9, |m, x| f64::max(m, x.abs()));
    a.iter().zip(b).map(|(x, y)| if x.is_finite() { (*x as f64 - y).abs() / top } else { f64::INFINITY }).fold(0., f64::max)
}
fn get(g: &Gpu, p: Ptr, n: usize) -> Result<Vec<f32>> { let mut v = vec![0.; n]; g.download(&mut v, p)?; Ok(v) }

/// Bloques aleatorios válidos de cada formato: cualquier patrón de bits salvo en las escalas f16.
fn tensor(r: &mut Rng, kind: u32, width: usize, rows: usize) -> Result<Tensor> {
    let (n, size, _) = quant::layout(kind)?;
    let mut d: Vec<u8> = (0..width / n * rows * size).map(|_| r.next() as u8).collect();
    let half: &[usize] = match kind { 1 | 2 | 8 => &[0], 12 | 13 => &[0, 2], 14 => &[208], 11 => &[108], 10 => &[80, 82], _ => &[] };
    for b in d.chunks_exact_mut(size) { for &at in half { b[at..at + 2].copy_from_slice(&half::f16::from_f32(r.float() * 0.01 + 0.011).to_le_bytes()); } }
    Ok(Tensor { name: "prueba", dims: vec![width, rows], kind, data: Box::leak(d.into_boxed_slice()) })
}

pub fn run(g: &Gpu) -> Result<()> {
    let r = &mut Rng(42);
    let mut bad = 0;
    let mut report = |name: &str, e: f64, limit: f64| { let ok = e <= limit; bad += !ok as usize; println!("{} {name:<26} error {e:.1e}", if ok { "bien " } else { "MAL  " }); };
    // Matrices.
    for (kind, tag) in [(2, "q4"), (12, "q4k"), (13, "q5k"), (14, "q6k"), (8, "q8"), (1, "f16"), (11, "q8"), (10, "q8")] {
        let (w, rows, n) = (768, 300, 77);
        let t = tensor(r, kind, w, rows)?;
        let m = pack::upload(g, &[&t])?.mat;
        let (x, c, f) = (r.floats(w * n), w / 32, t.floats()?);
        let gx = g.store(&x)?;
        let (act, side, af, out) = (g.alloc(w * n)?, g.alloc(w * n / 4)?, g.alloc(w * n * 4)?, g.alloc(320 * n * 4)?);
        let (ni, stride) = (n as i32, 320i32);
        let a = Act { g: gx, u: 0, to: To { x: act, side, xf: af }, gs: w as i32, us: 0, kind: 2, chunks: c as i32, segs: 1, segstep: 0, usegs: 1, pad: 0 };
        launch!(g, "act", ((n * c).div_ceil(128), 1), 256, a, ni)?;
        let mv = Mul { m, x: act, side, xf: af, out, stride, segs: 1, segstep: 0, pad: 0 };
        // La referencia usa las mismas entradas cuantizadas que el kernel.
        let (mut q, mut s) = (vec![0i8; w * n], vec![0f32; 2 * c * n]);
        g.download(&mut q, act)?;
        g.download(&mut s, side)?;
        let y: Vec<f64> = (0..w * n).map(|i| if tag == "f16" { x[i] as f64 } else { q[i] as f64 * s[i / 32 * 2] as f64 }).collect();
        if kind == 2 { report("cuantizar entrada", error(&x, &y), 0.0045); }
        let want: Vec<f64> = (0..n * rows).map(|i| (0..w).map(|j| f[i % rows * w + j] as f64 * y[i / rows * w + j]).sum()).collect();
        // Los formatos recuantizados a Q8_0 pierden algo.
        let limit = if kind == 11 || kind == 10 { 0.02 } else { 2e-5 };
        let g_ = m.groups as usize;
        let check = |n: usize| -> Result<f64> { let v = get(g, out, 320 * n)?; Ok(error(&(0..n * rows).map(|i| v[i / rows * 320 + i % rows]).collect::<Vec<_>>(), &want[..n * rows])) };
        let mut e = 0f64;
        for k in 1..=8 { launch!(g, &format!("mv_{tag}_{k}"), (g_, 1), 256, mv)?; e = e.max(check(k)?); }
        let name = quant::layout(kind)?.2;
        report(&format!("mv {name}"), e, limit);
        let grid = (g_.div_ceil(4), n.div_ceil(64));
        if tag == "f16" { launch!(g, "mm_f16", grid, 256, m, af, out, stride, ni)?; } else { launch!(g, &format!("mm_{tag}"), (g_.div_ceil(MM_GROUPS), grid.1), 256, m, act, side, out, stride, ni)?; }
        report(&format!("mm {name}"), check(n)?, limit);
    }
    // Giro, normas y atención, con KV en anillo y ventana.
    for (dim, heads, kvh) in [(64, 8, 2), (128, 16, 4), (256, 8, 1), (512, 8, 1), (256, 4, 1)] {
        for (n, window) in [(1, 0), (3, 100), (40, 0), (200, 100)] {
            let (past, per) = (230usize, heads / kvh);
            let total = past + n;
            let ring = if window > 0 { window + n } else { total };
            let (qw, kw) = (heads * dim, kvh * dim);
            let stride = qw + 2 * kw;
            let (y, qn, kn) = (r.floats(stride * total), r.floats(dim), r.floats(dim));
            let freq: Vec<f32> = (0..dim / 2).map(|j| 10000f32.powf(-2. * j as f32 / dim as f32)).collect();
            let (kk, vv, gy, out) = (g.alloc(ring * kw * 2)?, g.alloc(ring * kw * 2)?, g.store(&y)?, g.alloc(n * qw * 4)?);
            let (gq, gk, gf) = (g.store(&qn)?, g.store(&kn)?, g.store(&freq)?);
            for (from, m) in [(0, past), (past, n)] {
                // En tandas que no pisen el anillo.
                for at in (from..from + m).step_by(n.max(50).min(ring)) {
                    let m = (from + m - at).min(n.max(50).min(ring));
                    let q = gy + (at * stride * 4) as u64;
                    let a = Heads { q, k: q + qw as u64 * 4, v: q + (qw + kw) as u64 * 4, qnorm: gq, knorm: gk, freq: gf, qb: 0, kb: 0, vb: 0, kk, vv, qs: stride as i32, ks: stride as i32, vs: stride as i32,
                        heads: heads as i32, kv: kvh as i32, dim: dim as i32, n: m as i32, p0: at as i32, ring: ring as i32, vnorm: 1, pairs: (dim == 128) as i32, segs: 1, segstep: 0, eps: 1e-6 };
                    launch!(g, "heads", ((m * (heads + 2 * kvh)).div_ceil(4), 1), 128, a)?;
                }
            }
            let scale = 6f32;
            let a = Attn { q: gy + (past * stride * 4) as u64, out, k: kk, v: vv, part: 0, to: To { x: 0, side: 0, xf: 0 }, qs: stride as i32, os: qw as i32, heads: heads as i32, kv: kvh as i32, n: n as i32, p0: past as i32, ring: ring as i32, window: window as i32, cap: i32::MAX, scale };
            let head = |at: usize, norm: Option<&[f32]>, rot: Option<usize>| -> Vec<f64> {
                let v = &y[at..at + dim];
                let k = 1. / (v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / dim as f64 + 1e-6).sqrt();
                let mut v: Vec<f64> = v.iter().enumerate().map(|(i, x)| *x as f64 * k * norm.map_or(1., |w| w[i] as f64)).collect();
                if let Some(p) = rot { for j in 0..dim / 2 {
                    let (a, b) = if dim == 128 { (2 * j, 2 * j + 1) } else { (j, j + dim / 2) };
                    let (s, c) = (p as f64 * freq[j] as f64).sin_cos();
                    (v[a], v[b]) = (v[a] * c - v[b] * s, v[a] * s + v[b] * c);
                } }
                v
            };
            let keys: Vec<Vec<f64>> = (0..total * kvh).map(|i| head(i / kvh * stride + qw + i % kvh * dim, Some(&kn), Some(i / kvh))).collect();
            let vals: Vec<Vec<f64>> = (0..total * kvh).map(|i| head(i / kvh * stride + qw + kw + i % kvh * dim, None, None)).collect();
            let mut want = vec![];
            for i in 0..n * heads {
                let (p, h) = (past + i / heads, i % heads);
                let q = head(p * stride + h * dim, Some(&qn), Some(p));
                let from = if window > 0 { (p + 1).saturating_sub(window) } else { 0 };
                let s: Vec<f64> = (from..=p).map(|k| q.iter().zip(&keys[k * kvh + h / per]).map(|(a, b)| a * b).sum::<f64>() * scale as f64 / dim as f64 * 1.).collect();
                want.push((from, h / per, s));
            }
            // scale se aplica a q en el kernel: aquí se divide por dim para que el softmax no sature.
            let a = Attn { scale: scale / dim as f32, ..a };
            let want: Vec<f64> = want.into_iter().flat_map(|(from, kh, s)| {
                let top = s.iter().cloned().fold(f64::MIN, f64::max);
                let z: f64 = s.iter().map(|x| (x - top).exp()).sum();
                let mut o = vec![0.; dim];
                for (i, x) in s.iter().enumerate() { let p = (x - top).exp() / z; for (o, v) in o.iter_mut().zip(&vals[(from + i) * kvh + kh]) { *o += p * v; } }
                o
            }).collect();
            let rows = n * per;
            let (few, many) = attn_rows(dim);
            launch!(g, &format!("attn_few_{dim}"), (rows.div_ceil(few), kvh), 256, a)?;
            report(&format!("attn_few {dim}x{heads}/{kvh} n={n} w={window}"), error(&get(g, out, n * qw)?, &want), 2e-3);
            launch!(g, &format!("attn_many_{dim}"), (rows.div_ceil(many), kvh), 256, a)?;
            report(&format!("attn_many {dim}x{heads}/{kvh} n={n} w={window}"), error(&get(g, out, n * qw)?, &want), 2e-3);
        }
    }
    // Suma con normas y activaciones.
    for e in [256usize, 1536, 4096] {
        let n = 5;
        let (x, y, pw, nw) = (r.floats(e * n), r.floats(e * n), r.floats(e), r.floats(e));
        let (gx, gy, gp, gn, out) = (g.store(&x)?, g.store(&y)?, g.store(&pw)?, g.store(&nw)?, g.alloc(e * n * 4)?);
        let a = Resid { x: gx, y: gy, bias: 0, post: gp, norm: gn, to: To { x: 0, side: 0, xf: out }, ystride: e as i32, embd: e as i32, chunks: (e / 32) as i32, segs: 1, segstep: 0, scale: 0.7, eps: 1e-6, pad: 0 };
        launch!(g, "resid", (n, 1), (e / 16).next_multiple_of(32), a)?;
        let rms = |v: &[f64]| 1. / (v.iter().map(|x| x * x).sum::<f64>() / e as f64 + 1e-6).sqrt();
        let (mut wx, mut wz) = (vec![], vec![]);
        for t in 0..n {
            let yy: Vec<f64> = y[t * e..][..e].iter().map(|v| *v as f64).collect();
            let k = rms(&yy);
            let v: Vec<f64> = (0..e).map(|i| (x[t * e + i] as f64 + yy[i] * k * pw[i] as f64) * 0.7f32 as f64).collect();
            let k = rms(&v);
            wz.extend(v.iter().zip(&nw).map(|(a, b)| a * k * *b as f64));
            wx.extend(v);
        }
        report(&format!("resid {e}"), error(&get(g, gx, e * n)?, &wx).max(error(&get(g, out, e * n)?, &wz)), 1e-5);
    }
    for kind in 0..2i32 {
        let (w, n) = (1024usize, 3);
        let (x, u): (Vec<f32>, _) = (r.floats(w * n).iter().map(|v| v * 6.).collect(), r.floats(w * n));
        let (gx, gu, out, ni) = (g.store(&x)?, g.store(&u)?, g.alloc(w * n * 4)?, n as i32);
        let a = Act { g: gx, u: gu, to: To { x: 0, side: 0, xf: out }, gs: w as i32, us: w as i32, kind, chunks: (w / 32) as i32, segs: 1, segstep: 0, usegs: 1, pad: 0 };
        launch!(g, "act", ((w * n / 32).div_ceil(128), 1), 256, a, ni)?;
        let want: Vec<f64> = x.iter().zip(&u).map(|(a, u)| { let a = *a as f64; *u as f64 * if kind == 0 { 0.5 * a * (1. + (0.7978845608028654 * a * (1. + 0.044715 * a * a)).tanh()) } else { a / (1. + (-a).exp()) } }).collect();
        report(["GELU", "SiLU"][kind as usize], error(&get(g, out, w * n)?, &want), 1e-5);
    }
    // Paso a int8 con parte del warp sin trabajo: Pascal exige que aun así intercambien datos todos los carriles.
    for w in [32usize, 96, 160, 480] {
        let x = r.floats(w);
        let (gx, act, side) = (g.store(&x)?, g.alloc(w)?, g.alloc(w / 4)?);
        let a = Act { g: gx, u: 0, to: To { x: act, side, xf: 0 }, gs: w as i32, us: 0, kind: 2, chunks: (w / 32) as i32, segs: 1, segstep: 0, usegs: 1, pad: 0 };
        launch!(g, "act", (1, 1), 256, a, 1i32)?;
        let (mut q, mut d) = (vec![0i8; w], vec![0f32; w / 16]);
        g.download(&mut q, act)?;
        g.download(&mut d, side)?;
        // Peor desvío en pasos de cuantización (como mucho medio) y suma guardada con cada escala.
        let step = (0..w).map(|i| (q[i] as f32 * d[i / 32 * 2] - x[i]).abs() / d[i / 32 * 2]).fold(0f32, |a, b| if b.is_nan() { 9. } else { a.max(b) });
        let sums = q.chunks(32).zip(d.chunks(2)).all(|(q, d)| (q.iter().map(|&v| v as i32).sum::<i32>() as f32 * d[0] - d[1]).abs() < 1e-3);
        report(&format!("int8 de {w}"), if sums { (step as f64 - 0.5).max(0.) } else { 9. }, 1e-3);
    }
    ensure!(bad == 0, "{bad} pruebas han fallado");
    println!("Todos los kernels dan el resultado esperado en {}", g.name);
    Ok(())
}

/// Velocidad de las matrices y la atención con las formas de Gemma 4 E2B: dice qué falta por exprimir en cada GPU.
pub fn speed(g: &Gpu) -> Result<()> {
    let r = &mut Rng(1);
    let n = 512usize;
    let time = |f: &dyn Fn() -> Result<()>| -> Result<f64> {
        for _ in 0..20 { f()?; }
        g.sync()?;
        let (t, mut c) = (std::time::Instant::now(), 0);
        while t.elapsed().as_secs_f64() < 0.25 { for _ in 0..20 { f()?; } g.sync()?; c += 20; }
        Ok(t.elapsed().as_secs_f64() / c as f64)
    };
    let (act, side, out) = (g.alloc(n * 8192)?, g.alloc(n * 2048)?, g.alloc(n * 24576 * 4)?);
    g.upload(act, &(0..n * 2048).map(|_| r.next() as u32).collect::<Vec<_>>())?;
    for (kind, name) in [(2u32, "Q4_0"), (12, "Q4_K"), (14, "Q6_K"), (8, "Q8_0")] {
        for (w, rows) in [(1536usize, 2560usize), (1536, 12288), (6144, 1536), (2048, 1536)] {
            if kind != 2 && rows != 12288 { continue; }
            let t = tensor(r, kind, w, rows)?;
            let m = pack::upload(g, &[&t])?;
            let (mat, tag, groups, stride, ni) = (m.mat, m.form.tag(), m.mat.groups as usize, rows as i32, n as i32);
            let a = time(&|| launch!(g, &format!("mm_{tag}"), (groups.div_ceil(MM_GROUPS), n.div_ceil(64)), 256, mat, act, side, out, stride, ni))?;
            let mv = Mul { m: mat, x: act, side, xf: 0, out, stride, segs: 1, segstep: 0, pad: 0 };
            let b = time(&|| launch!(g, &format!("mv_{tag}_1"), (groups, 1), 256, mv))?;
            println!("{name} {rows:>5}x{w}: lote {:>5.2} T mult/s ({:.0} us), vector {:>4.0} GB/s ({:.1} us)", (w * rows * n) as f64 / a / 1e12, a * 1e6, pack::bytes(&t) as f64 / b / 1e9, b * 1e6);
        }
    }
    for (dim, past, window) in [(256usize, 1500usize, 512usize), (512, 1500, 0)] {
        let (heads, ring) = (8usize, if window > 0 { 1024 } else { 2048 });
        let q = g.store(&r.floats(heads * dim * n))?;
        let kv: Vec<u16> = (0..ring * dim).map(|_| half::f16::from_f32(r.float()).to_bits()).collect();
        let (k, v) = (g.store(&kv)?, g.store(&kv)?);
        let stride = (heads * dim) as i32;
        let mut a = Attn { q, out, k, v, part: 0, to: To { x: 0, side: 0, xf: 0 }, qs: stride, os: stride, heads: heads as i32, kv: 1, n: n as i32, p0: past as i32, ring: ring as i32, window: window as i32, cap: i32::MAX, scale: 0.05 };
        let many = attn_rows(dim).1;
        let t = time(&|| launch!(g, &format!("attn_many_{dim}"), ((n * heads).div_ceil(many), 1), 256, a))?;
        a.n = 1;
        let u = time(&|| launch!(g, &format!("attn_few_{dim}"), (heads.div_ceil(2), 1), 256, a))?;
        println!("atención {dim}, {past} posiciones, ventana {window}: lote {:.0} us, una {:.1} us", t * 1e6, u * 1e6);
    }
    Ok(())
}
