//! Pesos del GGUF al formato que leen los kernels (ver kernels.cu). Q4_0, Q4_K, Q5_K, Q6_K, Q8_0 y F16
//! se copian sin pérdida. El resto se recuantiza a Q8_0 al cargar.
use crate::{cuda::{Gpu, Ptr}, gguf::Tensor, quant};
use anyhow::{ensure, Result};
use half::f16;
use rayon::prelude::*;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Form { Q4, Q4K, Q5K, Q6K, Q8, F16 }
impl Form {
    pub fn of(kind: u32) -> Self {
        match kind {
            0 | 1 | 30 => Self::F16,
            2 => Self::Q4,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            _ => Self::Q8,
        }
    }
    pub fn tag(self) -> &'static str {
        match self { Self::Q4 => "q4", Self::Q4K => "q4k", Self::Q5K => "q5k", Self::Q6K => "q6k", Self::Q8 => "q8", Self::F16 => "f16" }
    }
    /// Bytes por trozo de 32 filas x 32 columnas de a, b y e, y por superbloque de d.
    fn sizes(self) -> [usize; 4] {
        match self {
            Self::Q4 => [512, 64, 0, 0],
            Self::Q4K => [512, 64, 0, 128],
            Self::Q5K => [512, 64, 128, 128],
            Self::Q6K => [512, 64, 256, 64],
            Self::Q8 => [1024, 64, 0, 0],
            Self::F16 => [2048, 0, 0, 0],
        }
    }
}

/// Igual que `struct Mat` en kernels.cu.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Mat { a: Ptr, b: Ptr, d: Ptr, e: Ptr, pub groups: i32, pub chunks: i32, pub rows: i32, pad: i32 }

#[derive(Clone, Copy, Debug)]
pub struct Matrix { pub mat: Mat, pub form: Form }
impl Matrix {
    /// Solo las filas [from, to). from debe ser múltiplo de 32.
    pub fn slice(&self, from: usize, to: usize) -> Self {
        assert!(from % 32 == 0 && to <= self.mat.rows as usize);
        let (g, c) = ((from / 32) as u64, self.mat.chunks as u64);
        let [a, b, e, d] = self.form.sizes().map(|v| v as u64);
        let mut m = self.mat;
        m.a += g * c * a;
        m.b += g * c * b;
        m.e += g * c * e;
        m.d += g * c.div_ceil(8) * d;
        m.rows = (to - from) as i32;
        m.groups = (to - from).div_ceil(32) as i32;
        Self { mat: m, form: self.form }
    }
}

/// Bytes de GPU que ocupará un tensor.
pub fn bytes(t: &Tensor) -> usize {
    let (c, g) = (t.width().div_ceil(32), t.rows().div_ceil(32));
    let [a, b, e, d] = Form::of(t.kind).sizes();
    g * (c * (a + b + e) + c.div_ceil(8) * d)
}

/// Junta las filas de varios tensores del mismo ancho y formato en una matriz.
pub fn upload(gpu: &Gpu, list: &[&Tensor]) -> Result<Matrix> {
    let (width, form) = (list[0].width(), Form::of(list[0].kind));
    ensure!(list.iter().all(|t| t.width() == width && Form::of(t.kind) == form), "Matrices incompatibles");
    let rows: Vec<(u32, &[u8])> = list.iter().flat_map(|t| (0..t.rows()).map(|i| (t.kind, t.row(i)))).collect();
    let (chunks, groups) = (width.div_ceil(32), rows.len().div_ceil(32));
    let supers = chunks.div_ceil(8);
    let [sa, sb, se, sd] = form.sizes();
    let total = [groups * chunks * sa, groups * chunks * sb, groups * chunks * se, groups * supers * sd];
    let mut ptr = [0; 4];
    for (p, n) in ptr.iter_mut().zip(total) {
        if n > 0 { *p = gpu.alloc(n)?; }
    }
    // Por tandas, para no duplicar en RAM las matrices grandes.
    let batch = (64 << 20) / (chunks * sa) + 1;
    for first in (0..groups).step_by(batch) {
        let n = batch.min(groups - first);
        let mut v = [vec![0u8; n * chunks * sa], vec![0u8; n * chunks * sb], vec![0u8; n * chunks * se], vec![0u8; n * supers * sd]];
        let [a, b, e, d] = &mut v;
        let part = |v: &mut Vec<u8>, size: usize| -> Vec<&'static mut [u8]> {
            if size == 0 { return (0..n).map(|_| &mut [][..]).collect(); }
            // Cada grupo escribe solo en su parte; v vive hasta después del bucle paralelo.
            v.chunks_exact_mut(size).map(|c| unsafe { std::slice::from_raw_parts_mut(c.as_mut_ptr(), c.len()) }).collect()
        };
        let (pa, pb, pe, pd) = (part(a, chunks * sa), part(b, chunks * sb), part(e, chunks * se), part(d, supers * sd));
        pa.into_par_iter().zip(pb).zip(pe).zip(pd).enumerate().try_for_each(|(g, (((a, b), e), d))| {
            for lane in 0..32 {
                if let Some(&(kind, row)) = rows.get((first + g) * 32 + lane) {
                    pack_row(form, kind, row, width, lane, a, b, e, d)?;
                }
            }
            anyhow::Ok(())
        })?;
        for (i, (v, size)) in v.iter().zip([chunks * sa, chunks * sb, chunks * se, supers * sd]).enumerate() {
            if size > 0 { gpu.upload(ptr[i] + (first * size) as u64, v)?; }
        }
    }
    let mat = Mat { a: ptr[0], b: ptr[1], e: ptr[2], d: ptr[3], groups: groups as i32, chunks: chunks as i32, rows: rows.len() as i32, pad: 0 };
    Ok(Matrix { mat, form })
}

#[allow(clippy::too_many_arguments)]
fn pack_row(form: Form, kind: u32, row: &[u8], width: usize, lane: usize, a: &mut [u8], b: &mut [u8], e: &mut [u8], d: &mut [u8]) -> Result<()> {
    let at = |c: usize| (c * 32 + lane) * 16;
    let put16 = |v: &mut [u8], i: usize, x: u16| v[i * 2..i * 2 + 2].copy_from_slice(&x.to_le_bytes());
    match form {
        Form::Q4 => for (c, s) in row.chunks_exact(18).enumerate() {
            b[(c * 32 + lane) * 2..][..2].copy_from_slice(&s[..2]);
            for (o, i) in a[at(c)..][..16].iter_mut().zip(&s[2..]) { *o = i ^ 0x88; }
        },
        Form::Q4K | Form::Q5K => {
            let five = form == Form::Q5K;
            for (k, s) in row.chunks_exact(if five { 176 } else { 144 }).enumerate() {
                d[(k * 32 + lane) * 4..][..4].copy_from_slice(&s[..4]);
                let (scale, min) = quant::scales6(&s[4..16]);
                let (hi, q) = if five { s[16..].split_at(32) } else { s[16..].split_at(0) };
                for i in 0..8 {
                    let c = k * 8 + i;
                    put16(b, c * 32 + lane, scale[i] as u16 | (min[i] as u16) << 6);
                    let src = &q[i / 2 * 32..][..32];
                    let nib = |j: usize| src[j] >> (i % 2 * 4) & 15;
                    let flip = if five { 0 } else { 0x88 };
                    for (j, o) in a[at(c)..][..16].iter_mut().enumerate() { *o = (nib(j) | nib(j + 16) << 4) ^ flip; }
                    if five {
                        let mut w = 0u32;
                        for j in 0..32 { w |= ((hi[j] >> i & 1 ^ 1) as u32) << (8 * (j % 4) + j / 4); }
                        e[(c * 32 + lane) * 4..][..4].copy_from_slice(&w.to_le_bytes());
                    }
                }
            }
        }
        Form::Q6K => for (k, s) in row.chunks_exact(210).enumerate() {
            d[(k * 32 + lane) * 2..][..2].copy_from_slice(&s[208..210]);
            for i in 0..8 {
                let c = k * 8 + i;
                b[(c * 32 + lane) * 2..][..2].copy_from_slice(&s[192 + 2 * i..][..2]);
                let q = |j: usize| quant::six(s, i * 32 + j);
                for (j, o) in a[at(c)..][..16].iter_mut().enumerate() { *o = q(j) & 15 | (q(j + 16) & 15) << 4; }
                let mut w = 0u64;
                for j in 0..32 { w |= ((q(j) >> 4 ^ 2) as u64) << (j / 16 * 32 + 8 * (j % 4) + j % 16 / 4 * 2); }
                e[(c * 32 + lane) * 8..][..8].copy_from_slice(&w.to_le_bytes());
            }
        },
        Form::Q8 => {
            let mut own = vec![];
            let row = if kind == 8 { row } else { own = requantize(kind, row, width)?; &own };
            for (c, s) in row.chunks_exact(34).enumerate() {
                b[(c * 32 + lane) * 2..][..2].copy_from_slice(&s[..2]);
                for h in 0..2 { a[((c * 2 + h) * 32 + lane) * 16..][..16].copy_from_slice(&s[2 + 16 * h..][..16]); }
            }
            drop(own);
        }
        Form::F16 => {
            let mut v = vec![0f32; width];
            if kind != 1 { quant::decode(kind, row, &mut v)?; }
            for j in 0..width {
                let to = ((j / 8) * 32 + lane) * 16 + j % 8 * 2;
                if kind == 1 { a[to..to + 2].copy_from_slice(&row[j * 2..][..2]); }
                else { a[to..to + 2].copy_from_slice(&f16::from_f32(v[j]).to_le_bytes()); }
            }
        }
    }
    Ok(())
}

fn requantize(kind: u32, row: &[u8], width: usize) -> Result<Vec<u8>> {
    ensure!(width % 32 == 0, "Ancho {width} no divisible por 32");
    let mut v = vec![0f32; width];
    quant::decode(kind, row, &mut v)?;
    let mut out = Vec::with_capacity(width / 32 * 34);
    for x in v.chunks_exact(32) {
        let top = x.iter().fold(0f32, |a, b| a.max(b.abs()));
        let d = f16::from_f32(top / 127.);
        let inv = if d.to_f32() > 0. { 1. / d.to_f32() } else { 0. };
        out.extend(d.to_le_bytes());
        out.extend(x.iter().map(|f| (f * inv).round().clamp(-127., 127.) as i8 as u8));
    }
    Ok(out)
}
