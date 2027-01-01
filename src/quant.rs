//! Descompresión de los tipos de tensor de ggml a f32. Comprobada contra ggml (tools/check_formats.py).
use crate::tables::*;
use anyhow::{bail, ensure, Result};
use half::{bf16, f16};

/// Elementos por bloque, bytes por bloque y nombre.
pub fn layout(kind: u32) -> Result<(usize, usize, &'static str)> {
    Ok(match kind {
        0 => (1, 4, "F32"),
        1 => (1, 2, "F16"),
        2 => (32, 18, "Q4_0"),
        3 => (32, 20, "Q4_1"),
        6 => (32, 22, "Q5_0"),
        7 => (32, 24, "Q5_1"),
        8 => (32, 34, "Q8_0"),
        10 => (256, 84, "Q2_K"),
        11 => (256, 110, "Q3_K"),
        12 => (256, 144, "Q4_K"),
        13 => (256, 176, "Q5_K"),
        14 => (256, 210, "Q6_K"),
        16 => (256, 66, "IQ2_XXS"),
        17 => (256, 74, "IQ2_XS"),
        18 => (256, 98, "IQ3_XXS"),
        19 => (256, 50, "IQ1_S"),
        20 => (32, 18, "IQ4_NL"),
        21 => (256, 110, "IQ3_S"),
        22 => (256, 82, "IQ2_S"),
        23 => (256, 136, "IQ4_XS"),
        24 => (1, 1, "I8"),
        25 => (1, 2, "I16"),
        26 => (1, 4, "I32"),
        27 => (1, 8, "I64"),
        28 => (1, 8, "F64"),
        29 => (256, 56, "IQ1_M"),
        30 => (1, 2, "BF16"),
        34 => (256, 54, "TQ1_0"),
        35 => (256, 66, "TQ2_0"),
        39 => (32, 17, "MXFP4"),
        40 => (64, 36, "NVFP4"),
        41 => (128, 18, "Q1_0"),
        42 => (64, 18, "Q2_0"),
        43 => (1, 1, "F8_E4M3"),
        143 => (128, 28, "PTQ1_0"),
        _ => bail!("Tipo de tensor {kind} no admitido"),
    })
}

pub fn half_at(b: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([b[at], b[at + 1]]).to_f32()
}
fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}
fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
/// Escalas y mínimos de 6 bits de Q4_K y Q5_K.
pub fn scales6(b: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut s, mut m) = ([0; 8], [0; 8]);
    for i in 0..4 {
        s[i] = b[i] & 63;
        m[i] = b[4 + i] & 63;
        s[i + 4] = (b[8 + i] & 15) | ((b[i] >> 6) << 4);
        m[i + 4] = (b[8 + i] >> 4) | ((b[4 + i] >> 6) << 4);
    }
    (s, m)
}
fn e8m0_half(x: u8) -> f32 {
    f32::from_bits(if x < 2 { 0x0020_0000 << x } else { (x as u32 - 1) << 23 })
}
fn ue4m3_half(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.;
    }
    let (e, m) = ((x >> 3 & 15) as i32, (x & 7) as f32);
    0.5 * if e == 0 { m * 2f32.powi(-9) } else { (1. + m / 8.) * 2f32.powi(e - 7) }
}
fn signed(grid: &[u8], signs: u8, d: f32, y: &mut [f32]) {
    for (j, (v, &g)) in y.iter_mut().zip(grid).enumerate() {
        *v = d * g as f32 * if signs >> j & 1 != 0 { -1. } else { 1. };
    }
}

pub fn decode(kind: u32, data: &[u8], out: &mut [f32]) -> Result<()> {
    let (n, size, name) = layout(kind)?;
    ensure!(out.len() % n == 0 && data.len() == out.len() / n * size, "{name}: tamaño inesperado");
    macro_rules! each {
        ($b:ident, $y:ident, $e:expr) => {
            for ($b, $y) in data.chunks_exact(size).zip(out.chunks_exact_mut(n)) {
                $e
            }
        };
    }
    macro_rules! num {
        ($t:ty) => {
            each!(b, y, y[0] = <$t>::from_le_bytes(b.try_into().unwrap()) as f32)
        };
    }
    match kind {
        0 => num!(f32),
        1 => each!(b, y, y[0] = half_at(b, 0)),
        30 => each!(b, y, y[0] = bf16::from_le_bytes([b[0], b[1]]).to_f32()),
        24 => each!(b, y, y[0] = b[0] as i8 as f32),
        25 => num!(i16),
        26 => num!(i32),
        27 => num!(i64),
        28 => num!(f64),
        2 | 20 => each!(b, y, {
            let d = half_at(b, 0);
            let value = |q: u8| if kind == 2 { q as f32 - 8. } else { KVALUES_IQ4NL[q as usize] as f32 };
            for j in 0..16 {
                y[j] = value(b[2 + j] & 15) * d;
                y[j + 16] = value(b[2 + j] >> 4) * d;
            }
        }),
        3 => each!(b, y, {
            let (d, m) = (half_at(b, 0), half_at(b, 2));
            for j in 0..16 {
                y[j] = (b[4 + j] & 15) as f32 * d + m;
                y[j + 16] = (b[4 + j] >> 4) as f32 * d + m;
            }
        }),
        6 | 7 => each!(b, y, {
            let at = if kind == 6 { 2 } else { 4 };
            let (d, m) = (half_at(b, 0), if kind == 6 { 0. } else { half_at(b, 2) });
            let (hi, zero) = (u32_at(b, at), if kind == 6 { 16. } else { 0. });
            for j in 0..32 {
                let q = (b[at + 4 + j % 16] >> (j / 16 * 4) & 15) as u32 | (hi >> j & 1) << 4;
                y[j] = (q as f32 - zero) * d + m;
            }
        }),
        8 => each!(b, y, {
            let d = half_at(b, 0);
            for j in 0..32 {
                y[j] = b[2 + j] as i8 as f32 * d;
            }
        }),
        10 => each!(b, y, {
            let (d, m) = (half_at(b, 80), half_at(b, 82));
            for j in 0..256 {
                let s = b[j / 16];
                let q = b[16 + j / 128 * 32 + j % 32] >> (j % 128 / 32 * 2) & 3;
                y[j] = d * (s & 15) as f32 * q as f32 - m * (s >> 4) as f32;
            }
        }),
        11 => each!(b, y, {
            let d = half_at(b, 108);
            for j in 0..256 {
                let i = j / 16;
                let lo = b[96 + i % 8] >> (i / 8 * 4) & 15;
                let s = (lo | (b[104 + i % 4] >> (i / 4 * 2) & 3) << 4) as i32 - 32;
                let q = (b[32 + j / 128 * 32 + j % 32] >> (j % 128 / 32 * 2) & 3) as i32;
                let hi = b[j % 32] >> (j / 32) & 1;
                y[j] = d * s as f32 * (q - if hi != 0 { 0 } else { 4 }) as f32;
            }
        }),
        12 | 13 => each!(b, y, {
            let (d, m) = (half_at(b, 0), half_at(b, 2));
            let (s, t) = scales6(&b[4..16]);
            for j in 0..256 {
                let q = if kind == 12 {
                    b[16 + j / 64 * 32 + j % 32] >> (j % 64 / 32 * 4) & 15
                } else {
                    (b[48 + j / 64 * 32 + j % 32] >> (j % 64 / 32 * 4) & 15) | (b[16 + j % 32] >> (j / 32) & 1) << 4
                };
                y[j] = d * s[j / 32] as f32 * q as f32 - m * t[j / 32] as f32;
            }
        }),
        14 => each!(b, y, {
            let d = half_at(b, 208);
            for j in 0..256 {
                y[j] = d * b[192 + j / 16] as i8 as f32 * (six(b, j) as f32 - 32.);
            }
        }),
        16 => each!(b, y, {
            let d = half_at(b, 0);
            for i in 0..8 {
                let (q, s) = (&b[2 + 8 * i..6 + 8 * i], u32_at(b, 6 + 8 * i));
                let d = d * (0.5 + (s >> 28) as f32) * 0.25;
                for l in 0..4 {
                    let g = IQ2XXS_GRID[q[l] as usize].to_le_bytes();
                    signed(&g, KSIGNS_IQ2XS[(s >> (7 * l) & 127) as usize], d, &mut y[32 * i + 8 * l..][..8]);
                }
            }
        }),
        17 => each!(b, y, {
            let d = half_at(b, 0);
            for l in 0..32 {
                let (q, s) = (u16_at(b, 2 + 2 * l), b[66 + l / 4]);
                let d = d * (0.5 + (s >> (l % 4 / 2 * 4) & 15) as f32) * 0.25;
                signed(&IQ2XS_GRID[(q & 511) as usize].to_le_bytes(), KSIGNS_IQ2XS[(q >> 9) as usize], d, &mut y[8 * l..][..8]);
            }
        }),
        22 => each!(b, y, {
            let d = half_at(b, 0);
            for l in 0..32 {
                let (i, k) = (l / 4, l % 4);
                let d = d * (0.5 + (b[74 + i] >> (k / 2 * 4) & 15) as f32) * 0.25;
                let q = b[2 + l] as usize | (b[66 + i] as usize) << (8 - 2 * k) & 0x300;
                signed(&IQ2S_GRID[q].to_le_bytes(), b[34 + l], d, &mut y[8 * l..][..8]);
            }
        }),
        18 => each!(b, y, {
            let d = half_at(b, 0);
            for i in 0..8 {
                let s = u32_at(b, 66 + 4 * i);
                let d = d * (0.5 + (s >> 28) as f32) * 0.5;
                for l in 0..4 {
                    let sign = KSIGNS_IQ2XS[(s >> (7 * l) & 127) as usize];
                    for h in 0..2 {
                        let g = IQ3XXS_GRID[b[2 + 8 * i + 2 * l + h] as usize].to_le_bytes();
                        signed(&g, sign >> (4 * h), d, &mut y[32 * i + 8 * l + 4 * h..][..4]);
                    }
                }
            }
        }),
        21 => each!(b, y, {
            let d = half_at(b, 0);
            for i in 0..8 {
                let d = d * (1 + 2 * (b[106 + i / 2] >> (i % 2 * 4) & 15)) as f32;
                let hi = b[66 + i] as usize;
                for l in 0..4 {
                    for h in 0..2 {
                        let q = b[2 + 8 * i + 2 * l + h] as usize | hi << (8 - 2 * l - h) & 256;
                        signed(&IQ3S_GRID[q].to_le_bytes(), b[74 + 4 * i + l] >> (4 * h), d, &mut y[32 * i + 8 * l + 4 * h..][..4]);
                    }
                }
            }
        }),
        19 => each!(b, y, {
            let d = half_at(b, 0);
            for i in 0..8 {
                let h = u16_at(b, 34 + 2 * i) as usize;
                for l in 0..4 {
                    ternary(b[2 + 4 * i + l] as usize | (h >> (3 * l) & 7) << 8, d * (2 * (h >> 12 & 7) + 1) as f32, h & 0x8000 != 0, &mut y[32 * i + 8 * l..][..8]);
                }
            }
        }),
        29 => each!(b, y, {
            let sc = [0, 1, 2, 3].map(|i| u16_at(b, 48 + 2 * i));
            let d = f16::from_bits(sc[0] >> 12 | sc[1] >> 8 & 0xf0 | sc[2] >> 4 & 0xf00 | sc[3] & 0xf000).to_f32();
            for i in 0..8 {
                for l in 0..4 {
                    let h = b[32 + 2 * i + l / 2] >> (l % 2 * 4) & 15;
                    let k = sc[i / 2] >> (6 * (i % 2) + l / 2 * 3) & 7;
                    ternary(b[4 * i + l] as usize | ((h & 7) as usize) << 8, d * (2 * k + 1) as f32, h & 8 != 0, &mut y[32 * i + 8 * l..][..8]);
                }
            }
        }),
        23 => each!(b, y, {
            let (d, h) = (half_at(b, 0), u16_at(b, 2));
            for i in 0..8 {
                let s = (b[4 + i / 2] >> (i % 2 * 4) & 15) as i32 | ((h >> (2 * i) & 3) << 4) as i32;
                let d = d * (s - 32) as f32;
                for j in 0..16 {
                    let q = b[8 + 16 * i + j];
                    y[32 * i + j] = d * KVALUES_IQ4NL[(q & 15) as usize] as f32;
                    y[32 * i + j + 16] = d * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
                }
            }
        }),
        34 | 143 => each!(b, y, {
            // Cinco valores ternarios por byte en filas de w y w / 2, y cuatro por byte al final.
            let w = n / 8;
            let d = half_at(b, size - 2);
            let trit = |q: u8, n: u32| (((q.wrapping_mul(3u8.pow(n)) as u16 * 3) >> 8) as f32 - 1.) * d;
            for (at, from, w, rows) in [(0, 0, w, 5), (w * 5, w, w / 2, 5), (w * 15 / 2, w * 3 / 2, w / 8, 4)] {
                for n in 0..rows {
                    for m in 0..w { y[at + n * w + m] = trit(b[from + m], n as u32); }
                }
            }
        }),
        43 => each!(b, y, {
            let (q, e) = (b[0] & 127, (b[0] >> 3 & 15) as i32);
            let m = (q & 7) as f32 / 8.;
            let v = if q == 127 { f32::NAN } else if e == 0 { m * 2f32.powi(-6) } else { (1. + m) * 2f32.powi(e - 7) };
            y[0] = if b[0] > 127 { -v } else { v };
        }),
        35 => each!(b, y, {
            let d = half_at(b, 64);
            for j in 0..256 {
                y[j] = ((b[j / 128 * 32 + j % 32] >> (j % 128 / 32 * 2) & 3) as f32 - 1.) * d;
            }
        }),
        39 => each!(b, y, {
            let d = e8m0_half(b[0]);
            for j in 0..32 {
                y[j] = KVALUES_FP4[(b[1 + j % 16] >> (j / 16 * 4) & 15) as usize] as f32 * d;
            }
        }),
        40 => each!(b, y, {
            for j in 0..64 {
                let q = b[4 + j / 16 * 8 + j % 8] >> (j % 16 / 8 * 4) & 15;
                y[j] = KVALUES_FP4[q as usize] as f32 * ue4m3_half(b[j / 16]);
            }
        }),
        41 => each!(b, y, {
            let d = half_at(b, 0);
            for j in 0..128 {
                y[j] = if b[2 + j / 8] >> (j % 8) & 1 != 0 { d } else { -d };
            }
        }),
        42 => each!(b, y, {
            let d = half_at(b, 0);
            for j in 0..64 {
                y[j] = ((b[2 + j / 4] >> (j % 4 * 2) & 3) as f32 - 1.) * d;
            }
        }),
        _ => bail!("{name}: sin descompresión"),
    }
    Ok(())
}
fn ternary(at: usize, d: f32, minus: bool, y: &mut [f32]) {
    let delta = if minus { -0.125 } else { 0.125 };
    for (v, g) in y.iter_mut().zip(IQ1S_GRID[at].to_le_bytes()) {
        *v = d * (g as i8 as f32 + delta);
    }
}
/// Valor de 6 bits j de un bloque Q6_K.
pub fn six(b: &[u8], j: usize) -> u8 {
    let (k, m) = (j / 128, j % 128);
    (b[k * 64 + m % 64 / 32 * 32 + m % 32] >> (m / 64 * 4) & 15) | (b[128 + k * 32 + m % 32] >> (m / 32 * 2) & 3) << 4
}
