//! Lector GGUF v2 y v3, con archivos partidos. Todos los tamaños del archivo se comprueban antes de usarse.
use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use std::{collections::HashMap, fs::File, path::Path};

#[derive(Debug, Clone)]
pub enum Value {
    U(u64),
    I(i64),
    F(f64),
    Bool(bool),
    Str(&'static str),
    Strs(Vec<&'static str>),
    Ints(Vec<i64>),
    Floats(Vec<f32>),
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub name: &'static str,
    pub dims: Vec<usize>,
    pub kind: u32,
    pub data: &'static [u8],
}
impl Tensor {
    pub fn width(&self) -> usize {
        self.dims.first().copied().unwrap_or(1)
    }
    pub fn rows(&self) -> usize {
        self.dims.iter().skip(1).product()
    }
    pub fn stride(&self) -> usize {
        self.data.len() / self.rows().max(1)
    }
    pub fn row(&self, i: usize) -> &'static [u8] {
        let s = self.stride();
        &self.data[i * s..(i + 1) * s]
    }
    pub fn floats(&self) -> Result<Vec<f32>> {
        let mut v = vec![0.; self.width() * self.rows()];
        crate::quant::decode(self.kind, self.data, &mut v)?;
        Ok(v)
    }
}

pub struct Gguf {
    pub version: u32,
    pub kv: HashMap<&'static str, Value>,
    pub keys: Vec<&'static str>,
    pub tensors: HashMap<&'static str, Tensor>,
    pub unknown: HashMap<&'static str, u32>,    // tensores de un tipo que no conocemos
    pub bytes: usize,
}

struct Cursor(&'static [u8]);
impl Cursor {
    fn take(&mut self, n: u64) -> Result<&'static [u8]> {
        ensure!(n <= self.0.len() as u64, "GGUF cortado");
        let (a, b) = self.0.split_at(n as usize);
        self.0 = b;
        Ok(a)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn string(&mut self) -> Result<&'static str> {
        let n = self.u64()?;
        std::str::from_utf8(self.take(n)?).context("Texto no UTF-8 en el GGUF")
    }
    fn scalar(&mut self, kind: u32) -> Result<Value> {
        macro_rules! num {
            ($t:ty, $v:ident, $as:ty) => {
                Value::$v(<$t>::from_le_bytes(self.take(size_of::<$t>() as u64)?.try_into()?) as $as)
            };
        }
        Ok(match kind {
            0 => num!(u8, U, u64),
            1 => num!(i8, I, i64),
            2 => num!(u16, U, u64),
            3 => num!(i16, I, i64),
            4 => num!(u32, U, u64),
            5 => num!(i32, I, i64),
            6 => num!(f32, F, f64),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.string()?),
            10 => num!(u64, U, u64),
            11 => num!(i64, I, i64),
            12 => num!(f64, F, f64),
            _ => bail!("Tipo de metadato {kind} desconocido"),
        })
    }
    fn value(&mut self) -> Result<Value> {
        let kind = self.u32()?;
        if kind != 9 {
            return self.scalar(kind);
        }
        let item = self.u32()?;
        let n = self.u64()?;
        ensure!(item != 9, "Listas anidadas no admitidas en GGUF");
        ensure!(n <= self.0.len() as u64, "Lista imposible en el GGUF");
        Ok(match item {
            8 => Value::Strs((0..n).map(|_| self.string()).collect::<Result<_>>()?),
            6 | 12 => Value::Floats(
                (0..n)
                    .map(|_| Ok(if let Value::F(f) = self.scalar(item)? { f as f32 } else { 0. }))
                    .collect::<Result<_>>()?,
            ),
            _ => Value::Ints(
                (0..n)
                    .map(|_| {
                        Ok(match self.scalar(item)? {
                            Value::U(v) => v as i64,
                            Value::I(v) => v,
                            Value::Bool(v) => v as i64,
                            _ => unreachable!(),
                        })
                    })
                    .collect::<Result<_>>()?,
            ),
        })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let mut first = Self::read(path)?;
        let count = first.int("split.count").unwrap_or(1) as usize;
        if count > 1 {
            ensure!(first.int("split.no").unwrap_or(0) == 0, "Hay que abrir la primera parte del GGUF");
            let name = path.to_string_lossy().into_owned();
            let tail = format!("-00001-of-{count:05}.gguf");
            let stem = name.strip_suffix(&tail).with_context(|| format!("La primera parte debe acabar en {tail}"))?;
            for i in 2..=count {
                let part = Self::read(Path::new(&format!("{stem}-{i:05}-of-{count:05}.gguf")))?;
                first.tensors.extend(part.tensors);
                first.unknown.extend(part.unknown);
                first.bytes += part.bytes;
            }
            if let Some(n) = first.int("split.tensors.count") {
                ensure!(n as usize == first.tensors.len() + first.unknown.len(), "Faltan tensores en las partes del GGUF");
            }
        }
        Ok(first)
    }
    fn read(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("No se puede abrir {}", path.display()))?;
        // El archivo queda proyectado hasta que acaba el proceso: los pesos y el vocabulario se leen de él.
        let data: &'static [u8] = Box::leak(Box::new(unsafe { Mmap::map(&file)? }));
        Self::parse(data).with_context(|| path.display().to_string())
    }
    fn parse(data: &'static [u8]) -> Result<Self> {
        let mut c = Cursor(data);
        ensure!(c.take(4)? == b"GGUF", "No es un archivo GGUF");
        let version = c.u32()?;
        ensure!((2..=3).contains(&version), "GGUF v{version} no admitido (v2 y v3)");
        let (tensors, pairs) = (c.u64()?, c.u64()?);
        let (mut kv, mut keys) = (HashMap::new(), vec![]);
        for _ in 0..pairs {
            let key = c.string()?;
            kv.insert(key, c.value().with_context(|| key.to_owned())?);
            keys.push(key);
        }
        let mut list = vec![];
        for _ in 0..tensors {
            let name = c.string()?;
            let n = c.u32()?;
            ensure!((1..=4).contains(&n), "{name}: {n} dimensiones");
            let dims = (0..n).map(|_| Ok(usize::try_from(c.u64()?)?)).collect::<Result<Vec<_>>>()?;
            list.push((name, dims, c.u32()?, c.u64()?));
        }
        let align = match kv.get("general.alignment") {
            Some(Value::U(a)) if a.is_power_of_two() && *a <= 1 << 20 => *a as usize,
            None => 32,
            _ => bail!("Alineación no válida"),
        };
        let base = (data.len() - c.0.len()).next_multiple_of(align);
        let (mut out, mut unknown) = (HashMap::new(), HashMap::new());
        for (name, dims, kind, offset) in list {
            // Un tipo desconocido solo es un problema si el modelo usa ese tensor: tensor() lo dice.
            let Ok((block, size, _)) = crate::quant::layout(kind) else { unknown.insert(name, kind); continue };
            ensure!(dims[0] % block == 0, "{name}: ancho {} no divisible por {block}", dims[0]);
            let len = dims[1..].iter().try_fold(dims[0] / block * size, |a, &b| a.checked_mul(b)).context("Tensor imposible")?;
            let start = usize::try_from(offset)?.checked_add(base).context("Desplazamiento imposible")?;
            let end = start.checked_add(len).filter(|&e| e <= data.len()).with_context(|| format!("{name} queda fuera del archivo"))?;
            ensure!(
                out.insert(name, Tensor { name, dims, kind, data: &data[start..end] }).is_none(),
                "{name} repetido"
            );
        }
        Ok(Self { version, kv, keys, tensors: out, unknown, bytes: data.len() })
    }

    pub fn int(&self, key: &str) -> Option<i64> {
        match self.kv.get(key)? {
            Value::U(v) => Some(*v as i64),
            Value::I(v) => Some(*v),
            Value::Bool(v) => Some(*v as i64),
            _ => None,
        }
    }
    pub fn real(&self, key: &str) -> Option<f32> {
        match self.kv.get(key)? {
            Value::F(v) => Some(*v as f32),
            Value::U(v) => Some(*v as f32),
            Value::I(v) => Some(*v as f32),
            _ => None,
        }
    }
    pub fn text(&self, key: &str) -> Option<&'static str> {
        match self.kv.get(key)? {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn strings(&self, key: &str) -> Option<&Vec<&'static str>> {
        match self.kv.get(key)? {
            Value::Strs(s) => Some(s),
            _ => None,
        }
    }
    pub fn ints(&self, key: &str) -> Option<&Vec<i64>> {
        match self.kv.get(key)? {
            Value::Ints(s) => Some(s),
            _ => None,
        }
    }
    pub fn floats(&self, key: &str) -> Option<&Vec<f32>> {
        match self.kv.get(key)? {
            Value::Floats(s) => Some(s),
            _ => None,
        }
    }
    /// Un valor por capa: el GGUF puede dar uno común o una lista.
    pub fn per_layer(&self, key: &str, n: usize) -> Result<Option<Vec<i64>>> {
        if let Some(v) = self.ints(key) {
            ensure!(v.len() >= n, "{key}: {} valores para {n} capas", v.len());
            return Ok(Some(v[..n].to_vec()));
        }
        Ok(self.int(key).map(|v| vec![v; n]))
    }
    pub fn tensor(&self, name: &str) -> Result<&Tensor> {
        if let Some(k) = self.unknown.get(name) { bail!("{name}: tipo de tensor {k} no admitido"); }
        self.tensors.get(name).with_context(|| format!("Al GGUF le falta {name}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn leak(v: Vec<u8>) -> &'static [u8] {
        Box::leak(v.into_boxed_slice())
    }
    #[test]
    fn hostile_files_are_errors() {
        for v in [b"GGUF".to_vec(), b"nada".to_vec(), vec![], [b"GGUF".as_slice(), &3u32.to_le_bytes(), &[255; 40]].concat()] {
            assert!(Gguf::parse(leak(v)).is_err());
        }
        // Un tensor que apunta fuera del archivo.
        let mut v = [b"GGUF".as_slice(), &3u32.to_le_bytes(), &1u64.to_le_bytes(), &0u64.to_le_bytes()].concat();
        v.extend(1u64.to_le_bytes());
        v.push(b'x');
        v.extend(1u32.to_le_bytes());
        v.extend(64u64.to_le_bytes());
        v.extend(0u32.to_le_bytes());
        v.extend(u64::MAX.to_le_bytes());
        assert!(Gguf::parse(leak(v)).is_err());
    }
}
