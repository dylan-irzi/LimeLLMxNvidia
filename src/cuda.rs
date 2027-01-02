//! Lo justo del driver de CUDA, cargado al arrancar: no se enlaza ni se necesita el CUDA Toolkit.
use anyhow::{bail, ensure, Context, Result};
use libloading::Library;
use std::{cell::RefCell, collections::HashMap, ffi::*, ptr::null_mut, time::Instant};

pub type Ptr = u64;
type Handle = *mut c_void;

macro_rules! api {
    ($($name:ident = $sym:literal ( $($t:ty),* );)*) => {
        #[allow(non_snake_case)]
        struct Api { $($name: unsafe extern "system" fn($($t),*) -> c_int,)* _lib: Library }
        impl Api {
            fn load() -> Result<Self> {
                let name = if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" };
                unsafe {
                    let lib = Library::new(name).with_context(|| format!("No se encuentra {name}: hace falta el driver de NVIDIA"))?;
                    $(let $name = *lib.get(concat!($sym, "\0").as_bytes()).with_context(|| format!("El driver no tiene {}", $sym))?;)*
                    Ok(Self { $($name,)* _lib: lib })
                }
            }
        }
    };
}
api! {
    init = "cuInit"(c_uint);
    version = "cuDriverGetVersion"(*mut c_int);
    device = "cuDeviceGet"(*mut c_int, c_int);
    name = "cuDeviceGetName"(*mut c_char, c_int, c_int);
    attribute = "cuDeviceGetAttribute"(*mut c_int, c_int, c_int);
    context = "cuCtxCreate_v2"(*mut Handle, c_uint, c_int);
    sync = "cuCtxSynchronize"();
    module = "cuModuleLoadDataEx"(*mut Handle, *const c_void, c_uint, *const c_int, *const *mut c_void);
    function = "cuModuleGetFunction"(*mut Handle, Handle, *const c_char);
    memory = "cuMemGetInfo_v2"(*mut usize, *mut usize);
    alloc = "cuMemAlloc_v2"(*mut Ptr, usize);
    host = "cuMemHostAlloc"(*mut Handle, usize, c_uint);
    zero = "cuMemsetD8_v2"(Ptr, c_uchar, usize);
    up = "cuMemcpyHtoD_v2"(Ptr, *const c_void, usize);
    up_async = "cuMemcpyHtoDAsync_v2"(Ptr, *const c_void, usize, Handle);
    down = "cuMemcpyDtoH_v2"(*mut c_void, Ptr, usize);
    copy = "cuMemcpyDtoD_v2"(Ptr, Ptr, usize);
    host_ptr = "cuMemHostGetDevicePointer_v2"(*mut Ptr, *mut c_void, c_uint);
    stream = "cuStreamCreate"(*mut Handle, c_uint);
    query = "cuStreamQuery"(Handle);
    after = "cuStreamWaitEvent"(Handle, Handle, c_uint);
    launch = "cuLaunchKernel"(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *const *const c_void, *const *const c_void);
    together = "cuLaunchCooperativeKernel"(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *const *const c_void);
    occupancy = "cuOccupancyMaxActiveBlocksPerMultiprocessor"(*mut c_int, Handle, c_int, usize);
    event = "cuEventCreate"(*mut Handle, c_uint);
    record = "cuEventRecord"(Handle, Handle);
    wait = "cuEventSynchronize"(Handle);
}

pub struct Gpu {
    api: Api,
    pub name: String,
    pub compute: (i32, i32),
    module: Handle,
    units: usize,       // SM
    cooperative: bool,
    functions: RefCell<HashMap<String, usize>>,
    /// Con LIMELLM_PROFILE=0: ciclos de GPU por operación dentro del programa de un solo lanzamiento.
    /// Con LIMELLM_PROFILE=N: lanzamientos y tiempo por kernel. Repite cada uno N veces para que la
    /// espera no cuente; con N > 1 los resultados del modelo no valen, solo los tiempos.
    profile: Option<(u32, RefCell<HashMap<String, (u64, f64)>>)>,
}

fn check(code: c_int, what: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let hint = match code {
        2 => " (no queda memoria en la GPU)",
        100 => " (no hay GPU NVIDIA)",
        218 => " (el driver no acepta los kernels)",
        700 => " (acceso fuera de la memoria)",
        _ => "",
    };
    bail!("CUDA: {what} devuelve {code}{hint}")
}

impl Gpu {
    pub fn open(ordinal: i32, kernels: &str) -> Result<Self> {
        let api = Api::load()?;
        unsafe {
            check((api.init)(0), "cuInit")?;
            let (mut dev, mut driver, mut ctx, mut module) = (0, 0, null_mut(), null_mut());
            check((api.device)(&mut dev, ordinal), "cuDeviceGet")?;
            check((api.version)(&mut driver), "cuDriverGetVersion")?;
            let mut name = [0 as c_char; 128];
            check((api.name)(name.as_mut_ptr(), 128, dev), "cuDeviceGetName")?;
            let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let attr = |id| {
                let mut v = 0;
                check((api.attribute)(&mut v, id, dev), "cuDeviceGetAttribute").map(|_| v)
            };
            let compute = (attr(75)?, attr(76)?);
            ensure!(compute >= (6, 1), "{name} es compute {}.{}: hace falta 6.1 (Pascal) o posterior", compute.0, compute.1);
            // Espera activa: con un token cada pocos ms, dormir el hilo cuesta más que la propia espera.
            check((api.context)(&mut ctx, 1, dev), "cuCtxCreate")?;
            // LIMELLM_PTX permite probar otros kernels sin recompilar.
            let ptx = match std::env::var_os("LIMELLM_PTX") {
                Some(f) => CString::new(std::fs::read(f)?)?,
                None => CString::new(kernels)?,
            };
            let mut log = vec![0u8; 8192];
            let keys = [5, 6]; // búfer del registro de errores y su tamaño
            let values = [log.as_mut_ptr() as *mut c_void, log.len() as *mut c_void];
            let code = (api.module)(&mut module, ptx.as_ptr().cast(), 2, keys.as_ptr(), values.as_ptr());
            if code != 0 {
                let end = log.iter().position(|&b| b == 0).unwrap_or(0);
                bail!("CUDA {code}: el driver no acepta los kernels\n{}", String::from_utf8_lossy(&log[..end]));
            }
            let profile = std::env::var_os("LIMELLM_PROFILE").map(|v| (v.to_string_lossy().parse().unwrap_or(1), Default::default()));
            Ok(Self { units: attr(16)? as usize, cooperative: attr(95).unwrap_or(0) != 0, api, name, compute, module, functions: Default::default(), profile })
        }
    }
    /// Memoria libre y total.
    pub fn memory(&self) -> Result<(usize, usize)> {
        let (mut free, mut total) = (0, 0);
        check(unsafe { (self.api.memory)(&mut free, &mut total) }, "cuMemGetInfo")?;
        Ok((free, total))
    }
    /// Memoria a cero, con margen para que los kernels lean siempre bloques enteros. Vive lo que el proceso.
    pub fn alloc(&self, bytes: usize) -> Result<Ptr> {
        let mut p = 0;
        let n = bytes.max(1).next_multiple_of(256) + 256;
        check(unsafe { (self.api.alloc)(&mut p, n) }, &format!("reservar {} MiB", n >> 20))?;
        check(unsafe { (self.api.zero)(p, 0, n) }, "cuMemsetD8")?;
        Ok(p)
    }
    pub fn clear(&self, p: Ptr, bytes: usize) -> Result<()> { check(unsafe { (self.api.zero)(p, 0, bytes) }, "cuMemsetD8") }
    pub fn upload<T: Copy>(&self, to: Ptr, v: &[T]) -> Result<()> {
        check(unsafe { (self.api.up)(to, v.as_ptr().cast(), size_of_val(v)) }, "cuMemcpyHtoD")
    }
    pub fn store<T: Copy>(&self, v: &[T]) -> Result<Ptr> {
        let p = self.alloc(size_of_val(v))?;
        self.upload(p, v)?;
        Ok(p)
    }
    pub fn download<T: Copy>(&self, v: &mut [T], from: Ptr) -> Result<()> {
        check(unsafe { (self.api.down)(v.as_mut_ptr().cast(), from, size_of_val(v)) }, "cuMemcpyDtoH")
    }
    pub fn copy(&self, to: Ptr, from: Ptr, bytes: usize) -> Result<()> {
        check(unsafe { (self.api.copy)(to, from, bytes) }, "cuMemcpyDtoD")
    }
    pub fn sync(&self) -> Result<()> {
        check(unsafe { (self.api.sync)() }, "cuCtxSynchronize")
    }
    /// Memoria de la CPU fijada que la GPU también ve: puntero de la CPU y de la GPU.
    pub fn shared<T: Copy>(&self, n: usize) -> Result<(&'static mut [T], Ptr)> {
        let (mut p, mut d) = (null_mut(), 0);
        unsafe {
            check((self.api.host)(&mut p, n * size_of::<T>(), 2), "cuMemHostAlloc")?;
            check((self.api.host_ptr)(&mut d, p, 0), "cuMemHostGetDevicePointer")?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, n * size_of::<T>());
            Ok((std::slice::from_raw_parts_mut(p.cast(), n), d))
        }
    }
    /// Memoria fijada sin iniciar, para copiar deprisa a la GPU; `None` si el sistema no da tanta.
    pub fn pinned(&self, bytes: usize) -> Option<&'static mut [u8]> {
        let mut p = null_mut();
        unsafe { ((self.api.host)(&mut p, bytes, 0) == 0).then(|| std::slice::from_raw_parts_mut(p.cast(), bytes)) }
    }
    /// Entrega ya a la GPU lo que el driver tenga en cola.
    pub fn flush(&self) { unsafe { (self.api.query)(null_mut()); } }
    fn function(&self, name: &str) -> Result<Handle> {
        if let Some(&f) = self.functions.borrow().get(name) {
            return Ok(f as Handle);
        }
        let mut f = null_mut();
        let c = CString::new(name)?;
        check(unsafe { (self.api.function)(&mut f, self.module, c.as_ptr()) }, name)?;
        self.functions.borrow_mut().insert(name.to_owned(), f as usize);
        Ok(f)
    }
    pub fn launch(&self, name: &str, grid: (usize, usize), block: usize, args: &[*const c_void]) -> Result<()> {
        if grid.0 == 0 || grid.1 == 0 {
            return Ok(());
        }
        let f = self.function(name)?;
        let times = self.profile.as_ref().map_or(1, |p| p.0.max(1));
        if times > 1 { self.sync()?; }
        let start = self.profile.as_ref().map(|_| Instant::now());
        for _ in 0..times {
            let code = unsafe {
                (self.api.launch)(f, grid.0 as c_uint, grid.1 as c_uint, 1, block as c_uint, 1, 1, 0, null_mut(), args.as_ptr(), std::ptr::null())
            };
            check(code, name)?;
        }
        if let (Some((_, p)), Some(t)) = (&self.profile, start) {
            self.sync()?;
            let mut p = p.borrow_mut();
            let e = p.entry(format!("{name} {}x{}", grid.0, grid.1)).or_default();
            e.0 += 1;
            e.1 += t.elapsed().as_secs_f64() / times as f64;
        }
        Ok(())
    }
    /// Bloques que pueden estar a la vez en la GPU con cualquiera de estos kernels; 0 si no admite lanzamiento cooperativo.
    pub fn together(&self, names: &[String], block: usize) -> Result<usize> {
        if let Some(v) = std::env::var_os("LIMELLM_BLOCKS") { return v.to_string_lossy().parse().context("LIMELLM_BLOCKS"); }
        // Medido: en Turing el lanzamiento único gana un 6 %; en una GTX 1070 caben menos bloques y pierde un 5 %.
        if self.compute.0 < 7 || !self.cooperative || self.profile.as_ref().is_some_and(|p| p.0 > 0) { return Ok(0); }
        let mut least = 4;
        for n in names {
            let mut v = 0;
            check(unsafe { (self.api.occupancy)(&mut v, self.function(n)?, block as c_int, 0) }, "cuOccupancy")?;
            least = least.min(v);
        }
        Ok(least as usize * self.units)
    }
    pub fn launch_together(&self, name: &str, grid: usize, block: usize, args: &[*const c_void]) -> Result<()> {
        let f = self.function(name)?;
        check(unsafe { (self.api.together)(f, grid as c_uint, 1, 1, block as c_uint, 1, 1, 0, null_mut(), args.as_ptr()) }, name)
    }
    pub fn tracing(&self) -> bool { self.profile.as_ref().is_some_and(|p| p.0 == 0) }
    /// Anota ciclos de GPU; se muestran como si la GPU fuera a 1 GHz.
    pub fn note(&self, name: &str, cycles: f64) {
        if let Some((_, p)) = &self.profile {
            let mut p = p.borrow_mut();
            let e = p.entry(name.to_owned()).or_default();
            e.0 += 1;
            e.1 += cycles * 1e-9;
        }
    }
    pub fn measuring(&self) -> bool { self.profile.as_ref().is_some_and(|p| p.0 > 1) }
    pub fn clear_profile(&self) {
        if let Some((_, p)) = &self.profile {
            p.borrow_mut().clear();
        }
    }
    pub fn print_profile(&self, title: &str) {
        let Some((_, p)) = &self.profile else { return };
        let mut rows: Vec<_> = p.borrow().iter().map(|(k, v)| (k.clone(), *v)).collect();
        rows.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
        eprintln!("{title}");
        for (k, (n, s)) in rows {
            eprintln!("  {k:<24} {n:>7} x {:>8.1} us = {:>9.2} ms", s / n as f64 * 1e6, s * 1e3);
        }
        self.clear_profile();
    }
}

/// Memoria de la CPU fijada, en varias ranuras: se llena una mientras la GPU aún copia la anterior.
pub struct Staging {
    slots: Vec<(Handle, Handle)>,
    bytes: usize,
    next: usize,
}
impl Staging {
    pub fn new(gpu: &Gpu, bytes: usize, slots: usize) -> Result<Self> {
        let mut v = vec![];
        for _ in 0..slots {
            let (mut p, mut e) = (null_mut(), null_mut());
            check(unsafe { (gpu.api.host)(&mut p, bytes, 0) }, "cuMemHostAlloc")?;
            check(unsafe { (gpu.api.event)(&mut e, 2) }, "cuEventCreate")?;
            v.push((p, e));
        }
        Ok(Self { slots: v, bytes, next: 0 })
    }
    /// Llena una ranura con `fill` y encola su copia a la GPU.
    pub fn send(&mut self, gpu: &Gpu, to: Ptr, floats: usize, fill: impl FnOnce(&mut [f32]) -> Result<()>) -> Result<()> {
        ensure!(floats * 4 <= self.bytes, "Lote mayor que la memoria de intercambio");
        let (p, e) = self.slots[self.next];
        self.next = (self.next + 1) % self.slots.len();
        unsafe {
            check((gpu.api.wait)(e), "cuEventSynchronize")?;
            fill(std::slice::from_raw_parts_mut(p.cast(), floats))?;
            check((gpu.api.up_async)(to, p, floats * 4, null_mut()), "cuMemcpyHtoDAsync")?;
            check((gpu.api.record)(e, null_mut()), "cuEventRecord")
        }
    }
}

/// Copias en paralelo con los kernels.
pub struct Lane { stream: Handle, event: Handle }
impl Lane {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let mut l = Self { stream: null_mut(), event: null_mut() };
        check(unsafe { (gpu.api.stream)(&mut l.stream, 0) }, "cuStreamCreate")?;
        check(unsafe { (gpu.api.event)(&mut l.event, 2) }, "cuEventCreate")?;
        Ok(l)
    }
    /// `from` debe seguir vivo y sin cambios hasta que acabe la copia.
    pub fn send(&self, gpu: &Gpu, to: Ptr, from: &'static [u8]) -> Result<()> {
        check(unsafe { (gpu.api.up_async)(to, from.as_ptr().cast(), from.len(), self.stream) }, "cuMemcpyHtoDAsync")
    }
    /// Los kernels que se lancen después esperan a las copias ya encargadas.
    pub fn join(&self, gpu: &Gpu) -> Result<()> {
        unsafe {
            check((gpu.api.record)(self.event, self.stream), "cuEventRecord")?;
            (gpu.api.query)(self.stream);
            check((gpu.api.after)(null_mut(), self.event, 0), "cuStreamWaitEvent")
        }
    }
}

/// Lanza un kernel: los argumentos deben tener los mismos tipos y orden que en kernels.cu.
#[macro_export]
macro_rules! launch {
    ($gpu:expr, $name:expr, $grid:expr, $block:expr, $($a:expr),* $(,)?) => {
        $gpu.launch($name, $grid, $block, &[$(&$a as *const _ as *const std::ffi::c_void),*])
    };
}
