mod chat;
mod cuda;
mod engine;
mod generate;
mod gguf;
mod model;
mod pack;
mod quant;
mod qwen4;
mod selftest;
mod strata;
mod tables;
mod tokenizer;

use anyhow::{bail, ensure, Context, Result};
use engine::Engine;
use generate::{Generator, Lm, Sampling};

const PASCAL: &str = include_str!("../kernels/pascal.ptx");
const QWEN4: &str = include_str!("../kernels/qwen4.ptx");
use serde_json::json;
use std::{collections::HashMap, io::Write, path::{Path, PathBuf}, time::Instant};

const HELP: &str = "LimeLLM para GPU NVIDIA Pascal (GTX 1070)

limellm --model modelo.gguf --prompt 'Hola'      genera una respuesta
limellm --model modelo.gguf --chat               conversación: una línea por turno
limellm --model modelo.gguf --bench [--pp 512] [--tg 128] [--repeat 3]
limellm --selftest                               comprueba los kernels en esta GPU
limellm --model modelo.gguf --info               contenido del GGUF y compatibilidad

También acepta Qwen4-35B-A3B en formato Strata (.strata), con la tabla PLE y tokenizer.json en la misma carpeta.

  --file F          lee la petición de un archivo      --system T   instrucciones de sistema
  --raw             sin plantilla de chat              --think      activa el razonamiento si la plantilla lo tiene
  --draft F|off     borrador gemma4-assistant o MTP    --ctx N      contexto (4096)
  --max-new N       tokens de respuesta (512)          --gpu N      GPU que se usa (0)
  --temp T          0 = siempre el más probable (0)    --top-k N  --top-p P  --min-p P  --seed N
  --ignore-eos      no parar en el fin de turno        --tokens     muestra los tokens de la petición y sale
  --logits F        guarda en F (f32) los logits que siguen a la petición y sale";

struct Args(HashMap<String, String>);
impl Args {
    fn parse() -> Result<Self> {
        const FLAGS: [&str; 11] = ["bench", "info", "raw", "think", "ignore-eos", "tokens", "help", "chat", "version", "selftest", "speedtest"];
        const VALUES: [&str; 23] = ["model", "prompt", "file", "system", "draft", "ctx", "max-new", "gpu", "temp", "top-k", "top-p", "min-p", "seed", "logits", "pp", "tg", "repeat", "decode", "batch", "spec", "check-tokens", "ids", "tail"];
        let (mut m, mut it) = (HashMap::new(), std::env::args().skip(1));
        while let Some(a) = it.next() {
            let k = a.strip_prefix("--").with_context(|| format!("Opción desconocida: {a}"))?.to_owned();
            let v = if FLAGS.contains(&k.as_str()) { String::new() } else if VALUES.contains(&k.as_str()) { it.next().with_context(|| format!("Falta el valor de --{k}"))? } else { bail!("Opción desconocida: {a}") };
            m.insert(k, v);
        }
        Ok(Self(m))
    }
    fn has(&self, k: &str) -> bool { self.0.contains_key(k) }
    fn get(&self, k: &str) -> Option<&str> { self.0.get(k).map(String::as_str) }
    fn num<T: std::str::FromStr>(&self, k: &str, default: T) -> Result<T> {
        self.get(k).map_or(Ok(default), |v| v.parse().ok().with_context(|| format!("--{k} {v}: número no válido")))
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let a = Args::parse()?;
    if a.has("version") { println!("limellm {}", env!("CARGO_PKG_VERSION")); return Ok(()); }
    if a.has("help") || a.0.is_empty() { println!("{HELP}"); return Ok(()); }
    if a.has("selftest") { selftest::run(&cuda::Gpu::open(a.num("gpu", 0)?, PASCAL)?)?; return qwen4::selftest(&cuda::Gpu::open(a.num("gpu", 0)?, QWEN4)?); }
    if a.has("speedtest") { return selftest::speed(&cuda::Gpu::open(a.num("gpu", 0)?, PASCAL)?); }
    let start = Instant::now();
    let path = PathBuf::from(a.get("model").context("Falta --model")?);
    let packed = strata::is_strata(&path);
    if packed && a.has("info") { return pack_info(&strata::Pack::open(&path)?); }
    let g = if packed { strata::vocabulary(&path)? } else { gguf::Gguf::open(&path)? };
    if a.has("info") { return info(&g); }
    if let Some(name) = a.get("decode") {
        // Para tools/check_quant.py: un tensor en f32 por la salida estándar.
        let v = g.tensor(name)?.floats()?;
        return Ok(std::io::stdout().write_all(&v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>())?);
    }
    if let Some(dir) = a.get("check-tokens") {
        // Para tools/check_formats.py: los tokens de los archivos 0, 1, 2... de una carpeta, uno por línea.
        let tok = tokenizer::Tokenizer::new(&g)?;
        for i in 0.. {
            let Ok(text) = std::fs::read_to_string(Path::new(dir).join(i.to_string())) else { break };
            println!("{}", tok.encode(&text, false).iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
        }
        return Ok(());
    }
    let bench = a.has("bench");
    let (pp, tg) = (a.num("pp", 512usize)?, a.num("tg", 128usize)?);
    let raw_ids = a.get("ids").map(|v| v.split([',', ' ']).filter(|x| !x.is_empty()).map(str::parse).collect::<Result<Vec<u32>, _>>()).transpose().context("--ids")?;
    let tok = if bench && !packed || raw_ids.is_some() { None } else { Some(tokenizer::Tokenizer::new(&g)?) };
    let encode = |turns: &[String]| -> Result<Vec<u32>> {
        let tok = tok.as_ref().unwrap();
        if a.has("raw") {
            let mut v: Vec<u32> = tok.bos.filter(|_| tok.add_bos).into_iter().collect();
            v.extend(tok.encode(&turns.join("\n"), true));
            return Ok(v);
        }
        chat::prompt(&g, tok, a.get("system"), turns, a.has("think"))
    };
    let text = match (a.get("prompt"), a.get("file")) {
        (Some(_), Some(_)) => bail!("--prompt y --file no van juntos"),
        (Some(p), _) => Some(p.to_owned()),
        (_, Some(f)) => Some(std::fs::read_to_string(f).with_context(|| f.to_owned())?),
        _ => None,
    };
    let ids = match &text { _ if raw_ids.is_some() => raw_ids.unwrap(), Some(t) if !bench || packed => encode(std::slice::from_ref(t))?, _ => vec![] };
    if a.has("tokens") { println!("{}", serde_json::to_string(&ids)?); return Ok(()); }
    ensure!(bench || a.has("chat") || !ids.is_empty(), "Falta --prompt, --file, --chat o --bench");

    let gpu = cuda::Gpu::open(a.num("gpu", 0)?, if packed { QWEN4 } else { PASCAL })?;
    let side = match a.get("draft") {
        _ if packed => None,
        Some("off") => None,
        Some(f) => Some(PathBuf::from(f)),
        None => beside(&path, &g),
    };
    let side = match side { Some(f) => Some(gguf::Gguf::open(&f)?), None => None };
    let max_new = a.num("max-new", 512usize)?;
    let train = g.int(&format!("{}.context_length", g.text("general.architecture").unwrap_or(""))).unwrap_or(if packed { 262144 } else { 4096 }) as usize;
    let ctx = a.num("ctx", if bench { pp.max(64) + tg + 16 } else { (ids.len() + max_new + 16).max(4096).min(train) })?;
    let need: usize = g.tensors.values().filter(|t| t.name != "per_layer_token_embd.weight" && t.dims.len() > 1).map(pack::bytes).sum();
    let (free, _) = gpu.memory()?;
    ensure!(need < free, "El modelo necesita {} MiB solo para los pesos y la GPU tiene {} MiB libres", need >> 20, free >> 20);
    let (engine, note): (Box<dyn Lm>, String) = if packed {
        let side = match a.get("draft") {
            Some("off") => None,
            Some(f) => Some(PathBuf::from(f)),
            None => strata::beside(&path, |n| n.contains("MTP") && n.ends_with(".strata")),
        };
        let side = match side.filter(|_| !bench) { Some(f) => Some(strata::Pack::open(&f).with_context(|| f.display().to_string())?), None => None };
        let e = qwen4::Engine::new(gpu, strata::Pack::open(&path)?, &path, ctx, side.as_ref())?;
        let note = format!(", {} expertos en la GPU ({} MiB){}", e.resident.0, e.resident.1 >> 20, if e.has_draft() { ", con borrador" } else { "" });
        (Box::new(e), note)
    } else {
        let e = Engine::new(gpu, &g, ctx, side.as_ref())?;
        let note = format!(", KV {} MiB{}", e.kv_bytes() >> 20, if e.has_draft() { ", con borrador" } else { "" });
        (Box::new(e), note)
    };
    let (after, total) = engine.gpu().memory()?;
    eprintln!("{} (compute {}.{}), {} MiB usados, {} de {} MiB libres, carga {:.1} s{note}", engine.gpu().name, engine.gpu().compute.0, engine.gpu().compute.1,
        free.saturating_sub(after) >> 20, after >> 20, total >> 20, start.elapsed().as_secs_f32());
    let batch = a.num("batch", engine.batch())?.clamp(1, engine.batch());
    if bench { return speed(engine, &ids, pp, tg, a.num("repeat", 3)?, batch); }
    let sampling = Sampling { temp: a.num("temp", 0.)?, top_k: a.num("top-k", 64)?, top_p: a.num("top-p", 0.95)?, min_p: a.num("min-p", 0.)?, seed: a.num("seed", 1)? };
    let spec = a.num("spec", engine.drafting().0)?;
    let mut gen = Generator::new(engine, sampling, spec);
    gen.batch = batch;
    if let Some(f) = a.get("logits") {
        // --tail N: los N últimos tokens van en un lote corto con logits en todas las filas, como al escribir.
        let tail = a.num("tail", 0usize)?.min(ids.len() - 1);
        gen.read(&ids[..ids.len() - tail])?;
        if tail > 0 { gen.engine.eval(&ids[ids.len() - tail..], tail)?; }
        let v = gen.engine.logits(tail.saturating_sub(1))?;
        return Ok(std::fs::write(f, v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>())?);
    }
    let tok = tok.as_ref().context("--ids solo sirve con --logits")?;
    let mut turn = |ids: &[u32]| -> Result<String> {
        let mut reply = vec![];
        let mut out = std::io::stdout().lock();
        let s = gen.run(ids, max_new, |id| !a.has("ignore-eos") && tok.ends(id), |id| {
            reply.extend(tok.decode(id));
            out.write_all(&tok.decode(id))?;
            Ok(out.flush()?)
        })?;
        writeln!(out)?;
        gen.engine.gpu().print_profile("Respuesta");
        if let Some(r) = gen.engine.report() { eprintln!("{r}"); }
        eprintln!("{}", json!({
            "prompt_tokens": s.read, "output_tokens": s.wrote, "ttft_ms": round(s.first_s * 1e3), "prefill_tps": round(s.read as f64 / s.first_s),
            "generation_tps": (s.wrote > 1).then(|| round((s.wrote - 1) as f64 / s.write_s)),
            "draft_proposed": s.proposed, "draft_accepted": s.accepted, "stop": s.stop,
        }));
        Ok(String::from_utf8_lossy(&reply).trim().to_owned())
    };
    if !ids.is_empty() { return turn(&ids).map(drop); }
    let mut turns = vec![];
    for line in std::io::stdin().lines() {
        let line = line?;
        if line.trim().is_empty() { continue; }
        turns.push(line);
        // Si la conversación ya no cabe, se olvidan los turnos más antiguos.
        let ids = loop {
            let ids = encode(&turns)?;
            if ids.len() + max_new.min(ctx / 2) <= ctx || turns.len() < 3 { break ids; }
            turns.drain(..2);
        };
        turns.push(turn(&ids)?);
    }
    Ok(())
}
fn round(v: f64) -> f64 { (v * 100.).round() / 100. }

/// Borrador junto al modelo: un GGUF gemma4-assistant con «assistant» en el nombre y el mismo ancho.
fn beside(path: &Path, g: &gguf::Gguf) -> Option<PathBuf> {
    if g.text("general.architecture") != Some("gemma4") { return None; }
    let want = g.int("gemma4.embedding_length");
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut list: Vec<_> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "gguf") && p.file_name().unwrap().to_string_lossy().contains("assistant")).collect();
    list.sort();
    list.into_iter().find(|p| gguf::Gguf::open(p).is_ok_and(|d| d.text("general.architecture") == Some("gemma4-assistant") && d.int("gemma4-assistant.embedding_length_out") == want))
}

fn pack_info(p: &strata::Pack) -> Result<()> {
    println!("Strata v1: {}, {:.2} GiB, {} tensores y {} expertos", p.name, p.bytes as f64 / (1u64 << 30) as f64, p.tensors.len(), p.experts.len());
    let mut kinds: HashMap<String, (usize, usize)> = HashMap::new();
    for t in p.tensors.values() { let e = kinds.entry(t.format.to_owned()).or_default(); e.0 += 1; e.1 += t.data.len(); }
    for x in &p.experts { let e = kinds.entry(format!("expertos {}/{}", x.up, x.down)).or_default(); e.0 += 1; e.1 += strata::Pack::expert_size(x); }
    let mut kinds: Vec<_> = kinds.into_iter().collect();
    kinds.sort();
    for (k, (n, b)) in kinds { println!("  {k:<14} {n:>5}, {:>6} MiB", b >> 20); }
    Ok(())
}

fn info(g: &gguf::Gguf) -> Result<()> {
    println!("GGUF v{}, {:.2} GiB, {} tensores", g.version, g.bytes as f64 / (1u64 << 30) as f64, g.tensors.len());
    for k in &g.keys {
        let text = match &g.kv[k] {
            gguf::Value::Strs(v) => format!("[{} textos]", v.len()),
            gguf::Value::Ints(v) if v.len() > 16 => format!("[{} enteros]", v.len()),
            gguf::Value::Floats(v) if v.len() > 16 => format!("[{} reales]", v.len()),
            gguf::Value::Str(s) => format!("{:?}", s.chars().take(80).collect::<String>()),
            v => format!("{v:?}"),
        };
        println!("  {k} = {text}");
    }
    let mut kinds: HashMap<u32, (usize, usize)> = HashMap::new();
    for t in g.tensors.values() { let e = kinds.entry(t.kind).or_default(); e.0 += 1; e.1 += t.data.len(); }
    let mut kinds: Vec<_> = kinds.into_iter().collect();
    kinds.sort();
    for (k, (n, b)) in kinds { println!("  {:<8} {n:>5} tensores, {:>6} MiB", quant::layout(k)?.2, b >> 20); }
    let arch = g.text("general.architecture").unwrap_or("?");
    println!("Arquitectura {arch}: {}", if model::SUPPORTED.contains(&arch) { "admitida" } else { "el archivo se lee, pero el motor aún no la ejecuta" });
    Ok(())
}

/// Como llama-bench: lectura de pp tokens y escritura de tg, sin borrador.
fn speed(mut e: Box<dyn Lm>, text: &[u32], pp: usize, tg: usize, repeat: usize, batch: usize) -> Result<()> {
    let vocab = e.vocab() as u32;
    // Con un texto, sus tokens: en un modelo de expertos la velocidad depende de cuáles se usan.
    let ids: Vec<u32> = (0..pp.max(1)).map(|i| if text.is_empty() { ((i as u32).wrapping_mul(7919) + 1000) % vocab } else { text[i % text.len()] }).collect();
    let (mut read, mut write) = (vec![], vec![]);
    for r in 0..=repeat {
        // La primera vuelta calienta cachés y relojes y no cuenta.
        e.rewind(0)?;
        let t = Instant::now();
        for (i, c) in ids.chunks(batch).enumerate() { e.eval(c, ((i + 1) * batch >= ids.len()) as usize)?; }
        let mut id = e.greedy(1)?[0].id;
        let a = t.elapsed().as_secs_f64();
        if r == repeat { e.gpu().print_profile(&format!("Lectura de {pp} tokens")); } else { e.gpu().clear_profile(); }
        let t = Instant::now();
        for _ in 0..tg { e.eval(&[id], 1)?; id = e.greedy(1)?[0].id; }
        let b = t.elapsed().as_secs_f64();
        if r == repeat { e.gpu().print_profile(&format!("Escritura de {tg} tokens")); } else { e.gpu().clear_profile(); }
        if r > 0 { read.push(pp as f64 / a); write.push(tg as f64 / b); }
    }
    let stat = |v: &[f64]| { let m = v.iter().sum::<f64>() / v.len() as f64; (round(m), round((v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt())) };
    let ((a, da), (b, db)) = (stat(&read), stat(&write));
    if let Some(r) = e.report() { eprintln!("{r}"); }
    println!("{}", json!({"gpu": e.gpu().name, "pp": pp, "pp_tps": a, "pp_dev": da, "tg": tg, "tg_tps": b, "tg_dev": db}));
    Ok(())
}
