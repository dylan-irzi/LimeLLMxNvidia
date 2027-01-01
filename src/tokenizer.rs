//! Tokenizadores del GGUF: SPM ("llama"), BPE de bytes ("gpt2") y el BPE de Gemma 4. Mismos pasos que llama.cpp.
use crate::gguf::Gguf;
use anyhow::{bail, ensure, Context, Result};
use fancy_regex::Regex;
use std::{cmp::Ordering, collections::{BinaryHeap, HashMap}};

const UNKNOWN: i64 = 2;
const CONTROL: i64 = 3;
const USER: i64 = 4;
const BYTE: i64 = 6;

enum Model {
    Spm { scores: Vec<f32>, prefix: bool },
    Gemma { ranks: Ranks },
    Bytes { ranks: Ranks, split: Vec<Regex>, whole: bool, map: [char; 256], back: HashMap<char, u8> },
}
type Ranks = HashMap<(&'static str, &'static str), u32>;

pub struct Tokenizer {
    pub text: Vec<&'static str>,
    kind: Vec<i64>,
    ids: HashMap<&'static str, u32>,
    special: Vec<u32>,
    bytes: [Option<u32>; 256],
    unknown: Option<u32>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub add_bos: bool,
    end: Vec<u32>,
    model: Model,
}

// Alfabetos de los pretokenizadores de DeepSeek.
const CASED: &str = "A-Za-z\u{B5}\u{C0}-\u{D6}\u{D8}-\u{F6}\u{F8}-\u{1BA}\u{1BC}-\u{1BF}\u{1C4}-\u{293}\u{295}-\u{2AF}\u{370}-\u{373}\u{376}\u{377}\u{37B}-\u{37D}\u{37F}\u{386}\u{388}-\u{38A}\u{38C}\u{38E}-\u{3A1}\u{3A3}-\u{3F5}\u{3F7}-\u{481}\u{48A}-\u{52F}\u{531}-\u{556}\u{10A0}-\u{10C5}\u{13A0}-\u{13F5}\u{13F8}-\u{13FD}\u{1C90}-\u{1CBA}\u{1CBD}-\u{1CBF}\u{1D00}-\u{1D2B}\u{1D6B}-\u{1D77}\u{1D79}-\u{1D9A}\u{1E00}-\u{1F15}\u{1F18}-\u{1F1D}\u{1F20}-\u{1F45}\u{1F48}-\u{1F4D}\u{1F50}-\u{1F57}\u{1F59}\u{1F5B}\u{1F5D}\u{1F5F}-\u{1F7D}\u{1F80}-\u{1FB4}\u{1FB6}-\u{1FBC}\u{1FBE}\u{1FC2}-\u{1FC4}\u{1FC6}-\u{1FCC}\u{1FD0}-\u{1FD3}\u{1FD6}-\u{1FDB}\u{1FE0}-\u{1FEC}\u{1FF2}-\u{1FF4}\u{1FF6}-\u{1FFC}\u{2102}\u{2107}\u{210A}-\u{2113}\u{2115}\u{2119}-\u{211D}\u{2124}\u{2126}\u{2128}\u{212A}-\u{212D}\u{212F}-\u{2134}\u{2139}\u{213C}-\u{213F}\u{2145}-\u{2149}\u{214E}\u{2183}\u{2184}\u{2C00}-\u{2C7B}\u{2C7E}-\u{2CE4}\u{2CEB}-\u{2CEE}\u{2CF2}\u{2CF3}\u{A640}-\u{A66D}\u{A680}-\u{A69B}\u{A722}-\u{A76F}\u{A771}-\u{A787}\u{A78B}-\u{A78E}\u{AB70}-\u{ABBF}\u{FB00}-\u{FB06}\u{FB13}-\u{FB17}\u{FF21}-\u{FF3A}\u{FF41}-\u{FF5A}\u{10400}-\u{1044F}\u{104B0}-\u{104D3}\u{104D8}-\u{104FB}\u{10C80}-\u{10CB2}\u{10CC0}-\u{10CF2}\u{118A0}-\u{118DF}\u{1E900}-\u{1E943}";
const MARKS: &str = "\\x21-\\x2F\\x3A-\\x7E\u{FF01}-\u{FF0F}\u{FF1A}-\u{FF5E}\u{2018}-\u{201F}\u{3000}-\u{3002}";
const OTHER: &str = "[\u{4E00}-\u{9FA5}\u{800}-\u{4E00}\u{AC00}-\u{D7FF}]+";
const SPACES: &str = r"|\s*[\r\n]+|\s+(?!\S)|\s+";
fn rules(pre: &str) -> Option<(Vec<String>, bool)> {
    let short = "(?i:'s|'t|'re|'ve|'m|'ll|'d)";
    let gpt2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)".to_owned();
    let common = |n: &str| format!(r"{short}|[^\r\n\p{{L}}\p{{N}}]?\p{{L}}+|{n}| ?[^\s\p{{L}}\p{{N}}]+[\r\n]*{SPACES}");
    Some(match pre {
        "llama3" | "llama-v3" | "llama-bpe" | "falcon3" => (vec![common(r"\p{N}{1,3}")], true),
        "smaug-bpe" | "dbrx" => (vec![common(r"\p{N}{1,3}")], false),
        "qwen2" | "deepseek-r1-qwen" | "stablelm2" => (vec![common(r"\p{N}")], false),
        "gpt-2" | "phi-2" | "jina-es" | "jina-de" | "mellum" | "a.x-4.0" => (vec![gpt2], false),
        "mpt" | "olmo" | "jais" | "trillion" | "granite-docling" | "exaone4" | "gigachat" | "jina-v2-es" | "jina-v2-de" => (vec![gpt2], false),
        "falcon" => (vec![r"[\p{P}$+<=>^~|`]+".into(), gpt2, "[0-9][0-9][0-9]".into()], false),
        "deepseek-coder" => (vec![r"[\r\n]".into(), r"\s?\p{L}+".into(), r"\s?\p{P}+".into(), OTHER.into(), r"\p{N}".into()], false),
        "deepseek-llm" => (vec![r"[\r\n]".into(), format!(r"\s?[{CASED}]+"), format!(r"\s?[{MARKS}]+"), r"\s+$".into(), OTHER.into(), r"\p{N}".into()], false),
        "qwen35" => (vec![[short, r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*", SPACES].concat()], false),
        "gpt-4o" | "llama4" | "kanana2" => {
            let (up, low) = (r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]", r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]");
            let head = r"[^\r\n\p{L}\p{N}]?";
            (vec![format!(r"{head}{up}*{low}+{short}?|{head}{up}+{low}*{short}?|\p{{N}}{{1,3}}| ?[^\s\p{{L}}\p{{N}}]+[\r\n/]*{SPACES}")], false)
        }
        "smollm" | "starcoder" | "refact" | "command-r" | "exaone" | "codeshell" | "minerva-7b" => (vec![r"\p{N}".into(), gpt2], false),
        "tekken" | "pixtral" => {
            let (up, low) = (r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]", r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]");
            let head = r"[^\r\n\p{L}\p{N}]?";
            (vec![format!(r"{head}{up}*{low}+|{head}{up}+{low}*|\p{{N}}| ?[^\s\p{{L}}\p{{N}}]+[\r\n/]*{SPACES}")], true)
        }
        _ => return None,
    })
}

impl Tokenizer {
    pub fn new(g: &Gguf) -> Result<Self> {
        let text = g.strings("tokenizer.ggml.tokens").context("El GGUF no trae vocabulario")?.clone();
        let name = g.text("tokenizer.ggml.model").context("Falta tokenizer.ggml.model")?;
        let mut kind = g.ints("tokenizer.ggml.token_type").cloned().unwrap_or_else(|| vec![1; text.len()]);
        ensure!(kind.len() == text.len(), "token_type no coincide con el vocabulario");
        let mut ids = HashMap::with_capacity(text.len());
        for (i, t) in text.iter().enumerate() {
            ids.entry(*t).or_insert(i as u32);
        }
        let ranks = || -> Result<Ranks> {
            let list = g.strings("tokenizer.ggml.merges").context("Faltan las fusiones del tokenizador")?;
            let mut m = HashMap::with_capacity(list.len());
            for (i, s) in list.iter().enumerate() {
                // El primer carácter puede ser el propio espacio.
                let skip = s.chars().next().map_or(0, char::len_utf8);
                let at = s[skip..].find(' ').context("Fusión no válida")? + skip;
                m.entry((&s[..at], &s[at + 1..])).or_insert(i as u32);
            }
            Ok(m)
        };
        let add_bos;
        let (mut default_bos, mut default_eos) = (None, None);
        let model = match name {
            "llama" => {
                add_bos = true;
                (default_bos, default_eos) = (Some(1), Some(2));
                let scores = g.floats("tokenizer.ggml.scores").context("Faltan las puntuaciones del tokenizador")?.clone();
                ensure!(scores.len() == text.len(), "scores no coincide con el vocabulario");
                Model::Spm { scores, prefix: g.int("tokenizer.ggml.add_space_prefix").unwrap_or(1) != 0 }
            }
            "gemma4" => {
                add_bos = true;
                Model::Gemma { ranks: ranks()? }
            }
            "gpt2" => {
                let pre = g.text("tokenizer.ggml.pre").unwrap_or("default");
                let (list, whole) = rules(pre).with_context(|| format!("Pretokenizador «{pre}» no admitido todavía"))?;
                add_bos = whole && pre != "tekken" && pre != "pixtral" || pre == "tekken";
                let mut map = ['\0'; 256];
                let mut extra = 256;
                for (b, c) in map.iter_mut().enumerate() {
                    *c = if matches!(b, 33..=126 | 161..=172 | 174..=255) { b as u8 as char } else { extra += 1; char::from_u32(extra - 1).unwrap() };
                }
                let back = map.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
                let split = list.iter().map(|r| Regex::new(r)).collect::<Result<_, _>>()?;
                Model::Bytes { ranks: ranks()?, split, whole, map, back }
            }
            _ => bail!("Tokenizador «{name}» no admitido todavía"),
        };
        let id = |k: &str| g.int(&format!("tokenizer.ggml.{k}_token_id")).filter(|&v| v >= 0 && (v as usize) < text.len()).map(|v| v as u32);
        let (bos, eos) = (id("bos").or(default_bos), id("eos").or(default_eos));
        let mut end: Vec<u32> = [eos, id("eot"), id("eom")].into_iter().flatten().collect();
        for t in ["<eos>", "<turn|>", "<|tool_response>", "<end_of_turn>", "<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "<|endoftext|>", "<|end|>", "<EOT>", "</s>"] {
            if let Some(&i) = ids.get(t) {
                if t == "</s>" && ids.contains_key("<|tool_response>") {
                    kind[i as usize] = 1; // en Gemma 4 es una etiqueta HTML
                    continue;
                }
                kind[i as usize] = CONTROL;
                end.push(i);
            }
        }
        end.sort();
        end.dedup();
        let mut special: Vec<u32> = (0..text.len() as u32).filter(|&i| matches!(kind[i as usize], UNKNOWN | CONTROL | USER) && !text[i as usize].is_empty()).collect();
        special.sort_by_key(|&i| std::cmp::Reverse(text[i as usize].len()));
        let bytes = std::array::from_fn(|b| ids.get(format!("<0x{b:02X}>").as_str()).copied());
        let add_bos = g.int("tokenizer.ggml.add_bos_token").map_or(add_bos, |v| v != 0) && bos.is_some();
        Ok(Self { unknown: id("unknown"), text, kind, ids, special, bytes, bos, eos, add_bos, end, model })
    }
    pub fn ends(&self, id: u32) -> bool {
        self.end.contains(&id)
    }

    /// `special`: reconoce en el texto los tokens de control. Con lo que escribe el usuario, no.
    pub fn encode(&self, input: &str, special: bool) -> Vec<u32> {
        enum Part<'a> { Token(u32), Text(&'a str) }
        let mut parts = if input.is_empty() { vec![] } else { vec![Part::Text(input)] };
        for &id in &self.special {
            if !special && self.kind[id as usize] != USER {
                continue;
            }
            let t = self.text[id as usize];
            if !parts.iter().any(|p| matches!(p, Part::Text(s) if s.contains(t))) {
                continue;
            }
            parts = parts.into_iter().flat_map(|p| match p {
                Part::Text(s) => {
                    let mut v = vec![];
                    for (i, piece) in s.split(t).enumerate() {
                        if i > 0 { v.push(Part::Token(id)); }
                        if !piece.is_empty() { v.push(Part::Text(piece)); }
                    }
                    v
                }
                p => vec![p],
            }).collect();
        }
        let mut out = vec![];
        let mut after_token = true;
        for p in parts {
            match p {
                Part::Token(i) => { out.push(i); after_token = true; }
                Part::Text(s) => { self.fragment(s, after_token, &mut out); after_token = false; }
            }
        }
        out
    }
    fn fragment(&self, s: &str, first: bool, out: &mut Vec<u32>) {
        match &self.model {
            Model::Spm { scores, prefix } => {
                let s = format!("{}{s}", if *prefix && first { " " } else { "" }).replace(' ', "▁");
                let rank = |a: &str, _: &str, both: &str| {
                    let _ = a;
                    self.ids.get(both).map(|&i| -scores[i as usize])
                };
                for t in merge(&s, rank) { self.emit(t, out); }
            }
            Model::Gemma { ranks } => {
                let s = s.replace(' ', "▁");
                let mut rest = s.as_str();
                while !rest.is_empty() {
                    let line = rest.starts_with('\n');
                    let end = rest.find(|c| (c == '\n') != line).unwrap_or(rest.len());
                    let (piece, tail) = rest.split_at(end);
                    rest = tail;
                    match self.ids.get(piece) {
                        Some(&id) if line => out.push(id),
                        _ => for t in merge(piece, |a, b, _| ranks.get(&(a, b)).map(|&r| r as f32)) { self.emit(t, out); },
                    }
                }
            }
            Model::Bytes { ranks, split, whole, map, .. } => {
                let mut words = vec![s];
                for r in split {
                    words = words.into_iter().flat_map(|w| cut(r, w)).collect();
                }
                for w in words {
                    let w: String = w.bytes().map(|b| map[b as usize]).collect();
                    if *whole { if let Some(&id) = self.ids.get(w.as_str()) { out.push(id); continue; } }
                    for t in merge(&w, |a, b, _| ranks.get(&(a, b)).map(|&r| r as f32)) {
                        match self.ids.get(t) {
                            Some(&i) => out.push(i),
                            None => for c in t.chars() { out.extend(self.ids.get(c.encode_utf8(&mut [0; 4]) as &str)); },
                        }
                    }
                }
            }
        }
    }
    fn emit(&self, t: &str, out: &mut Vec<u32>) {
        match self.ids.get(t) {
            Some(&i) => out.push(i),
            None => out.extend(t.bytes().filter_map(|b| self.bytes[b as usize].or(self.unknown))),
        }
    }
    pub fn decode(&self, id: u32) -> Vec<u8> {
        let t = self.text[id as usize];
        match self.kind[id as usize] {
            CONTROL | UNKNOWN => vec![],
            BYTE => u8::from_str_radix(t.get(3..5).unwrap_or(""), 16).map_or(vec![], |b| vec![b]),
            USER => t.replace('▁', " ").into_bytes(),
            _ => match &self.model {
                Model::Bytes { back, .. } => t.chars().filter_map(|c| back.get(&c).copied()).collect(),
                _ => t.replace('▁', " ").into_bytes(),
            },
        }
    }
}

fn cut<'a>(r: &Regex, s: &'a str) -> Vec<&'a str> {
    let (mut v, mut at) = (vec![], 0);
    for m in r.find_iter(s).flatten() {
        if m.start() > at { v.push(&s[at..m.start()]); }
        if m.end() > m.start() { v.push(&s[m.start()..m.end()]); }
        at = m.end();
    }
    if at < s.len() { v.push(&s[at..]); }
    v
}

#[derive(PartialEq)]
struct Pair { rank: f32, left: usize, mid: usize, end: usize }
impl Eq for Pair {}
impl Ord for Pair {
    fn cmp(&self, o: &Self) -> Ordering {
        o.rank.total_cmp(&self.rank).then(o.left.cmp(&self.left))
    }
}
impl PartialOrd for Pair {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) }
}
/// Fusiona parejas vecinas por rango, de menor a mayor y de izquierda a derecha.
fn merge<'a>(s: &'a str, rank: impl Fn(&str, &str, &str) -> Option<f32>) -> Vec<&'a str> {
    // Símbolos identificados por su byte inicial: next[i] es donde acaba el símbolo que empieza en i.
    const GONE: usize = usize::MAX;
    let n = s.len();
    let (mut next, mut prev) = (vec![GONE; n + 1], vec![GONE; n + 1]);
    for (i, c) in s.char_indices() {
        next[i] = i + c.len_utf8();
        prev[i + c.len_utf8()] = i;
    }
    let mut heap = BinaryHeap::new();
    let pair = |i: usize, next: &[usize]| {
        let j = next[i];
        if j >= n { return None; }
        let k = next[j];
        rank(&s[i..j], &s[j..k], &s[i..k]).map(|rank| Pair { rank, left: i, mid: j, end: k })
    };
    for (i, _) in s.char_indices() { heap.extend(pair(i, &next)); }
    while let Some(p) = heap.pop() {
        if next[p.left] != p.mid || next[p.mid] != p.end { continue; }
        next[p.left] = p.end;
        next[p.mid] = GONE;
        prev[p.end] = p.left;
        if p.left > 0 { heap.extend(pair(prev[p.left], &next)); }
        heap.extend(pair(p.left, &next));
    }
    let (mut v, mut i) = (vec![], 0);
    while i < n { v.push(&s[i..next[i]]); i = next[i]; }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn merges_by_rank_then_left() {
        let rank = |a: &str, b: &str, _: &str| match (a, b) { ("a", "a") => Some(1.), ("aa", "b") => Some(0.), _ => None };
        assert_eq!(merge("aaab", rank), ["aa", "a", "b"]);
        assert_eq!(merge("aab", rank), ["aab"]);
        assert_eq!(merge("", rank), [""; 0]);
    }
    #[test]
    fn words() {
        let (r, _) = rules("llama-bpe").unwrap();
        let r = Regex::new(&r[0]).unwrap();
        assert_eq!(cut(&r, "It's 12345  ok\n\n x"), ["It", "'s", " ", "123", "45", " ", " ok", "\n\n", " x"]);
    }
}
