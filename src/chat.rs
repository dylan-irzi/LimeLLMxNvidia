//! Plantilla de chat del propio GGUF (Jinja).
use crate::{gguf::Gguf, tokenizer::Tokenizer};
use anyhow::{Context, Result};
use minijinja::{context, Environment, Error, ErrorKind};

/// La conversación en tokens: usuario y modelo por turnos, y acaba en el usuario. Cada texto se codifica
/// aparte: si contiene marcadores de control, el modelo los lee como texto normal.
pub fn prompt(g: &Gguf, tok: &Tokenizer, system: Option<&str>, turns: &[String], think: bool) -> Result<Vec<u32>> {
    let Some(template) = g.text("tokenizer.chat_template") else {
        let mut v: Vec<u32> = tok.bos.filter(|_| tok.add_bos).into_iter().collect();
        v.extend(tok.encode(&turns.join("\n"), false));
        return Ok(v);
    };
    let text = |id: Option<u32>| id.map_or("", |i| tok.text[i as usize]);
    let mut env = Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", |m: String| -> Result<String, Error> { Err(Error::new(ErrorKind::InvalidOperation, m)) });
    // `generation` solo marca para el entrenamiento lo que escribe el modelo: aquí es un bloque sin efecto.
    let template = ["{%- ", "{% "].iter().fold(template.to_owned(), |t, open| {
        t.replace(&format!("{open}generation "), &format!("{open}if true ")).replace(&format!("{open}generation-"), &format!("{open}if true -"))
            .replace(&format!("{open}endgeneration "), &format!("{open}endif ")).replace(&format!("{open}endgeneration-"), &format!("{open}endif -"))
    });
    env.add_template_owned("chat", template).context("Plantilla de chat no compatible")?;
    // Cada texto se sustituye por una marca, que se cambia por sus tokens después de aplicar la plantilla.
    let texts: Vec<&str> = system.into_iter().chain(turns.iter().map(String::as_str)).collect();
    let mark = |i: usize| format!("\u{F8F1}{i}\u{F8F2}");
    let first = system.is_some() as usize;
    let messages: Vec<_> = (0..texts.len()).map(|i| {
        let role = if i < first { "system" } else if (i - first) % 2 == 0 { "user" } else { "assistant" };
        context! { role, content => mark(i) }
    }).collect();
    let out = env.get_template("chat")?.render(context! {
        messages, add_generation_prompt => true, enable_thinking => think,
        bos_token => text(tok.bos), eos_token => text(tok.eos),
    }).context("La plantilla de chat ha fallado")?;
    let mut v: Vec<u32> = tok.bos.filter(|_| tok.add_bos && !out.starts_with(text(tok.bos))).into_iter().collect();
    let mut rest = out.as_str();
    while let Some((at, i)) = (0..texts.len()).filter_map(|i| rest.find(&mark(i)).map(|at| (at, i))).min() {
        v.extend(tok.encode(&rest[..at], true));
        v.extend(tok.encode(texts[i], false));
        rest = &rest[at + mark(i).len()..];
    }
    v.extend(tok.encode(rest, true));
    Ok(v)
}
