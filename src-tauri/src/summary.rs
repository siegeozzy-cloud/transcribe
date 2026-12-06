//! AI summaries with a local LLM through Ollama (free, runs on the user's computer, works offline
//! once the model is downloaded). Long transcripts are summarised part by part first, so any
//! length fits the model's context window.

use anyhow::{Result, anyhow, bail};
use futures_util::StreamExt;
use serde::Serialize;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::align::Segment;
use crate::db::Names;

/// 127.0.0.1 rather than "localhost": on Windows "localhost" may try IPv6 first, where Ollama
/// isn't listening, which makes every request slow or fail.
pub const DEFAULT_URL: &str = "http://127.0.0.1:11434";
/// Context window requested from Ollama (its default is too small for transcripts).
const NUM_CTX: u32 = 8192;
/// Transcript text per request, in estimated tokens; leaves room for instructions and the answer.
const CHUNK_TOKENS: usize = 5000;

#[derive(Serialize, Debug)]
pub struct Status {
    pub running: bool,
    pub version: Option<String>,
    pub models: Vec<LocalModel>,
}

#[derive(Serialize, Debug, Clone)]
pub struct LocalModel {
    pub name: String,
    pub size: u64,
}

#[derive(Serialize, Clone, Debug)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Event {
    /// Taking notes on part `part` of `parts` (long transcripts only).
    Reading { part: usize, parts: usize },
    /// Writing the final summary; `text` is the next piece of it.
    Token { text: String },
}

#[derive(Serialize, Clone, Debug)]
pub struct PullProgress {
    pub status: String,
    pub completed: u64,
    pub total: u64,
}

pub fn normalize_url(url: &str) -> Result<String> {
    let u = url.trim().trim_end_matches('/');
    let u = if u.is_empty() { DEFAULT_URL } else { u };
    if !(u.starts_with("http://") || u.starts_with("https://")) {
        bail!("The Ollama address must start with http:// or https://");
    }
    Ok(u.to_string())
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().connect_timeout(Duration::from_secs(3)).build().expect("http client")
}

/// Ollama replies `{"error": "..."}` on failure.
async fn check(resp: reqwest::Response) -> Result<reqwest::Response> {
    if resp.status().is_success() {
        return Ok(resp);
    }
    let code = resp.status();
    let body = resp.text().await.unwrap_or_default();
    let msg = serde_json::from_str::<Value>(&body)
        .ok()
        .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(str::to_string))
        .unwrap_or_else(|| format!("Ollama returned {code}"));
    if msg.contains("not found") {
        bail!("{msg}. Download the model first (Settings → AI summary).");
    }
    bail!("{msg}")
}

fn connect_error(e: reqwest::Error, base: &str) -> anyhow::Error {
    if e.is_connect() || e.is_timeout() {
        anyhow!("Can't reach Ollama at {base}. Make sure Ollama is installed and running.")
    } else {
        anyhow!(e)
    }
}

async fn get_json(url: String) -> Result<Value> {
    let r = check(client().get(url).timeout(Duration::from_secs(5)).send().await?).await?;
    Ok(serde_json::from_slice(&r.bytes().await?)?)
}

pub async fn status(base: &str) -> Result<Status> {
    let base = normalize_url(base)?;
    let Ok(v) = get_json(format!("{base}/api/version")).await else {
        return Ok(Status { running: false, version: None, models: vec![] });
    };
    let tags = get_json(format!("{base}/api/tags")).await?;
    let mut models: Vec<LocalModel> = tags["models"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|m| Some(LocalModel { name: m["name"].as_str()?.to_string(), size: m["size"].as_u64().unwrap_or(0) }))
                .collect()
        })
        .unwrap_or_default();
    models.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(Status { running: true, version: v["version"].as_str().map(str::to_string), models })
}

/// Reads Ollama's newline-delimited JSON stream. Checks `cancel` even while waiting for the
/// first byte (loading a model can take a while); dropping the response stops Ollama's work.
async fn read_stream(resp: reqwest::Response, cancel: &AtomicBool, mut on: impl FnMut(Value) -> Result<()>) -> Result<()> {
    let mut stream = resp.bytes_stream();
    let mut buf: Vec<u8> = Vec::new();
    let handle = |line: &[u8], on: &mut dyn FnMut(Value) -> Result<()>| -> Result<()> {
        let line = line.trim_ascii();
        if line.is_empty() {
            return Ok(());
        }
        let v: Value = serde_json::from_slice(line)?;
        if let Some(e) = v.get("error").and_then(|e| e.as_str()) {
            bail!("Ollama: {e}");
        }
        on(v)
    };
    loop {
        let next = tokio::select! {
            n = stream.next() => n,
            _ = tokio::time::sleep(Duration::from_millis(200)) => {
                if cancel.load(Ordering::Relaxed) { bail!("Cancelled.") }
                continue;
            }
        };
        if cancel.load(Ordering::Relaxed) {
            bail!("Cancelled.");
        }
        let Some(chunk) = next else { break };
        buf.extend_from_slice(&chunk?);
        while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = buf.drain(..=pos).collect();
            handle(&line, &mut on)?;
        }
    }
    handle(&buf, &mut on)
}

/// Downloads a model into Ollama (`ollama pull`).
pub async fn pull(base: &str, model: &str, cancel: &AtomicBool, mut on: impl FnMut(PullProgress)) -> Result<()> {
    let base = normalize_url(base)?;
    let resp = client()
        .post(format!("{base}/api/pull"))
        .body(json!({ "model": model, "stream": true }).to_string())
        .send()
        .await
        .map_err(|e| connect_error(e, &base))?;
    let mut ok = false;
    read_stream(check(resp).await?, cancel, |v| {
        let status = v["status"].as_str().unwrap_or("").to_string();
        ok |= status == "success";
        on(PullProgress { status, completed: v["completed"].as_u64().unwrap_or(0), total: v["total"].as_u64().unwrap_or(0) });
        Ok(())
    })
    .await?;
    if !ok {
        bail!("The download stopped before it finished. Try again.");
    }
    Ok(())
}

async fn chat(base: &str, model: &str, prompt: &str, cancel: &AtomicBool, mut on_token: impl FnMut(&str)) -> Result<String> {
    let body = json!({
        "model": model,
        "messages": [{ "role": "system", "content": SYSTEM }, { "role": "user", "content": prompt }],
        "stream": true,
        "options": { "num_ctx": NUM_CTX, "temperature": 0.2 },
    });
    let resp = client()
        .post(format!("{base}/api/chat"))
        .body(body.to_string())
        .send()
        .await
        .map_err(|e| connect_error(e, base))?;
    let mut out = String::new();
    read_stream(check(resp).await?, cancel, |v| {
        // reasoning models send their thinking in a separate field; only the answer is kept
        if let Some(t) = v["message"]["content"].as_str().filter(|t| !t.is_empty()) {
            out.push_str(t);
            on_token(t);
        }
        Ok(())
    })
    .await?;
    Ok(strip_thinking(&out))
}

/// Some models still inline their reasoning as <think>…</think>.
fn strip_thinking(s: &str) -> String {
    let mut out = s.to_string();
    while let (Some(a), Some(b)) = (out.find("<think>"), out.find("</think>")) {
        if b < a {
            break;
        }
        out.replace_range(a..b + "</think>".len(), "");
    }
    out.trim().to_string()
}

// ----------------------------------------------------------------------------- prompting

const SYSTEM: &str = "You summarize transcripts of meetings, interviews and conversations accurately. \
Transcripts may mix English with Tagalog (Taglish) or Hindi (Hinglish) and may contain transcription errors. \
Use only information stated in the transcript. Never invent names, numbers, dates or decisions. \
Refer to people by the speaker names given.";

fn language_instruction(lang: &str) -> &'static str {
    match lang {
        "tl" => "Filipino (Tagalog); Taglish is fine",
        "hi" => "Hindi in Devanagari script; English terms may stay in English",
        "same" => "the main language spoken in the transcript (Taglish or Hinglish is fine)",
        _ => "English",
    }
}

const FORMAT: &str = "Use this Markdown format and leave out any section that would be empty:

## Summary
2–4 sentences: what the conversation was about and how it ended.

## Key points
- the main topics, facts and numbers discussed

## Decisions
- what was agreed

## Action items
- [ ] **Person**: task (deadline if one was mentioned)";

fn clock(sec: f64) -> String {
    let s = sec.max(0.0) as u64;
    if s >= 3600 { format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60) } else { format!("{}:{:02}", s / 60, s % 60) }
}

/// One line per paragraph: "[12:03] Maria: …".
pub fn transcript_lines(segments: &[Segment], names: &Names) -> Vec<String> {
    let name = |id: u32| names.get(&id).map(|n| n.trim()).filter(|n| !n.is_empty()).map(str::to_string).unwrap_or(format!("Speaker {}", id + 1));
    let mut lines: Vec<String> = Vec::new();
    let mut last: Option<u32> = None;
    for s in segments.iter().filter(|s| !s.text.trim().is_empty()) {
        if last == Some(s.speaker) {
            let l = lines.last_mut().expect("line exists");
            l.push(' ');
            l.push_str(s.text.trim());
        } else {
            lines.push(format!("[{}] {}: {}", clock(s.start), name(s.speaker), s.text.trim()));
        }
        last = Some(s.speaker);
    }
    lines
}

/// Conservative token estimate (Devanagari and other non-Latin text costs more per character).
fn tokens(s: &str) -> usize {
    let (ascii, other) = s.chars().fold((0, 0), |(a, o), c| if c.is_ascii() { (a + 1, o) } else { (a, o + 1) });
    ascii * 2 / 7 + other * 2 / 3 + 1
}

/// Groups lines into chunks under `budget` tokens; a single over-long line is split at spaces.
fn chunk(lines: &[String], budget: usize) -> Vec<String> {
    let mut pieces: Vec<String> = Vec::new();
    for l in lines {
        if tokens(l) <= budget {
            pieces.push(l.clone());
            continue;
        }
        let mut cur = String::new();
        for w in l.split(' ') {
            if !cur.is_empty() && tokens(&cur) + tokens(w) > budget {
                pieces.push(std::mem::take(&mut cur));
            }
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(w);
        }
        if !cur.is_empty() {
            pieces.push(cur);
        }
    }
    let mut chunks: Vec<String> = Vec::new();
    let mut cur = String::new();
    for p in pieces {
        if !cur.is_empty() && tokens(&cur) + tokens(&p) > budget {
            chunks.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push('\n');
        }
        cur.push_str(&p);
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

pub async fn summarize(
    base: &str,
    model: &str,
    title: &str,
    lines: &[String],
    lang: &str,
    cancel: &AtomicBool,
    mut on: impl FnMut(Event),
) -> Result<String> {
    let base = normalize_url(base)?;
    let language = language_instruction(lang);
    let mut chunks = chunk(lines, CHUNK_TOKENS);
    if chunks.is_empty() {
        bail!("This transcript has no text to summarize.");
    }
    let mut notes_mode = false;
    // Long transcripts: take notes on each part, then on the notes, until it all fits.
    while chunks.len() > 1 {
        let parts = chunks.len();
        let mut notes = Vec::with_capacity(parts);
        for (i, c) in chunks.iter().enumerate() {
            on(Event::Reading { part: i + 1, parts });
            let what = if notes_mode { "notes taken from a transcript" } else { "a transcript" };
            let prompt = format!(
                "This is part {} of {parts} of {what}. Write concise bullet-point notes in {language} of everything \
                 important in it: topics, facts, numbers, decisions, and tasks with who owns them. Keep speaker names \
                 and times. Notes only, no introduction.\n\nTitle: {title}\n\n{c}",
                i + 1
            );
            notes.push(chat(&base, model, &prompt, cancel, |_| {}).await?);
        }
        let next = chunk(&notes, CHUNK_TOKENS);
        if next.len() >= chunks.len() {
            // notes aren't getting shorter (very verbose model): summarize what fits
            chunks = vec![next.into_iter().next().unwrap_or_default()];
        } else {
            chunks = next;
        }
        notes_mode = true;
    }
    let source = if notes_mode { "notes taken from a long transcript" } else { "the transcript" };
    let prompt = format!(
        "Write a summary of {source} below, in {language}. {FORMAT}\n\nTitle: {title}\n\n{}",
        chunks[0]
    );
    let text = chat(&base, model, &prompt, cancel, |t| on(Event::Token { text: t.to_string() })).await?;
    if text.is_empty() {
        bail!("The model returned an empty summary. Try again or choose another model.");
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asr::Word;
    use std::io::{Read, Write};

    fn seg(speaker: u32, start: f64, text: &str) -> Segment {
        Segment { start, end: start + 1.0, text: text.into(), speaker, words: Vec::<Word>::new() }
    }

    #[test]
    fn lines_group_by_speaker_and_use_names() {
        let mut names = Names::new();
        names.insert(1, "Lekha".into());
        let l = transcript_lines(&[seg(0, 0.0, "Hi."), seg(0, 1.0, "Kumusta?"), seg(1, 3725.0, "ठीक है।"), seg(0, 3730.0, "  ")], &names);
        assert_eq!(l, vec!["[0:00] Speaker 1: Hi. Kumusta?", "[1:02:05] Lekha: ठीक है।"]);
    }

    #[test]
    fn chunking_respects_budget() {
        let lines: Vec<String> = (0..50).map(|i| format!("[0:{i:02}] A: {}", "word ".repeat(40))).collect();
        let chunks = chunk(&lines, 300);
        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|c| tokens(c) <= 300));
        assert_eq!(chunks.join("\n").matches("[0:").count(), 50, "nothing lost");
        // one very long paragraph is split too
        let long = chunk(&["x ".repeat(5000)], 300);
        assert!(long.len() > 1 && long.iter().all(|c| tokens(c) <= 300));
        assert!(tokens("मैं ठीक हूँ") > tokens("mai theek hoon"), "Devanagari costs more");
    }

    #[test]
    fn thinking_is_removed() {
        assert_eq!(strip_thinking("<think>hmm\nok</think>\n## Summary\nDone."), "## Summary\nDone.");
        assert_eq!(strip_thinking("plain"), "plain");
        assert_eq!(normalize_url(" http://127.0.0.1:11434/ ").unwrap(), "http://127.0.0.1:11434");
        assert!(normalize_url("127.0.0.1:11434").is_err());
    }

    /// Minimal HTTP server that replays canned Ollama responses, one per connection.
    fn fake_ollama(replies: Vec<(u16, String)>) -> (String, std::thread::JoinHandle<Vec<String>>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = format!("http://{}", listener.local_addr().unwrap());
        let h = std::thread::spawn(move || {
            let mut requests = Vec::new();
            for (code, body) in replies {
                let (mut s, _) = listener.accept().unwrap();
                let mut req = Vec::new();
                let mut buf = [0u8; 65536];
                // read headers + body (Content-Length)
                loop {
                    let n = s.read(&mut buf).unwrap();
                    req.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&req);
                    if let Some(end) = text.find("\r\n\r\n") {
                        let len = text
                            .lines()
                            .find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap()))
                            .unwrap_or(0);
                        if req.len() >= end + 4 + len {
                            break;
                        }
                    }
                    if n == 0 {
                        break;
                    }
                }
                requests.push(String::from_utf8_lossy(&req).to_string());
                let resp = format!("HTTP/1.1 {code} X\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                s.write_all(resp.as_bytes()).unwrap();
            }
            requests
        });
        (addr, h)
    }

    fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap()
    }

    #[test]
    fn talks_to_ollama() {
        let tokens = ["## Sum", "mary\nAll ", "good.", ""]
            .iter()
            .map(|t| json!({ "message": { "role": "assistant", "content": t }, "done": t.is_empty() }).to_string() + "\n")
            .collect::<String>();
        let (base, server) = fake_ollama(vec![
            (200, r#"{"version":"0.12.0"}"#.into()),
            (200, r#"{"models":[{"name":"qwen2.5:3b","size":5},{"name":"gemma3:4b","size":9}]}"#.into()),
            (200, tokens),
            (404, r#"{"error":"model 'nope' not found"}"#.into()),
        ]);
        let cancel = AtomicBool::new(false);
        rt().block_on(async {
            let s = status(&base).await.unwrap();
            assert!(s.running);
            assert_eq!(s.models.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), ["gemma3:4b", "qwen2.5:3b"]);

            let mut streamed = String::new();
            let lines = vec!["[0:00] Rishi: Ship on Friday.".to_string()];
            let out = summarize(&base, "gemma3:4b", "Standup", &lines, "en", &cancel, |e| {
                if let Event::Token { text } = e {
                    streamed.push_str(&text)
                }
            })
            .await
            .unwrap();
            assert_eq!(out, "## Summary\nAll good.");
            assert_eq!(streamed, out);

            let e = summarize(&base, "nope", "t", &lines, "en", &cancel, |_| {}).await.unwrap_err().to_string();
            assert!(e.contains("not found") && e.contains("Download the model"), "{e}");
        });
        let reqs = server.join().unwrap();
        assert!(reqs[2].starts_with("POST /api/chat"));
        assert!(reqs[2].contains("\"num_ctx\":8192") && reqs[2].contains("Ship on Friday."));
    }

    #[test]
    fn ollama_not_running() {
        // a port nothing listens on
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let base = format!("http://127.0.0.1:{port}");
        rt().block_on(async {
            assert!(!status(&base).await.unwrap().running);
            let e = summarize(&base, "m", "t", &["x".into()], "en", &AtomicBool::new(false), |_| {}).await.unwrap_err();
            assert!(e.to_string().contains("Make sure Ollama is installed and running"), "{e}");
        });
    }

    /// Real model check: OLLAMA_TEST_MODEL=gemma3:1b [OLLAMA_URL=..] [TEST_LINES_FILE=..]
    /// cargo test summary::tests::real -- --ignored --nocapture
    #[test]
    #[ignore]
    fn real() {
        let model = std::env::var("OLLAMA_TEST_MODEL").expect("OLLAMA_TEST_MODEL");
        let base = std::env::var("OLLAMA_URL").unwrap_or(DEFAULT_URL.into());
        let lines: Vec<String> = match std::env::var("TEST_LINES_FILE") {
            Ok(p) => std::fs::read_to_string(p).unwrap().lines().map(str::to_string).collect(),
            Err(_) => vec![
                "[0:00] Rishi: Good morning. Let's go through the release. The build is green.".into(),
                "[0:08] Maria: Kumusta! Tapos na yung testing, pero may isang bug pa sa login page.".into(),
                "[0:15] Lekha: मैं उस bug को कल तक fix कर दूँगी।".into(),
                "[0:21] Rishi: Great, so we ship on Friday. Maria, please update the release notes by Thursday.".into(),
            ],
        };
        let lang = std::env::var("TEST_SUMMARY_LANG").unwrap_or("en".into());
        let t = std::time::Instant::now();
        let out = rt()
            .block_on(summarize(&base, &model, "Release standup", &lines, &lang, &AtomicBool::new(false), |e| {
                if let Event::Reading { part, parts } = e {
                    eprintln!("reading {part}/{parts}");
                }
            }))
            .unwrap();
        eprintln!("{out}\n--- {:.1}s", t.elapsed().as_secs_f32());
    }
}
