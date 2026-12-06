mod align;
mod asr;
mod audio;
mod db;
mod diarize;
mod models;
mod summary;
mod voice;

use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager, State};

use db::{Db, Names};

type CmdResult<T> = Result<T, String>;

fn err(e: impl std::fmt::Display) -> String {
    format!("{e:#}")
}

#[derive(Default)]
struct AppState {
    engine: asr::Engine,
    cancel: Arc<AtomicBool>,
    busy: AtomicBool,
    /// Decoded audio of the most recently used file. Naming speakers right after a
    /// transcription (which recomputes voiceprints) then doesn't decode the file again.
    audio_cache: Mutex<Option<(String, Arc<Vec<f32>>)>>,
    summary_cancel: Arc<AtomicBool>,
    summary_busy: AtomicBool,
    pull_cancel: Arc<AtomicBool>,
}

/// Clears a busy flag however the job ends.
struct BusyGuard<'a>(&'a AtomicBool);
impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl AppState {
    fn cached_audio(&self, path: &str) -> Option<Arc<Vec<f32>>> {
        let c = self.audio_cache.lock().unwrap_or_else(|e| e.into_inner());
        c.as_ref().filter(|(p, _)| p == path).map(|(_, a)| a.clone())
    }
    fn load_audio(&self, path: &str) -> anyhow::Result<Arc<Vec<f32>>> {
        if let Some(a) = self.cached_audio(path) {
            return Ok(a);
        }
        let a = Arc::new(audio::load_16k_mono(Path::new(path), &AtomicBool::new(false))?);
        *self.audio_cache.lock().unwrap_or_else(|e| e.into_inner()) = Some((path.to_string(), a.clone()));
        Ok(a)
    }
}

/// Progress for the whole job. `speakers` is -1 when speaker detection isn't running.
#[derive(Serialize, Clone)]
struct Progress {
    stage: &'static str,
    percent: i32,
    transcribe: i32,
    speakers: i32,
}

#[derive(Clone)]
struct Reporter {
    app: AppHandle,
    stage: Arc<Mutex<&'static str>>,
    transcribe: Arc<AtomicI32>,
    speakers: Arc<AtomicI32>,
}

impl Reporter {
    fn new(app: AppHandle) -> Self {
        Self {
            app,
            stage: Arc::new(Mutex::new("preparing")),
            transcribe: Arc::new(AtomicI32::new(0)),
            speakers: Arc::new(AtomicI32::new(-1)),
        }
    }
    fn stage(&self, stage: &'static str, percent: i32) {
        *self.stage.lock().unwrap() = stage;
        self.emit(percent);
    }
    fn emit(&self, percent: i32) {
        let stage = *self.stage.lock().unwrap();
        let _ = self.app.emit(
            "transcribe-progress",
            Progress {
                stage,
                percent,
                transcribe: self.transcribe.load(Ordering::Relaxed),
                speakers: self.speakers.load(Ordering::Relaxed),
            },
        );
    }
    /// Only emits when the value actually changes (diarization reports thousands of chunks).
    fn set(&self, which: &AtomicI32, v: i32) {
        if which.swap(v, Ordering::Relaxed) != v {
            self.emit(v);
        }
    }
}

#[derive(Serialize)]
struct Finished {
    transcript: db::Stored,
    warnings: Vec<String>,
}

// ------------------------------------------------------------------------------------ models

#[tauri::command]
fn list_models(app: AppHandle) -> CmdResult<Vec<models::ModelInfo>> {
    models::list(&app).map_err(err)
}

#[tauri::command]
async fn download_model(app: AppHandle, id: String) -> CmdResult<()> {
    models::download_whisper(&app, &id).await.map_err(err)
}

// ------------------------------------------------------------------------------- transcribe

#[tauri::command]
fn cancel_transcription(state: State<'_, AppState>) {
    state.cancel.store(true, Ordering::Relaxed);
}

/// `num_speakers`: 0 = detect automatically, 1 = skip speaker detection, N = exactly N.
#[tauri::command]
async fn transcribe_file(
    app: AppHandle,
    state: State<'_, AppState>,
    path: String,
    model: String,
    language: String,
    vocabulary: Option<String>,
    num_speakers: u32,
) -> CmdResult<Finished> {
    if state.busy.swap(true, Ordering::SeqCst) {
        return Err("A transcription is already running.".into());
    }
    state.cancel.store(false, Ordering::SeqCst);
    let result = run_job(&app, &state, path, model, language, vocabulary, num_speakers).await;
    state.busy.store(false, Ordering::SeqCst);
    result.map_err(|e| if state.cancel.load(Ordering::SeqCst) { "Cancelled.".to_string() } else { err(e) })
}

async fn run_job(
    app: &AppHandle,
    state: &State<'_, AppState>,
    path: String,
    model: String,
    language: String,
    vocabulary: Option<String>,
    num_speakers: u32,
) -> anyhow::Result<Finished> {
    let def = models::find(&model)?;
    let model_path = models::model_path(app, &model)?;
    if !model_path.exists() {
        anyhow::bail!("The model '{}' isn't downloaded yet.", def.label);
    }
    let dir = models::models_dir(app)?;
    let rep = Reporter::new(app.clone());

    rep.stage("preparing", 0);
    let r = rep.clone();
    models::ensure_helpers(&dir, move |p| r.emit(p)).await?;

    let cancel = state.cancel.clone();
    let app2 = app.clone();
    tauri::async_runtime::spawn_blocking(move || -> anyhow::Result<Finished> {
        let st = app2.state::<AppState>();
        let db = app2.state::<Db>();
        let engine = &st.engine;
        let mut warnings = Vec::new();
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);

        rep.stage("decoding", 0);
        let samples = Arc::new(audio::load_16k_mono(&PathBuf::from(&path), &cancel)?);
        let duration = samples.len() as f64 / audio::SAMPLE_RATE as f64;

        let regions = asr::speech_regions(&models::helper_path(&dir, &models::VAD), &samples)?;
        if regions.is_empty() {
            anyhow::bail!("No speech was found in this file.");
        }

        // Speaker detection (CPU) runs in parallel with Whisper (GPU when available).
        let diar = (num_speakers != 1).then(|| {
            rep.speakers.store(0, Ordering::Relaxed);
            let (samples, rep, dir) = (samples.clone(), rep.clone(), dir.clone());
            std::thread::spawn(move || {
                let opts = diarize::Options {
                    num_speakers: (num_speakers >= 2).then_some(num_speakers),
                    threads: (cores / 2).clamp(1, 4) as i32,
                };
                let res = diarize::diarize(
                    &models::helper_path(&dir, &models::SEGMENTATION),
                    &models::helper_path(&dir, &models::EMBEDDING),
                    &samples,
                    &opts,
                    |p| rep.set(&rep.speakers, p),
                );
                rep.set(&rep.speakers, 100);
                res
            })
        });

        rep.stage("transcribing", 0);
        let (packed, map) = asr::pack(&samples, &regions);
        let req = asr::Request {
            model: &model_path,
            family: def.family,
            language: &language,
            vocabulary: vocabulary.as_deref(),
            vad_model: Some(&models::helper_path(&dir, &models::VAD)),
        };
        let r = rep.clone();
        let out = asr::transcribe(engine, &req, &packed, &map, cancel.clone(), move |p| {
            r.set(&r.transcribe, p)
        })?;
        drop(packed);
        rep.set(&rep.transcribe, 100);

        let turns = match diar {
            None => Vec::new(),
            Some(handle) => {
                rep.stage("speakers", rep.speakers.load(Ordering::Relaxed));
                // Diarization can't be interrupted mid-way; on cancel we just stop waiting.
                while !handle.is_finished() {
                    if cancel.load(Ordering::Relaxed) {
                        anyhow::bail!("cancelled");
                    }
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                match handle.join() {
                    Ok(Ok(t)) => t,
                    Ok(Err(e)) => {
                        warnings.push(format!("Speaker detection failed, showing one speaker: {e:#}"));
                        Vec::new()
                    }
                    Err(_) => {
                        warnings.push("Speaker detection crashed, showing one speaker.".into());
                        Vec::new()
                    }
                }
            }
        };
        let segments = align::assign(out.segments, &turns);
        if segments.is_empty() {
            anyhow::bail!("No words were recognised. Try another language setting or a larger model.");
        }

        // Phase 4: voiceprints + recognising people we've met before.
        rep.stage("voices", 0);
        let (prints, recognised) = match voice::Extractor::new(
            &models::helper_path(&dir, &models::EMBEDDING),
            cores.clamp(1, 4) as i32,
        ) {
            Ok(ex) => {
                let prints = voice::speaker_prints(&ex, &samples, &segments);
                let rec = db
                    .known_people()
                    .map(|known| voice::recognise(&prints, &known, voice::MATCH_THRESHOLD))
                    .unwrap_or_default();
                (prints, rec)
            }
            Err(e) => {
                warnings.push(format!("Voice recognition unavailable: {e:#}"));
                Default::default()
            }
        };
        let mut names = Names::new();
        let ids: Vec<i64> = recognised.iter().map(|r| r.person_id).collect();
        for (pid, name) in db.person_names(&ids)? {
            for r in recognised.iter().filter(|r| r.person_id == pid) {
                names.insert(r.speaker, name.clone());
            }
        }

        let title = Path::new(&path).file_stem().map_or("Untitled".into(), |s| s.to_string_lossy().into_owned());
        let mut prints: Vec<(u32, Vec<f32>)> = prints.into_iter().collect();
        prints.sort_by_key(|p| p.0);
        let links: Vec<(u32, i64, f32)> = recognised.iter().map(|r| (r.speaker, r.person_id, r.score)).collect();
        let id = db.insert(
            &db::NewTranscript {
                title: &title,
                file: &path,
                duration,
                language: &out.language,
                model: &model,
                segments: &segments,
                names: &names,
            },
            &prints,
            &links,
        )?;
        *st.audio_cache.lock().unwrap_or_else(|e| e.into_inner()) = Some((path.clone(), samples));
        rep.stage("done", 100);
        Ok(Finished { transcript: db.get(id)?, warnings })
    })
    .await
    .map_err(|e| anyhow::anyhow!("internal error: {e}"))?
}

// ---------------------------------------------------------------------------------- library

#[tauri::command]
fn list_transcripts(db: State<'_, Db>) -> CmdResult<Vec<db::Summary>> {
    db.list().map_err(err)
}

#[tauri::command]
fn get_transcript(db: State<'_, Db>, id: i64) -> CmdResult<db::Stored> {
    db.get(id).map_err(err)
}

#[tauri::command]
fn save_transcript(db: State<'_, Db>, id: i64, title: String, segments: Vec<align::Segment>, names: Names) -> CmdResult<i64> {
    db.save(id, &title, &segments, &names).map_err(err)
}

#[tauri::command]
fn delete_transcript(app: AppHandle, db: State<'_, Db>, id: i64) -> CmdResult<()> {
    db.delete(id).map_err(err)?;
    if let Ok(p) = playback_copy_path(&app, id) {
        std::fs::remove_file(p).ok();
    }
    Ok(())
}

#[tauri::command]
fn search(db: State<'_, Db>, query: String) -> CmdResult<Vec<db::Hit>> {
    db.search(&query).map_err(err)
}

#[tauri::command]
fn relink_file(db: State<'_, Db>, id: i64, path: String) -> CmdResult<()> {
    if !Path::new(&path).is_file() {
        return Err("That file doesn't exist.".into());
    }
    db.set_file(id, &path).map_err(err)
}

/// Writes an export (TXT/SRT/VTT) to a path the user picked in the save dialog.
#[tauri::command]
fn save_text(path: String, contents: String) -> CmdResult<()> {
    std::fs::write(path, contents).map_err(err)
}

// --------------------------------------------------------------------------------- playback

#[derive(Serialize)]
struct Playback {
    path: String,
    exists: bool,
}

/// Lets the webview read exactly this one file through the asset protocol (the configured
/// scope is empty, so nothing else on disk is reachable).
#[tauri::command]
fn playback_source(app: AppHandle, db: State<'_, Db>, id: i64) -> CmdResult<Playback> {
    let path = db.get(id).map_err(err)?.file;
    let exists = Path::new(&path).is_file();
    if exists {
        app.asset_protocol_scope().allow_file(&path).map_err(err)?;
    }
    Ok(Playback { path, exists })
}

fn playback_copy_path(app: &AppHandle, id: i64) -> anyhow::Result<PathBuf> {
    Ok(app.path().app_cache_dir()?.join("playback").join(format!("{id}.wav")))
}

/// For formats the webview can't play (e.g. Opus, WMA, AVI): a 16 kHz WAV copy, cached.
#[tauri::command]
async fn playback_fallback(app: AppHandle, id: i64) -> CmdResult<String> {
    tauri::async_runtime::spawn_blocking(move || -> anyhow::Result<String> {
        let src = app.state::<Db>().get(id)?.file;
        let out = playback_copy_path(&app, id)?;
        let fresh = |o: &Path| -> Option<bool> {
            Some(o.metadata().ok()?.modified().ok()? >= Path::new(&src).metadata().ok()?.modified().ok()?)
        };
        if !fresh(&out).unwrap_or(false) {
            std::fs::create_dir_all(out.parent().unwrap())?;
            let samples = app.state::<AppState>().load_audio(&src)?;
            let tmp = out.with_extension("tmp");
            audio::write_wav(&tmp, &samples)?;
            std::fs::rename(&tmp, &out)?;
        }
        app.asset_protocol_scope().allow_file(&out)?;
        Ok(out.to_string_lossy().into_owned())
    })
    .await
    .map_err(err)?
    .map_err(err)
}

// ---------------------------------------------------------------------- AI summary (Phase 5)

#[tauri::command]
async fn ollama_status(url: String) -> CmdResult<summary::Status> {
    summary::status(&url).await.map_err(err)
}

/// Downloads a model into Ollama; progress arrives as `ollama-pull-progress` events.
#[tauri::command]
async fn ollama_pull(app: AppHandle, state: State<'_, AppState>, url: String, model: String) -> CmdResult<()> {
    let model = model.trim().to_string();
    if model.is_empty() {
        return Err("Enter a model name.".into());
    }
    state.pull_cancel.store(false, Ordering::Relaxed);
    let cancel = state.pull_cancel.clone();
    summary::pull(&url, &model, &cancel, |p| {
        let _ = app.emit("ollama-pull-progress", serde_json::json!({ "model": model, "status": p.status, "completed": p.completed, "total": p.total }));
    })
    .await
    .map_err(err)
}

#[tauri::command]
fn cancel_pull(state: State<'_, AppState>) {
    state.pull_cancel.store(true, Ordering::Relaxed);
}

/// Summarizes a saved transcript and stores the result. Progress and the text as it's written
/// arrive as `summary-progress` events.
#[tauri::command]
async fn summarize_transcript(
    app: AppHandle,
    state: State<'_, AppState>,
    db: State<'_, Db>,
    id: i64,
    url: String,
    model: String,
    language: String,
) -> CmdResult<db::SummaryInfo> {
    if state.summary_busy.swap(true, Ordering::AcqRel) {
        return Err("A summary is already being written. Wait for it to finish or stop it.".into());
    }
    let _busy = BusyGuard(&state.summary_busy);
    state.summary_cancel.store(false, Ordering::Relaxed);
    let t = db.get(id).map_err(err)?;
    let lines = summary::transcript_lines(&t.segments, &t.names);
    let cancel = state.summary_cancel.clone();
    let text = summary::summarize(&url, &model, &t.title, &lines, &language, &cancel, |e| {
        let _ = app.emit("summary-progress", serde_json::json!({ "id": id, "event": e }));
    })
    .await
    .map_err(err)?;
    let info = db::SummaryInfo {
        text,
        model,
        created_at: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0),
    };
    db.set_summary(id, Some(&info)).map_err(err)?;
    Ok(info)
}

#[tauri::command]
fn cancel_summary(state: State<'_, AppState>) {
    state.summary_cancel.store(true, Ordering::Relaxed);
}

#[tauri::command]
fn delete_summary(db: State<'_, Db>, id: i64) -> CmdResult<()> {
    db.set_summary(id, None).map_err(err)
}

// ------------------------------------------------------------------------ updates (Phase 5)

/// Where releases are published (see .github/workflows/release.yml). Forks: change this.
const RELEASES: &str = "https://github.com/siegeozzy-cloud/transcribe/releases/latest/download/";

#[derive(Serialize)]
struct UpdateInfo {
    version: String,
    current: String,
    notes: Option<String>,
    date: Option<String>,
}

#[cfg(desktop)]
#[derive(Default)]
struct PendingUpdate(Mutex<Option<tauri_plugin_updater::Update>>);

/// Each build updates from its own channel, so GPU builds stay GPU builds.
fn update_manifest() -> Option<&'static str> {
    if cfg!(feature = "cuda") {
        None
    } else if cfg!(feature = "vulkan") {
        Some("latest-gpu.json")
    } else {
        Some("latest.json")
    }
}

#[cfg(desktop)]
#[tauri::command]
async fn check_update(app: AppHandle, pending: State<'_, PendingUpdate>) -> CmdResult<Option<UpdateInfo>> {
    use tauri_plugin_updater::UpdaterExt;
    // TRANSCRIBE_UPDATE_URL: test a staged release before publishing it
    let url = match std::env::var("TRANSCRIBE_UPDATE_URL") {
        Ok(u) => u,
        Err(_) => format!("{RELEASES}{}", update_manifest().ok_or("Automatic updates aren't available for this build.")?),
    };
    let url = tauri::Url::parse(&url).map_err(err)?;
    let updater = app.updater_builder().endpoints(vec![url]).map_err(err)?.build().map_err(err)?;
    let found = updater.check().await.map_err(|e| format!("Couldn't check for updates: {e}"))?;
    let info = found.as_ref().map(|u| UpdateInfo {
        version: u.version.clone(),
        current: u.current_version.clone(),
        notes: u.body.clone(),
        date: u.date.map(|d| d.to_string()),
    });
    *pending.0.lock().unwrap_or_else(|e| e.into_inner()) = found;
    Ok(info)
}

/// Downloads and installs the update found by `check_update`, then restarts the app.
/// Progress arrives as `update-progress` events.
#[cfg(desktop)]
#[tauri::command]
async fn install_update(app: AppHandle, pending: State<'_, PendingUpdate>) -> CmdResult<()> {
    let update = pending.0.lock().unwrap_or_else(|e| e.into_inner()).take().ok_or("Check for updates first.")?;
    let mut downloaded = 0u64;
    update
        .download_and_install(
            |chunk, total| {
                downloaded += chunk as u64;
                let _ = app.emit("update-progress", serde_json::json!({ "downloaded": downloaded, "total": total }));
            },
            || {},
        )
        .await
        .map_err(|e| format!("The update couldn't be installed: {e}"))?;
    app.restart()
}

// ------------------------------------------------------------------------- people (Phase 4)

#[tauri::command]
fn list_people(db: State<'_, Db>) -> CmdResult<Vec<db::Person>> {
    db.people().map_err(err)
}

#[tauri::command]
fn rename_person(db: State<'_, Db>, id: i64, name: String) -> CmdResult<()> {
    db.rename_person(id, &name).map_err(err)
}

#[tauri::command]
fn delete_person(db: State<'_, Db>, id: i64) -> CmdResult<()> {
    db.delete_person(id).map_err(err)
}

/// Names a speaker and remembers their voice for future recordings. The voiceprint is
/// recomputed from the speaker's *current* sentences (after the user's fixes) when the
/// audio file is available, otherwise the one from transcription time is used.
#[tauri::command]
async fn remember_speaker(app: AppHandle, id: i64, speaker: u32, name: String) -> CmdResult<db::Stored> {
    let dir = models::models_dir(&app).map_err(err)?;
    models::ensure_helpers(&dir, |_| {}).await.map_err(err)?;
    tauri::async_runtime::spawn_blocking(move || -> anyhow::Result<db::Stored> {
        let db = app.state::<Db>();
        let t = db.get(id)?;
        let fresh = if Path::new(&t.file).is_file() && t.segments.iter().any(|s| s.speaker == speaker) {
            let samples = app.state::<AppState>().load_audio(&t.file)?;
            let ex = voice::Extractor::new(&models::helper_path(&dir, &models::EMBEDDING), 4)?;
            ex.embed_ranges(&samples, &voice::pieces_for(&t.segments, speaker))
        } else {
            None
        };
        let print = match fresh.or(db.speaker_print(id, speaker)?) {
            Some(p) => p,
            None => anyhow::bail!(
                "The original audio file can't be found, so this voice can't be learned. Locate the file and try again."
            ),
        };
        db.remember(id, speaker, &name, &print)?;
        db.get(id)
    })
    .await
    .map_err(err)?
    .map_err(err)
}

/// "That's not them" (or "stop linking this speaker").
#[tauri::command]
fn forget_speaker(db: State<'_, Db>, id: i64, speaker: u32) -> CmdResult<db::Stored> {
    db.forget_link(id, speaker).map_err(err)?;
    db.get(id).map_err(err)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // Route whisper.cpp's very chatty logging away from stderr.
    whisper_rs::install_logging_hooks();

    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState::default())
        .setup(|app| {
            #[cfg(desktop)]
            {
                app.handle().plugin(tauri_plugin_updater::Builder::new().build())?;
                app.manage(PendingUpdate::default());
            }
            let path = app.path().app_data_dir()?.join("library.db");
            app.manage(Db::open(&path)?);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            list_models,
            download_model,
            transcribe_file,
            cancel_transcription,
            list_transcripts,
            get_transcript,
            save_transcript,
            delete_transcript,
            search,
            relink_file,
            save_text,
            playback_source,
            playback_fallback,
            list_people,
            rename_person,
            delete_person,
            remember_speaker,
            forget_speaker,
            ollama_status,
            ollama_pull,
            cancel_pull,
            summarize_transcript,
            cancel_summary,
            delete_summary,
            #[cfg(desktop)]
            check_update,
            #[cfg(desktop)]
            install_update,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks a release file against its .sig with the public key the app ships with, exactly
    /// like the updater does. TEST_UPDATE_FILE=<…/Transcribe.app.tar.gz or …-setup.exe>
    /// cargo test update_signature -- --ignored --nocapture
    #[test]
    #[ignore]
    fn update_signature() {
        use base64::Engine;
        let b64 = |s: &str| String::from_utf8(base64::engine::general_purpose::STANDARD.decode(s.trim()).unwrap()).unwrap();
        let conf: serde_json::Value = serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        let key = minisign_verify::PublicKey::decode(&b64(conf["plugins"]["updater"]["pubkey"].as_str().unwrap())).unwrap();
        let file = std::env::var("TEST_UPDATE_FILE").expect("TEST_UPDATE_FILE");
        let data = std::fs::read(&file).unwrap();
        let sig = minisign_verify::Signature::decode(&b64(&std::fs::read_to_string(format!("{file}.sig")).unwrap())).unwrap();
        key.verify(&data, &sig, true).expect("signature matches the app's public key");
        let mut tampered = data.clone();
        tampered[data.len() / 2] ^= 1;
        assert!(key.verify(&tampered, &sig, true).is_err(), "a modified file is rejected");
        eprintln!("{file}: signature OK ({} bytes)", data.len());
    }

    /// Real end-to-end check of the whole pipeline (no UI). Run with:
    /// TEST_MODELS_DIR=<dir with whisper + helper models> TEST_MODEL=<whisper id>
    /// TEST_AUDIO=<file> [TEST_SPEAKERS=0] [TEST_LANG=auto]
    /// cargo test --release e2e -- --ignored --nocapture
    #[test]
    #[ignore]
    fn e2e() {
        let dir = PathBuf::from(std::env::var("TEST_MODELS_DIR").expect("TEST_MODELS_DIR"));
        let id = std::env::var("TEST_MODEL").unwrap_or_else(|_| "small".into());
        let audio_path = std::env::var("TEST_AUDIO").expect("TEST_AUDIO");
        let speakers: u32 = std::env::var("TEST_SPEAKERS").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let lang = std::env::var("TEST_LANG").unwrap_or_else(|_| "auto".into());

        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(models::ensure_helpers(&dir, |_| {})).unwrap();

        let def = models::find(&id).unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let t0 = std::time::Instant::now();
        let samples = audio::load_16k_mono(audio_path.as_ref(), &cancel).unwrap();
        let regions = asr::speech_regions(&models::helper_path(&dir, &models::VAD), &samples).unwrap();
        println!("decode+vad {:?}, {} regions", t0.elapsed(), regions.len());

        let t1 = std::time::Instant::now();
        let turns = diarize::diarize(
            &models::helper_path(&dir, &models::SEGMENTATION),
            &std::env::var("TEST_EMB").map(PathBuf::from).unwrap_or_else(|_| models::helper_path(&dir, &models::EMBEDDING)),
            &samples,
            &diarize::Options { num_speakers: (speakers >= 2).then_some(speakers), threads: 4 },
            |_| {},
        )
        .unwrap();
        println!("diarize {:?}", t1.elapsed());
        for t in &turns {
            println!("  turn {:6.2}-{:6.2} spk {}", t.start, t.end, t.speaker);
        }

        let t2 = std::time::Instant::now();
        let (packed, map) = asr::pack(&samples, &regions);
        let engine = asr::Engine::default();
        let req = asr::Request { model: &dir.join(def.file), family: def.family, language: &lang, vocabulary: None, vad_model: Some(&models::helper_path(&dir, &models::VAD)) };
        let out = asr::transcribe(&engine, &req, &packed, &map, cancel, |_| {}).unwrap();
        println!("asr {:?}, language {}", t2.elapsed(), out.language);

        if std::env::var_os("TEST_WORDS").is_some() {
            for w in out.segments.iter().flat_map(|s| &s.words) {
                print!("{}@{:.2}-{:.2} ", w.text.trim(), w.start, w.end);
            }
            println!();
        }
        for s in align::assign(out.segments, &turns) {
            println!("[{:6.2}-{:6.2}] Speaker {}: {}", s.start, s.end, s.speaker + 1, s.text);
        }
    }

    /// Phase 4 end to end: transcribe meeting 1, name its speakers, then transcribe meeting 2
    /// (same voices, different sentences) and check everyone is recognised. Run with:
    /// TEST_MODELS_DIR=.. TEST_MEETING1=.. TEST_MEETING2=.. cargo test --release voice_memory -- --ignored --nocapture
    #[test]
    #[ignore]
    fn voice_memory_e2e() {
        let dir = PathBuf::from(std::env::var("TEST_MODELS_DIR").unwrap());
        let def = models::find("large-v3-turbo-q5_0").unwrap();
        let engine = asr::Engine::default();
        let db = Db::memory().unwrap();
        let ex = voice::Extractor::new(&models::helper_path(&dir, &models::EMBEDDING), 4).unwrap();

        let process = |file: &str| {
            let no = Arc::new(AtomicBool::new(false));
            let samples = audio::load_16k_mono(file.as_ref(), &no).unwrap();
            let regions = asr::speech_regions(&models::helper_path(&dir, &models::VAD), &samples).unwrap();
            let turns = diarize::diarize(
                &models::helper_path(&dir, &models::SEGMENTATION),
                &models::helper_path(&dir, &models::EMBEDDING),
                &samples,
                &diarize::Options { num_speakers: None, threads: 4 },
                |_| {},
            )
            .unwrap();
            let (packed, map) = asr::pack(&samples, &regions);
            let req = asr::Request { model: &dir.join(def.file), family: def.family, language: "auto", vocabulary: None, vad_model: Some(&models::helper_path(&dir, &models::VAD)) };
            let out = asr::transcribe(&engine, &req, &packed, &map, no, |_| {}).unwrap();
            let segments = align::assign(out.segments, &turns);
            let prints = voice::speaker_prints(&ex, &samples, &segments);
            (segments, prints)
        };

        // Meeting 1: first sentence of each speaker identifies them (ground truth from the script).
        let (segs1, prints1) = process(&std::env::var("TEST_MEETING1").unwrap());
        let truth1 = |text: &str| {
            if text.starts_with("Good morning") || text.starts_with("Okay, Rishi") { "Samantha" }
            else if text.starts_with("Sure") || text.starts_with("Thanks") { "Daniel" }
            else if text.starts_with("That is great") || text.starts_with("Yes") { "Rishi" }
            else { "Lekha" }
        };
        let names = Names::new();
        let mut p1: Vec<(u32, Vec<f32>)> = prints1.clone().into_iter().collect();
        p1.sort_by_key(|p| p.0);
        let t1 = db::NewTranscript { title: "m1", file: "m1", duration: 0.0, language: "x", model: "x", segments: &segs1, names: &names };
        let id1 = db.insert(&t1, &p1, &[]).unwrap();
        let mut named = std::collections::HashSet::new();
        for s in &segs1 {
            if named.insert(s.speaker) {
                let who = truth1(&s.text);
                println!("meeting1: Speaker {} = {who}  ({})", s.speaker + 1, s.text);
                db.remember(id1, s.speaker, who, &prints1[&s.speaker]).unwrap();
            }
        }

        // Meeting 2: who says what (from the script)
        let (segs2, prints2) = process(&std::env::var("TEST_MEETING2").unwrap());
        let truth2 = |text: &str| {
            if text.starts_with("Hi all") || text.starts_with("I can") { "Rishi" }
            else if text.starts_with("No complaints") { "Daniel" }
            else if text.starts_with("Agreed") { "Samantha" }
            else { "Lekha" }
        };
        let known = db.known_people().unwrap();
        let rec = voice::recognise(&prints2, &known, voice::MATCH_THRESHOLD);
        let people = db.people().unwrap();
        let mut ok = true;
        for s in &segs2 {
            let r = rec.iter().find(|r| r.speaker == s.speaker);
            let got = r.map(|r| people.iter().find(|p| p.id == r.person_id).unwrap().name.as_str()).unwrap_or("?");
            let want = truth2(&s.text);
            ok &= got == want;
            println!("meeting2: {:>8} (score {:.2}) want {want:8} | {}", got, r.map_or(0.0, |r| r.score), s.text);
        }
        // all pair scores, to see the margins
        for (sp, e) in &prints2 {
            let row: Vec<String> = known.iter().map(|k| {
                let n = &people.iter().find(|p| p.id == k.person_id).unwrap().name;
                format!("{n}:{:.2}", k.prints.iter().map(|v| voice::cosine(e, v)).fold(f32::MIN, f32::max))
            }).collect();
            println!("  speaker {} -> {}", sp + 1, row.join(" "));
        }
        assert!(ok, "every speaker in meeting 2 should be recognised correctly");
    }
}

