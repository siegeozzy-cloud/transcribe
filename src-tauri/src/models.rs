//! Model catalogue + downloader. All models are free/open weights:
//! - Whisper ggml (MIT) from Hugging Face
//! - Silero VAD (MIT) for skipping silence
//! - pyannote segmentation 3.0 (MIT) + NeMo TitaNet-small (CC-BY-4.0) for speakers

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use serde::Serialize;
use std::path::{Path, PathBuf};
use tauri::{AppHandle, Emitter, Manager};
use tokio::io::AsyncWriteExt;

const WHISPER_BASE: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main";

pub struct ModelDef {
    pub id: &'static str,
    pub file: &'static str,
    pub label: &'static str,
    pub size_mb: u32,
    pub note: &'static str,
    /// Lets us enable accurate DTW word timestamps for the right architecture.
    pub family: Family,
}

#[derive(Clone, Copy, Debug)]
pub enum Family {
    LargeV3,
    LargeV3Turbo,
    Small,
}

pub const MODELS: &[ModelDef] = &[
    ModelDef {
        id: "large-v3-turbo-q5_0",
        file: "ggml-large-v3-turbo-q5_0.bin",
        label: "Large v3 Turbo (compressed)",
        size_mb: 547,
        note: "Recommended default: fast, good English/Hindi, decent Taglish",
        family: Family::LargeV3Turbo,
    },
    ModelDef {
        id: "large-v3-q5_0",
        file: "ggml-large-v3-q5_0.bin",
        label: "Large v3 (compressed)",
        size_mb: 1080,
        note: "Best accuracy for Tagalog/Taglish, several times slower",
        family: Family::LargeV3,
    },
    ModelDef {
        id: "large-v3-turbo",
        file: "ggml-large-v3-turbo.bin",
        label: "Large v3 Turbo (full)",
        size_mb: 1620,
        note: "Turbo without compression",
        family: Family::LargeV3Turbo,
    },
    ModelDef {
        id: "large-v3",
        file: "ggml-large-v3.bin",
        label: "Large v3 (full)",
        size_mb: 3100,
        note: "Maximum accuracy, slowest, needs ~4 GB RAM",
        family: Family::LargeV3,
    },
    ModelDef {
        id: "small",
        file: "ggml-small.bin",
        label: "Small",
        size_mb: 466,
        note: "For quick testing only - weak on Tagalog",
        family: Family::Small,
    },
];

/// Small helper models, fetched automatically the first time they're needed (~47 MB).
pub struct Helper {
    pub file: &'static str,
    url: &'static str,
    /// Some(name) = url is a .tar.bz2; extract `name` from it.
    extract: Option<&'static str>,
}

pub const VAD: Helper = Helper {
    file: "ggml-silero-v6.2.0.bin",
    url: "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin",
    extract: None,
};
pub const SEGMENTATION: Helper = Helper {
    file: "pyannote-segmentation-3.0.onnx",
    url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
    extract: Some("model.onnx"),
};
/// NVIDIA NeMo TitaNet-small (CC-BY-4.0). Chosen over WeSpeaker ResNet34 / CAM++ variants
/// because it separated real voices correctly across the widest threshold range in testing.
pub const EMBEDDING: Helper = Helper {
    file: "nemo_en_titanet_small.onnx",
    url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx",
    extract: None,
};
pub const HELPERS: [&Helper; 3] = [&VAD, &SEGMENTATION, &EMBEDDING];

#[derive(Serialize, Clone)]
pub struct ModelInfo {
    pub id: String,
    pub label: String,
    pub size_mb: u32,
    pub note: String,
    pub downloaded: bool,
}

#[derive(Serialize, Clone)]
struct DownloadProgress {
    id: String,
    downloaded: u64,
    total: u64,
}

/// whisper.cpp and sherpa-onnx open model files with narrow (ANSI) paths on Windows, which
/// breaks when the Windows user name contains non-ASCII letters (e.g. "José", "Niño").
/// In that case keep models under %PROGRAMDATA%, which is always ASCII.
pub fn models_dir(app: &AppHandle) -> Result<PathBuf> {
    let mut dir = app.path().app_data_dir()?.join("models");
    if cfg!(windows) && !dir.to_string_lossy().is_ascii() {
        let base = std::env::var("PROGRAMDATA").unwrap_or_else(|_| r"C:\ProgramData".into());
        dir = PathBuf::from(base).join("Transcribe").join("models");
    }
    std::fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
    Ok(dir)
}

pub fn find(id: &str) -> Result<&'static ModelDef> {
    MODELS.iter().find(|m| m.id == id).with_context(|| format!("unknown model {id}"))
}

pub fn model_path(app: &AppHandle, id: &str) -> Result<PathBuf> {
    Ok(models_dir(app)?.join(find(id)?.file))
}

pub fn helper_path(dir: &Path, h: &Helper) -> PathBuf {
    dir.join(h.file)
}

pub fn list(app: &AppHandle) -> Result<Vec<ModelInfo>> {
    let dir = models_dir(app)?;
    Ok(MODELS
        .iter()
        .map(|m| ModelInfo {
            id: m.id.into(),
            label: m.label.into(),
            size_mb: m.size_mb,
            note: m.note.into(),
            downloaded: dir.join(m.file).exists(),
        })
        .collect())
}

pub async fn download_whisper(app: &AppHandle, id: &str) -> Result<()> {
    let def = find(id)?;
    let dest = model_path(app, id)?;
    if dest.exists() {
        return Ok(());
    }
    let app2 = app.clone();
    let id2 = id.to_string();
    download_to(&format!("{WHISPER_BASE}/{}", def.file), &dest, move |downloaded, total| {
        let _ = app2.emit(
            "model-download-progress",
            DownloadProgress { id: id2.clone(), downloaded, total },
        );
    })
    .await
}

/// Make sure VAD + speaker models exist. `on_progress(0..=100)` covers all of them.
pub async fn ensure_helpers(dir: &Path, on_progress: impl Fn(i32) + Clone) -> Result<()> {
    let missing: Vec<&Helper> =
        HELPERS.into_iter().filter(|h| !helper_path(dir, h).exists()).collect();
    let n = missing.len();
    for (i, h) in missing.into_iter().enumerate() {
        let dest = helper_path(dir, h);
        let cb = on_progress.clone();
        let tmp = dir.join(format!("{}.download", h.file));
        download_to(h.url, &tmp, move |d, t| {
            let frac = if t > 0 { d as f64 / t as f64 } else { 0.0 };
            cb((((i as f64 + frac) / n as f64) * 100.0) as i32);
        })
        .await
        .with_context(|| format!("downloading {}", h.file))?;

        match h.extract {
            None => std::fs::rename(&tmp, &dest)?,
            Some(inner) => {
                let res = extract_from_tar_bz2(&tmp, inner, &dest);
                std::fs::remove_file(&tmp).ok();
                res?;
            }
        }
    }
    Ok(())
}

fn extract_from_tar_bz2(archive: &Path, inner_name: &str, dest: &Path) -> Result<()> {
    let file = std::fs::File::open(archive)?;
    let mut tar = tar::Archive::new(bzip2::read::BzDecoder::new(file));
    for entry in tar.entries()? {
        let mut entry = entry?;
        let is_match = entry.path()?.file_name().is_some_and(|n| n == inner_name);
        if is_match {
            let part = dest.with_extension("part");
            entry.unpack(&part)?;
            std::fs::rename(&part, dest)?;
            return Ok(());
        }
    }
    bail!("{inner_name} not found in archive")
}

/// Streams `url` to `dest` via a `.part` file so an interrupted download is never mistaken
/// for a complete model.
async fn download_to(url: &str, dest: &Path, on_progress: impl Fn(u64, u64)) -> Result<()> {
    let part = dest.with_extension("part");
    let result = async {
        let client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(20))
            .build()?;
        let resp = client.get(url).send().await?;
        if !resp.status().is_success() {
            bail!("download failed: HTTP {}", resp.status());
        }
        let total = resp.content_length().unwrap_or(0);
        let mut file = tokio::fs::File::create(&part).await?;
        let mut stream = resp.bytes_stream();
        let (mut downloaded, mut last_emit) = (0u64, 0u64);
        on_progress(0, total);

        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("connection interrupted")?;
            file.write_all(&chunk).await?;
            downloaded += chunk.len() as u64;
            if downloaded - last_emit > 1_000_000 || downloaded == total {
                last_emit = downloaded;
                on_progress(downloaded, total);
            }
        }
        file.flush().await?;
        drop(file);
        if total > 0 && downloaded != total {
            bail!("download incomplete ({downloaded} of {total} bytes)");
        }
        tokio::fs::rename(&part, dest).await?;
        Ok(())
    }
    .await;
    if result.is_err() {
        tokio::fs::remove_file(&part).await.ok();
    }
    result
}
