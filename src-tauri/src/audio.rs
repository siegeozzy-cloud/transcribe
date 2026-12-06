//! Audio loading: any audio/video file -> 16 kHz mono f32 samples (what Whisper and the
//! speaker models expect).
//!
//! Primary path is pure Rust (symphonia + sherpa-onnx resampler), so it works on a clean
//! Windows PC. If symphonia can't read the file (e.g. Opus/WebM, WMA, AC-3 inside a video),
//! we fall back to an `ffmpeg` binary when one is available.

use anyhow::{Context, Result, anyhow, bail};
use std::fs::File;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};

use sherpa_onnx::LinearResampler;
use symphonia::core::codecs::CodecParameters;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

pub const SAMPLE_RATE: u32 = 16_000;

pub fn load_16k_mono(path: &Path, cancel: &AtomicBool) -> Result<Vec<f32>> {
    let samples = match decode_symphonia(path, cancel) {
        Ok(s) => s,
        Err(native_err) => {
            if cancel.load(Ordering::Relaxed) {
                bail!("cancelled");
            }
            decode_ffmpeg(path).map_err(|ff_err| {
                anyhow!(
                    "This file format isn't supported ({native_err}). \
                     Installing ffmpeg would enable it ({ff_err})."
                )
            })?
        }
    };
    if samples.len() < SAMPLE_RATE as usize / 2 {
        bail!("the file has no audio or is shorter than half a second");
    }
    Ok(samples)
}

fn decode_symphonia(path: &Path, cancel: &AtomicBool) -> Result<Vec<f32>> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe().probe(
        &hint,
        mss,
        FormatOptions::default(),
        MetadataOptions::default(),
    )?;
    let track = format.default_track(TrackType::Audio).context("no audio track")?;
    let track_id = track.id;
    let params = match &track.codec_params {
        Some(CodecParameters::Audio(p)) => p.clone(),
        _ => bail!("no audio codec parameters"),
    };
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&params, &AudioDecoderOptions::default())?;

    let mut out: Vec<f32> = Vec::new();
    let mut interleaved: Vec<f32> = Vec::new();
    let mut mono: Vec<f32> = Vec::new();
    let mut resampler: Option<(u32, Option<LinearResampler>)> = None;
    let mut packets = 0u64;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id != track_id {
            continue;
        }
        packets += 1;
        if packets.is_multiple_of(256) && cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }

        let buf = match decoder.decode(&packet) {
            Ok(b) => b,
            // A corrupt packet shouldn't kill a 2-hour recording; skip it.
            Err(SymError::DecodeError(_)) => continue,
            Err(e) => return Err(e.into()),
        };
        let rate = buf.spec().rate();
        let channels = buf.spec().channels().count().max(1);
        buf.copy_to_vec_interleaved(&mut interleaved);

        mono.clear();
        mono.extend(
            interleaved
                .chunks_exact(channels)
                .map(|f| f.iter().sum::<f32>() / channels as f32),
        );

        let (r_rate, r) = resampler.get_or_insert_with(|| {
            let r = (rate != SAMPLE_RATE)
                .then(|| LinearResampler::create(rate as i32, SAMPLE_RATE as i32))
                .flatten();
            (rate, r)
        });
        if *r_rate != rate {
            bail!("sample rate changes mid-stream");
        }
        match r {
            Some(r) => out.extend(r.resample(&mono, false)),
            None => out.extend_from_slice(&mono),
        }
    }
    if let Some((_, Some(r))) = &resampler {
        out.extend(r.resample(&[], true));
    }
    if out.is_empty() {
        bail!("no decodable audio");
    }
    Ok(out)
}

fn ffmpeg_bin() -> Option<String> {
    if let Ok(p) = std::env::var("TRANSCRIBE_FFMPEG") {
        return Some(p);
    }
    // A bundled copy next to the executable (future: Tauri sidecar).
    if let Ok(exe) = std::env::current_exe() {
        let name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
        if let Some(p) = exe.parent().map(|d| d.join(name)).filter(|p| p.exists()) {
            return Some(p.to_string_lossy().into_owned());
        }
    }
    // GUI apps on macOS don't inherit the shell PATH.
    for p in ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"] {
        if Path::new(p).exists() {
            return Some(p.to_string());
        }
    }
    Some("ffmpeg".to_string())
}

fn decode_ffmpeg(path: &Path) -> Result<Vec<f32>> {
    let bin = ffmpeg_bin().context("ffmpeg not found")?;
    let mut cmd = Command::new(bin);
    cmd.args(["-nostdin", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args(["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]);
    #[cfg(windows)]
    {
        // Don't flash a console window.
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let out = cmd.output().context("ffmpeg is not installed")?;
    if !out.status.success() {
        bail!("ffmpeg: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(out
        .stdout
        .as_chunks::<4>().0.iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// Writes 16 kHz mono 16-bit PCM WAV: a playback copy for formats the webview can't play.
pub fn write_wav(path: &Path, samples: &[f32]) -> Result<()> {
    use std::io::Write;
    let data_len = (samples.len() * 2) as u32;
    let mut f = std::io::BufWriter::new(File::create(path)?);
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data_len).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&1u16.to_le_bytes())?; // mono
    f.write_all(&SAMPLE_RATE.to_le_bytes())?;
    f.write_all(&(SAMPLE_RATE * 2).to_le_bytes())?;
    f.write_all(&2u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_len.to_le_bytes())?;
    for s in samples {
        f.write_all(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())?;
    }
    f.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes a 44.1 kHz stereo WAV with a 440 Hz tone and checks we get 16 kHz mono back.
    #[test]
    fn decodes_and_resamples_wav() {
        let dir = std::env::temp_dir().join(format!("transcribe-audio-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tone.wav");

        let (rate, secs) = (44_100u32, 2u32);
        let n = rate * secs;
        let mut data = Vec::with_capacity(n as usize * 4);
        for i in 0..n {
            let v = ((i as f32 / rate as f32 * 440.0 * std::f32::consts::TAU).sin() * 16000.0) as i16;
            data.extend_from_slice(&v.to_le_bytes()); // L
            data.extend_from_slice(&v.to_le_bytes()); // R
        }
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&2u16.to_le_bytes()); // stereo
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&(rate * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
        wav.extend_from_slice(&data);
        std::fs::write(&path, wav).unwrap();

        let out = decode_symphonia(&path, &AtomicBool::new(false)).unwrap();
        let expected = (SAMPLE_RATE * secs) as i64;
        assert!((out.len() as i64 - expected).abs() < 400, "got {} samples", out.len());
        let peak = out.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(peak > 0.3 && peak < 0.6, "peak {peak}");

        // round trip through our own WAV writer
        let back = dir.join("back.wav");
        write_wav(&back, &out).unwrap();
        let again = decode_symphonia(&back, &AtomicBool::new(false)).unwrap();
        assert_eq!(again.len(), out.len());
        assert!((again[1000] - out[1000]).abs() < 1e-3);
        std::fs::remove_dir_all(dir).ok();
    }
}
