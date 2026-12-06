//! Speaker diarization ("who spoke when") with sherpa-onnx:
//! pyannote segmentation 3.0 -> NeMo TitaNet voice embeddings -> clustering.
//!
//! We call the C API directly (instead of the `sherpa-onnx` safe wrapper) to get the
//! progress callback, which the wrapper doesn't expose.

use anyhow::{Result, anyhow, bail};
use sherpa_onnx_sys as sys;
use std::ffi::{CString, c_void};
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub struct Turn {
    pub start: f64,
    pub end: f64,
    pub speaker: u32,
}

type ProgressCb = Option<unsafe extern "C" fn(i32, i32, *mut c_void) -> i32>;

unsafe extern "C" {
    // Present in the sherpa-onnx C API (c-api.h) but not declared by sherpa-onnx-sys 2.0.3.
    fn SherpaOnnxOfflineSpeakerDiarizationProcessWithCallback(
        sd: *const sys::OfflineSpeakerDiarization,
        samples: *const f32,
        n: i32,
        callback: ProgressCb,
        arg: *mut c_void,
    ) -> *const sys::OfflineSpeakerDiarizationResult;
}

unsafe extern "C" fn progress_trampoline(done: i32, total: i32, arg: *mut c_void) -> i32 {
    if !arg.is_null() && total > 0 {
        // SAFETY: `arg` is the `&mut &mut dyn FnMut(i32)` passed by `diarize` below, valid for
        // the duration of the (synchronous) process call.
        let f = unsafe { &mut *(arg as *mut &mut dyn FnMut(i32)) };
        f(((done as i64 * 100) / total as i64) as i32);
    }
    0
}

fn cstr(p: &Path) -> Result<CString> {
    let s = p.to_str().ok_or_else(|| anyhow!("model path is not valid UTF-8"))?;
    Ok(CString::new(s)?)
}

pub struct Options {
    /// `None` = estimate the number of speakers automatically.
    pub num_speakers: Option<u32>,
    pub threads: i32,
}

/// Returns speaker turns sorted by start time. Speaker ids are cluster ids (not yet ordered).
pub fn diarize(
    segmentation_model: &Path,
    embedding_model: &Path,
    samples: &[f32],
    opts: &Options,
    mut on_progress: impl FnMut(i32),
) -> Result<Vec<Turn>> {
    let seg = cstr(segmentation_model)?;
    let emb = cstr(embedding_model)?;
    let provider = CString::new("cpu")?;

    let config = sys::OfflineSpeakerDiarizationConfig {
        segmentation: sys::OfflineSpeakerSegmentationModelConfig {
            pyannote: sys::OfflineSpeakerSegmentationPyannoteModelConfig {
                model: seg.as_ptr(),
                window_shift_ratio: 0.1,
            },
            num_threads: opts.threads,
            debug: 0,
            provider: provider.as_ptr(),
        },
        embedding: sys::SpeakerEmbeddingExtractorConfig {
            model: emb.as_ptr(),
            num_threads: opts.threads,
            debug: 0,
            provider: provider.as_ptr(),
        },
        clustering: sys::FastClusteringConfig {
            num_clusters: opts.num_speakers.map_or(-1, |n| n as i32),
            // Only used when the speaker count is unknown. Lower = more speakers.
            // `TRANSCRIBE_DIAR_THRESHOLD` overrides it for tuning/support.
            threshold: std::env::var("TRANSCRIBE_DIAR_THRESHOLD")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(AUTO_THRESHOLD),
            compute_confidence: 0,
        },
        min_duration_on: 0.3,
        min_duration_off: 0.5,
    };

    // SAFETY: all pointers in `config` point into CStrings that outlive the call.
    let sd = unsafe { sys::SherpaOnnxCreateOfflineSpeakerDiarization(&config) };
    if sd.is_null() {
        bail!("could not load the speaker models (they may be corrupt; delete the models folder)");
    }
    struct Guard(*const sys::OfflineSpeakerDiarization);
    impl Drop for Guard {
        fn drop(&mut self) {
            unsafe { sys::SherpaOnnxDestroyOfflineSpeakerDiarization(self.0) }
        }
    }
    let _guard = Guard(sd);

    let rate = unsafe { sys::SherpaOnnxOfflineSpeakerDiarizationGetSampleRate(sd) };
    if rate != crate::audio::SAMPLE_RATE as i32 {
        bail!("speaker model expects {rate} Hz audio");
    }

    let mut cb: &mut dyn FnMut(i32) = &mut on_progress;
    let result = unsafe {
        SherpaOnnxOfflineSpeakerDiarizationProcessWithCallback(
            sd,
            samples.as_ptr(),
            samples.len() as i32,
            Some(progress_trampoline),
            &mut cb as *mut &mut dyn FnMut(i32) as *mut c_void,
        )
    };
    if result.is_null() {
        bail!("speaker detection failed");
    }

    let mut turns = Vec::new();
    unsafe {
        let n = sys::SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(result);
        if n > 0 {
            let p = sys::SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(result);
            if !p.is_null() {
                for s in std::slice::from_raw_parts(p, n as usize) {
                    turns.push(Turn {
                        start: s.start as f64,
                        end: s.end as f64,
                        speaker: s.speaker.max(0) as u32,
                    });
                }
                sys::SherpaOnnxOfflineSpeakerDiarizationDestroySegment(p);
            }
        }
        sys::SherpaOnnxOfflineSpeakerDiarizationDestroyResult(result);
    }
    Ok(turns)
}

/// With TitaNet-small: a real 4-speaker recording was counted correctly for 0.55-0.8 and a
/// 4-voice synthetic meeting for <=0.7; 0.6 sits safely inside both.
pub const AUTO_THRESHOLD: f32 = 0.6;
