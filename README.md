# Transcribe

Offline desktop transcription with speaker labels (Otter-style), built with **Rust + Tauri v2 + React/Vite**.
Supports English, Tagalog/Taglish and Hindi/Hinglish. Everything runs on the user's computer: free, private, no API keys.

## Run (development)

```bash
# macOS: brew install cmake        Windows: Visual Studio Build Tools (C++), CMake, LLVM
npm install
npm run tauri dev
```

Click **+ New transcript** → pick a model → **Download model** → drop a file (anywhere in the window). The first
transcription also fetches the small voice-detection and speaker models (~47 MB).

## How it works

```
file ─► decode (symphonia, pure Rust; ffmpeg fallback) ─► 16 kHz mono
     ─► Silero VAD: find speech, remove silences (prevents hallucinated text)
     ─► language check on up to 12 separate utterances (Auto mode)
     ├─► Whisper (whisper.cpp, GPU if available) ─► words + DTW timestamps
     └─► speaker diarization (pyannote segmentation + TitaNet voiceprints)   ← in parallel
     ─► align words to speakers, split sentences where the speaker changes
     ─► voiceprint per speaker ─► match against people you've named before ─► auto-label
     ─► saved to the library (SQLite + full-text search)
     ─► editor: playback synced to words, edit text, rename / reassign / merge speakers, export TXT · SRT · VTT
```

| Layer | Tech |
|---|---|
| Desktop shell | Tauri v2 |
| UI | React + Vite + TypeScript |
| Speech-to-text | whisper.cpp via `whisper-rs` (Metal on Mac; Vulkan/CUDA optional on Windows) |
| Speakers | sherpa-onnx: pyannote segmentation 3.0 + NeMo TitaNet-small |
| Audio | symphonia (mp3, m4a/aac, wav, flac, ogg, mp4/mov/mkv audio); ffmpeg used if installed for anything else |
| Library | SQLite (`rusqlite`, bundled) with FTS5 search, in the app data folder as `library.db` |
| AI summary | [Ollama](https://ollama.com) (free, local) with an open model such as Gemma 3 |
| Updates | `tauri-plugin-updater`, signed packages on GitHub Releases |

### Language tips
- **Auto-detect** checks separate utterances across the whole file. If Tagalog or Hindi is clearly present anywhere it
  transcribes in that language, which keeps English words in English (Taglish/Hinglish).
- Known limitation: a single very short phrase (about 2 seconds) in another language in an otherwise English file
  can be missed in Auto mode. Choose the language yourself for such recordings.
- Picking the language yourself skips detection and is faster.
- **English only** skips or translates non-English speech. Use it only for English-only recordings.

### Library & editor
- Every transcript is saved automatically to the library (left sidebar), newest first. Edits autosave.
- **Search all transcripts** finds words in any transcript (accents and case ignored, Devanagari works). Clicking a
  result opens the transcript at that sentence.
- **Playback**: the current word is highlighted and the view follows it. Click any word to play from there.
  `Space` play/pause, `Alt+←/→` skip 5 s, speed 0.75–2×. If the original file was moved, **Locate file…** relinks it.
  Formats the webview can't play (e.g. Opus, WMA) are converted once to a cached WAV.
- **Edit text**: double-click a sentence (or right-click → Edit text). `Enter` saves, `Esc` cancels; clearing a sentence
  removes it. `Ctrl+F` finds within the transcript, `Ctrl+Z` undoes.

### Speakers
- **Detect automatically** works well for distinct voices. If you know the number of people, choose it: that's the most accurate.
- Fixes in the editor: click a name to rename it or merge it into another speaker; click a paragraph's label or
  right-click any sentence to reassign it (including to a new speaker). Giving two speakers the same name offers to merge them.

### Voice memory (who is speaking)
- When you name a speaker, the app saves a voiceprint (a TitaNet embedding of up to 90 s of their speech). In new
  recordings, speakers that match a known person are labelled automatically and marked **Recognized 92%**: click it to
  confirm (**Yes, this is …**, which adds another sample) or reject (**Not …**, which discards that sample so the mistake
  isn't repeated).
- **People & voices** (bottom of the sidebar) lists everyone, renames them everywhere, forgets a voice, and has the
  **Learn voices when I name speakers** switch.
- Matching: cosine similarity ≥ 0.50, each person assigned to at most one speaker per file. Calibrated on real
  recordings: same person scored ≥ 0.585, different people ≤ 0.398. Needs roughly 10 s of clear speech per person.
- Privacy: voiceprints are numbers stored only in the local `library.db`; nothing is uploaded. They can't be turned
  back into audio, but they are biometric data, so tell people when you keep their voice.

### Batch upload
Drop or pick several files at once: they're transcribed one after another with the settings chosen when you added
them. You can keep reading and editing other transcripts meanwhile; the strip at the top shows progress. Waiting
files can be removed, and **Cancel all** stops the rest. Files that aren't audio or video are skipped.

### AI summary
**✨ Summary** in a transcript writes a short summary, key points, decisions and action items with a free AI model that
runs on the computer through Ollama. Nothing is uploaded.
- Setup, once: install [Ollama](https://ollama.com/download) and start it. The app then downloads the model on request.
  The default is `gemma3:4b` (3.3 GB, 8 GB RAM, handles Tagalog and Hindi). For low-memory PCs use `gemma3:1b`.
  Any other Ollama model can be entered in **Settings**.
- Long recordings are summarised part by part first (the transcript is split to fit an 8k-token context), so any
  length works. The summary language can be English, Filipino, Hindi or the conversation's own language.
- Summaries are saved with the transcript, can be copied or exported as Markdown, and say which model wrote them.

## Windows

Most users are on Windows, so:
- No ffmpeg or Visual C++ Redistributable needed (pure-Rust decoding; static CRT, see `src-tauri/.cargo/config.toml`).
- Models live in `%APPDATA%\com.transcribe.app\models`, or `%PROGRAMDATA%\Transcribe\models` if the Windows user
  name has non-ASCII letters (the native libraries can't open such paths).
- GPU: build with `npx tauri build --features vulkan` (needs the Vulkan SDK on the build machine) for NVIDIA/AMD/Intel
  GPUs. Without it Whisper runs on the CPU, so use the **Turbo** model.
- CI (`.github/workflows/build.yml`) builds and tests Windows CPU, Windows Vulkan and macOS installers on every push.
- The installer (NSIS `…-setup.exe`) installs per user, so no administrator rights are needed, and fetches WebView2
  if the PC lacks it (rare on Windows 10/11). An `.msi` is also produced for IT departments.
- Installers aren't code-signed, so Windows SmartScreen shows "Windows protected your PC" on first run (**More info →
  Run anyway**). Free signing for open-source projects is available from SignPath.io; paid options include Azure
  Trusted Signing.

## Releases & updates

The app checks for updates a few seconds after it starts (can be turned off in **Settings**) and shows a banner;
**Install and restart** downloads, verifies and installs the update. Updates are signed: the app only installs
packages signed with the private key matching the public key in `src-tauri/tauri.conf.json`. Each build updates from
its own channel (`latest.json` for CPU builds, `latest-gpu.json` for Vulkan builds), so GPU users stay on GPU builds.

One-time setup:
1. The update signing key was generated with `npx tauri signer generate -w ~/.tauri/transcribe-updater.key` (no
   password). **Back up that file.** If it's lost, existing installs can't receive updates any more.
2. GitHub → repository Settings → Secrets and variables → Actions → add `TAURI_SIGNING_PRIVATE_KEY` with the
   *contents* of `~/.tauri/transcribe-updater.key` (and `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` if you set one).
3. Updates are downloaded from `github.com/<owner>/transcribe/releases`, so releases must be public. Forks: change
   `RELEASES` in `src-tauri/src/lib.rs`.

Each release:
1. Bump the version in `src-tauri/tauri.conf.json`, `src-tauri/Cargo.toml` and `package.json`.
2. `git tag v0.3.1 && git push origin v0.3.1`. `.github/workflows/release.yml` builds signed installers for Windows
   (CPU and GPU) and macOS, writes the update manifests and creates a **draft** release.
3. Check the draft on GitHub and **Publish** it. Installed apps see the update from then on.

Testing a release before publishing: run the app with `TRANSCRIBE_UPDATE_URL=<https URL of a latest.json>` (release
builds refuse plain http).
`TEST_UPDATE_FILE=<installer or .app.tar.gz> cargo test update_signature -- --ignored` checks that a package's
`.sig` matches the app's public key.

## Tests

```bash
npm test                               # editor logic, find, playback timeline, exports, summary Markdown
cd src-tauri && cargo test             # decoding, timestamps, alignment, language vote, library DB + migrations,
                                       # voice matching, Ollama client (against a fake server)

# Full pipeline on a real file (models dir must contain the Whisper model; helpers are fetched):
TEST_MODELS_DIR=<dir> TEST_MODEL=large-v3-turbo-q5_0 TEST_AUDIO=<file> [TEST_LANG=auto] [TEST_SPEAKERS=0] \
  cargo test --release e2e -- --ignored --nocapture

# Voice memory across two recordings (name speakers in the first, recognise them in the second):
TEST_MODELS_DIR=<dir> TEST_MEETING1=<file> TEST_MEETING2=<file> cargo test --release voice_memory -- --ignored --nocapture

# AI summary with a real local model (Ollama running, model pulled):
OLLAMA_TEST_MODEL=gemma3:4b [TEST_SUMMARY_LANG=tl] [TEST_LINES_FILE=<one "[m:ss] Name: text" per line>] \
  cargo test summary::tests::real -- --ignored --nocapture
```

Support/tuning switches: `TRANSCRIBE_DIAR_THRESHOLD` (default 0.6, lower = more speakers),
`TRANSCRIBE_DEBUG_LANG=1` (print language-detection votes), `TRANSCRIBE_DEBUG_VOICE=1` (print voice-match scores),
`TRANSCRIBE_FFMPEG` (path to ffmpeg), `TRANSCRIBE_UPDATE_URL` (update manifest to test a staged release).

## Roadmap

- [x] **Phase 1 – MVP**: upload/drag-drop, model download, Whisper transcription, export
- [x] **Phase 2 – Speakers**: diarization, word-level speaker alignment, rename / reassign / merge / split, undo,
      VAD, whole-file language detection, cancel, Windows build setup + CI
- [x] **Phase 3 – Editor & library**: SQLite history, synced audio playback, click-to-seek, inline text editing, search
- [x] **Phase 4 – Voice memory**: save speaker voiceprints, auto-recognize known people across files
- [x] **Phase 5 – Extras**: AI summary (Ollama), batch upload, installers & auto-update

## Credits & licenses

Whisper (MIT, OpenAI) · whisper.cpp (MIT) · sherpa-onnx (Apache-2.0) · pyannote segmentation 3.0 (MIT) ·
Silero VAD (MIT) · Ollama (MIT) · **NVIDIA NeMo TitaNet-small (CC-BY-4.0)**: attribution required; it's shown in
**Settings → About**. Summary models have their own licenses (Gemma: Gemma Terms of Use; Qwen 2.5: Apache-2.0).
