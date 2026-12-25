# Game_Reviewer: Valorant Clip Coach

Analyzes Outplayed highlight clips offline: computer vision measures, an LLM coaches.

## Quick start — Web UI (recommended)
```powershell
cd E:\Github\Game_Reviewer
.\.venv\Scripts\python -m app.server

# Start Kokoro TTS (optional, for voice playback)
cd E:\Github\TTS
docker compose --profile gpu up -d

# Start the Clip Coach UI
cd E:\Github\Game_Reviewer
.\.venv\Scripts\python -m app.server

```
Open http://localhost:8765 — pick your Outplayed folder, click any clip to analyze + coach (cached automatically; clicking again loads instantly).

For voice playback (Kokoro TTS):
```powershell
cd E:\Github\TTS
docker compose --profile gpu up -d
```

## Quick start — CLI
```powershell
cd E:\Github\Game_Reviewer
.\.venv\Scripts\python run.py "<clip.mp4 or folder>" --coach none|ollama|local|gemini|both
.\.venv\Scripts\python tools\scan_events.py          # kill/death timestamps for all clips
```
Outputs go to `out/<clip>/`: `timeline.json`, `overlay.mp4` (H.264 + game audio, crosshair→head line), `keyframes/`, `coach_*.md`, `coach_*.mp3`.

## Coach backends
| Backend | What | Cost |
|---|---|---|
| `ollama` | `qwen3:4b` text coach, local | free, offline |
| `local` | `qwen3-vl:4b` scene notes + `qwen3:4b` coach, fully local | free, offline |
| `gemini` | `agy -p` (Antigravity CLI, Gemini Hydrogen) reads the timeline + keyframe images | your AGY quota |
| `both` (recommended) | local VLM `qwen3-vl:4b` gives scene notes, Gemini writes the coaching | low quota, best quality |

## Downloads
- [ ] `ollama pull qwen3-vl:4b` *(in progress)*: local vision model
- [ ] `winget install Gyan.FFmpeg`: native ffmpeg (WSL fallback works for now)
- [ ] `pip install ultralytics`: pulls torch (about 2.5 GB). Install the CUDA build: `pip install torch --index-url https://download.pytorch.org/whl/cu124`
- [ ] YOLO11n base weights (auto on first use) + a Roboflow Universe "valorant head" dataset
- [ ] (optional) `pip install easyocr` for HP/ammo OCR fallback

## Status
- [x] venv: opencv, numpy, scipy, soundfile, requests
- [x] Clip probe: 720p30, 3 audio tracks (0/1 = game, 2 = mic, silent)
- [x] HUD ROIs (`config/rois.json`, resolution-independent fractions, works at 1080p too)
- [x] Killfeed event locator: own kill/death rows detected from the yellow player marker
- [x] Audio onset (gunshot) detection
- [x] Camera motion (phase correlation)
- [x] Coach backends (Ollama / local `qwen3-vl:4b` + `qwen3:4b` / agy Gemini / both)
- [x] Web UI (`app/server.py` + `app/index.html`) with folder picker, cached results, H.264+audio overlay preview, and Kokoro TTS playback (`vcoach/tts.py`)
- [ ] **Shooting error blue-bar parser** (ROI is already calibrated in `config/rois.json`; next quick win to detect moving-while-shooting)
- [ ] **Switch in-game Enemy Highlight to Purple**, then set `enemy_highlight.active = "purple"` and tune
- [ ] Switch Outplayed to 1080p
- [ ] Hand-label 15 clips (`data/labels.csv`) to validate events and offsets
- [ ] YOLO head detector (replaces the colour mask)
- [ ] HP/ammo digit templates
- [ ] SQLite + Streamlit dashboard (offset scatter, reaction histogram, death causes)
- [ ] `run_daily.py` for new folders

## Known limits
- The red enemy highlight colour gives false enemy detections (red walls, abilities). Crosshair offsets aren't trustworthy until you switch to purple or YOLO is in.
- The 157 s and 254 s clips are full-round recordings, so event lists for them are long.
