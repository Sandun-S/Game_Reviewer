# Game_Reviewer — Valorant Clip Coach

Offline-first AI coach for **Valorant** highlight clips recorded with **Overwolf Outplayed** (or any 16:9 MP4 clips).

- **Computer Vision (OpenCV + Audio DSP)** finds exact kill/death timestamps from the killfeed, detects gunshots, tracks camera movement, reads the Shooting Error graph (blue movement-error bars), estimates crosshair offset, and renders an **annotated H.264 + audio overlay video**.
- **AI Coach** reviews the keyframes + CV timeline and gives short, spoken-friendly feedback.
- **Web Gallery UI** scales to thousands of clips with **Date picker (Today / Yesterday / Calendar)**, automatic **Match grouping** (by time gap), Kill/Death/Assist filters, instant original video preview (**manual Analyze** — no wasted quota), an in-page keyframe lightbox, and **Kokoro TTS** voice playback.

> **Safety:** Strictly offline on recorded `.mp4` files. Never hooks into or reads the live game window.

---

## Screenshots

### Web UI — Video Overlay, Engagement Metrics & AI Coach + Kokoro TTS
![Web UI — Clip Coach with Overlay and Kokoro TTS](docs/images/ui_coach.jpg)

### OpenCV Analysis Overlay (Crosshair Vector, Crossfire & Move Error)
![OpenCV Analysis Overlay](docs/images/opencv_overlay.jpg)

### OpenCV Static HUD ROI Calibration (Resolution-Independent)
![OpenCV HUD ROI Calibration Boxes](docs/images/opencv_hud_rois.jpg)

---

## Coach Backends — Which Should You Use?

| Backend | How it works | Speed & Quality |
|---|---|---|
| **`gemini` (Recommended)** | Antigravity CLI (`agy -p`) sends the CV timeline + keyframe images directly to Gemini. | **Best quality & fastest (~15–25s).** Sees map, utility in hand, weapon matchup, HP, timer, and combat report directly. |
| **`both` (Hybrid)** | Local `qwen3-vl:4b` summarizes keyframes → Gemini writes coaching. | Good, but slower on a 6 GB GPU and loses visual detail compared to full Gemini. |
| **`local` (Offline)** | Local `qwen3-vl:4b` + `qwen3:4b` via Ollama. | Free & 100% offline, but noticeably more generic than Gemini. |
| **`ollama` (Text only)** | Local `qwen3:4b` on CV numbers only. | Fast offline fallback without vision. |

---

## Full Setup Guide (Windows)

### Quick One-Click Install (Recommended)
```powershell
git clone https://github.com/Sandun-S/Game_Reviewer.git
cd Game_Reviewer
```
Then double-click **`install.bat`**. It automatically:
- Creates `.venv` and installs all dependencies from `requirements.txt`
- Checks FFmpeg (offers to install via `winget`) and Antigravity CLI (`agy login`)
- Runs a quick interactive onboarding (clips folder, IGN, rank, enemy highlight color, Gemini model, Kokoro TTS toggle) with **Gemini (`gemini-helium-low`)** as the default
- Optionally launches ValCoach right away

---

### Manual Setup (Optional)

### 1. Prerequisites
- **Python 3.11+** (tested on Python 3.13) — [python.org](https://www.python.org/downloads/)
- **FFmpeg** (for audio extraction & browser-playable H.264 overlay muxing):
  ```powershell
  winget install Gyan.FFmpeg
  ```
  *(If FFmpeg is installed in WSL instead of Windows, the app automatically falls back to `wsl ffmpeg`.)*

### 2. Install Python Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
```

### 3. Set Up Gemini Coaching via Antigravity CLI (`agy`) — Recommended
Full Gemini coaching uses your **Google Antigravity** account via the `agy` CLI (no API key required):
1. Install the Antigravity CLI (`agy`) from [antigravity.google](https://antigravity.google) and ensure `agy` is on your `PATH`.
2. Sign in once from PowerShell:
   ```powershell
   agy login
   ```
3. Verify it works:
   ```powershell
   agy models
   ```

### 4. (Optional) Local Offline AI via Ollama
Only needed if you want to run without internet / without `agy`:
1. Install [Ollama](https://ollama.com).
2. Pull the models:
   ```powershell
   ollama pull qwen3:4b
   ollama pull qwen3-vl:4b
   ```

### 5. (Optional) Voice Playback via Kokoro TTS
A ready-to-use `docker-compose.kokoro.yml` is included in this repo. Start Kokoro TTS on port `8880`:
```powershell
# NVIDIA GPU (recommended)
docker compose -f docker-compose.kokoro.yml --profile gpu up -d

# CPU-only fallback
docker compose -f docker-compose.kokoro.yml --profile cpu up -d
```
You can customize the **Kokoro URL, Voice, and Speed** inside the Web UI under **⚙ Settings**. Generated `.mp3` files are cached and automatically regenerated on **Re-run**.

---

## Running the App

### Easy way (Windows `.bat` files)
- **Start:** Double-click **`start.bat`** — launches the server and opens http://127.0.0.1:8765 automatically.
- **Stop:** Double-click **`stop.bat`** — cleanly stops the server on port `8765`.

### Manual / Terminal
```powershell
cd E:\Github\Game_Reviewer
.\.venv\Scripts\python -m app.server
```
Then open **http://127.0.0.1:8765**:
1. Paste your Outplayed clips folder (e.g. `D:\Movies\Games\Valorant\Outplayed\VALORANT`) and click **Set folder**.
2. Click **⚙ Settings** to choose your **Enemy Highlight Color** (`purple`/`yellow`/`red`), **Gemini Model** (default `gemini-helium-low`), **IGN / Rank**, and **Kokoro TTS Voice**.
3. Pick a date (**Today / Yesterday / Date dropdown**) and filter by **Match** — clips are automatically grouped into Match 1, Match 2, etc. by time gap.
4. Click any clip thumbnail to preview the **original video immediately**. Click **⚡ Analyze & Coach** only on the clips you want analyzed (results are cached; clicking again loads instantly).
5. Click **📊 Stats** in the header anytime to see aggregated metrics across all analyzed clips and click **Generate Big-Picture Review** for a multi-clip habit summary (playable with Kokoro TTS).

### CLI Usage (Batch / Scripting)
```powershell
.\.venv\Scripts\python run.py "<clip.mp4 or folder>" --coach gemini|both|local|ollama|none
.\.venv\Scripts\python tools\scan_events.py   # fast kill/death scan across all clips
```
Outputs are saved to `out/<clip_name>/`:
- `timeline.json` — structured CV metrics
- `overlay.mp4` — H.264 + game audio with crosshair-to-head vector, crossfire & move-error badges
- `keyframes/` — `t-1s`, `first_seen`, `peak_enemies`, `event`
- `coach_<backend>.md` & `coach_<backend>.mp3`

---

## Best In-Game & Recording Settings (For Highest Accuracy)

1. **In-game Enemy Highlight Color → Purple (Tritanopia)** (Settings → General → Enemy Highlight Color):
   - Red blends into walls, abilities, and muzzle flashes. Purple is almost unique on Valorant maps, making enemy detection and crosshair-offset numbers dramatically cleaner.
   - After switching, open `config/rois.json` and change `"active": "red"` → `"active": "purple"`.
2. **In-game Shooting Error Graph → Graph Only (or Text + Graph)** (Settings → Video → Stats → Shooting Error):
   - Enables automatic detection of **blue movement-error bars** (shooting while moving).
3. **Outplayed Recording Resolution → 1080p** (16:9):
   - All HUD ROIs in `config/rois.json` are resolution-independent percentages, so 720p and 1080p both work out of the box, and 1080p gives much sharper long-range enemy detection.

---

## Project Layout
```text
Game_Reviewer/
  install.bat              One-click setup & interactive onboarding
  start.bat / stop.bat     One-click start & stop (auto-manages Kokoro TTS)
  requirements.txt         Python dependencies
  docker-compose.kokoro.yml Standalone Kokoro TTS Docker (GPU/CPU)
  run.py                   CLI entry point
  app/
    server.py              FastAPI backend (gallery, thumbs, caching, TTS)
    index.html             Single-page Web UI + keyframe lightbox
  vcoach/
    config.py              Paths, FOV math, ROI helpers
    ffutil.py              FFmpeg / FFprobe wrapper (native or WSL fallback)
    killfeed.py            Player kill/death row detector (yellow marker)
    events.py              Debounced event timeline locator
    enemy.py               Highlight-color enemy detector
    motion.py              Phase-correlation camera/mouse motion tracker
    audio.py               Gunshot onset detector
    analyze.py             Main CV pipeline + shooting-error parser + overlay
    coach.py               Gemini (agy) / Hybrid / Local Ollama backends
    tts.py                 Kokoro TTS client
  config/
    rois.json              Resolution-independent HUD boxes & HSV color ranges
  tools/
    probe_clips.py         Audit clip specs & audio tracks
    scan_events.py         Batch event scanner
    draw_rois.py           Verify HUD ROI boxes on a frame
    contact_sheet.py       Visual thumbnail grid generator
```

---

## Troubleshooting
- **Blank thumbnails after updating code:** run `stop.bat`, then `start.bat`, and hard-refresh the browser (`Ctrl+F5`).
- **`Authentication required` on Gemini:** run `agy login` in PowerShell once, then click **Re-run**.
- **Kokoro TTS error (503):** make sure your Kokoro container is running on port `8880` (`docker ps`).
- **Stale coaching/audio:** click **Re-run** on the clip; it invalidates cached CV, coaching markdown, and TTS MP3.

---

## License
MIT License — see [LICENSE](LICENSE).
