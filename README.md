# Intelligent Security & Tracking Monitor

A robust Computer Vision and Machine Learning application designed to monitor live or pre-recorded environments. This system tracks object displacements, logs identity intrusions, actively follows restricted personnel, detects and logs vehicles with license plate recognition, and records complete statistical activity via CSVs.

It is natively supported by a GUI Dashboard, while remaining completely backwards-compatible for CLI execution.

---

## 🚀 Key Features

- **Identifiable Face Registration** — Register known identities by automatically deriving datasets via a webcam capture sequence (100 frames) or by extracting faces from uploaded pictures. Uses `LBPHFaceRecognizer` for rapid local identity verification.
- **Object Baseline Shifting** — The system remembers exactly where objects are when they first appear in the frame. If an object is significantly moved from its baseline location, the system aggressively tracks the movement and triggers an audio alert.
- **Restricted Entity Detection** — Pre-configure names of restricted individuals (or restrict all unrecognised individuals). When identified:
  - Fires immediate audio and terminal Entry Alerts (`winsound`).
  - Paints glowing RED boundary boxes highlighting the restricted identity.
  - Places a `PREVALENT` warning across the screen until the person safely exits the scene (absent > 1 sec).
- **Vehicle Detection & Direction** — YOLOv8 tracks cars, trucks, buses, motorcycles, and bicycles. Entry/Exit direction is determined from bounding-box width trends.
- **License Plate Recognition (ALPR)** — `fast-alpr` reads plates in a "sweet-spot" distance zone. Fuzzy matching against a persistent watchlist fires alerts for flagged plates.
- **Night-Time Preprocessing** — CLAHE equalisation on the L-channel (LAB colour space) improves detection in low-light conditions.
- **Vehicle Watchlist** — Add plates manually or by uploading a vehicle photo. Watchlisted vehicles are highlighted in red and trigger audio alerts on entry/exit.
- **Deep CSV Logging**:
  - `movement_log.csv` — Records high-level interaction events (e.g., *Harshit moved the laptop*).
  - `detection.csv` — Per-frame identity log with exact timestamps, frame IDs, and concurrent traffic count.
  - `vehicle_log.csv` — Per-vehicle entry/exit events with plate, type, direction, confidence, duration, and watchlist status.
- **Persistent Vehicle History** — `vehicle_history.json` stores all visit records across sessions (entry/exit times, durations).
- **Post-Processing Video Export** — When running on a pre-recorded video file, the annotated output is written to `findings.avi` in the project directory.
- **Unified Dashboard GUI** — `main_gui.py` is an easy-to-use Tkinter dashboard with multi-threaded OpenCV subsystem launches to prevent UI freezing.
- **Excel Data Extractor** — `excel_extractor.py` batch-processes multi-table Excel files and extracts named sections into separate formatted output files.

---

## 🛠️ Installation & Setup

> ⚠️ **Python 3.9 – 3.11 recommended.** The project uses `winsound` and `tkinter`, which are Windows-only stdlib modules.

### Step 1 — Create a Virtual Environment

Open a terminal (Command Prompt or PowerShell) in the project root (`E:\AR`):

```bat
python -m venv venv
```

This creates an isolated `venv\` folder inside the project directory.

---

### Step 2 — Activate the Virtual Environment

**Command Prompt (cmd.exe):**
```bat
venv\Scripts\activate.bat
```

**PowerShell:**
```powershell
venv\Scripts\Activate.ps1
```

> If PowerShell blocks the script, run this first (once):
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

After activation your prompt will show `(venv)` as a prefix.

---

### Step 3 — Install All Requirements

With the virtual environment active, install everything at once:

```bat
pip install -r requirements.txt
```

Or install package groups individually:

```bat
# Computer Vision
pip install opencv-python opencv-contrib-python

# Object Detection & Tracking
pip install ultralytics

# License Plate Recognition
pip install fast-alpr onnxruntime

# Numerical Computing
pip install numpy

# Excel Processing (excel_extractor.py only)
pip install pandas openpyxl xlrd xlsxwriter
```

> ℹ️ **No extra install needed for:** `tkinter`, `winsound`, `csv`, `os`, `json`, `datetime`, `time`, `threading`, `glob`, `warnings` — these are all Python standard library modules included with CPython on Windows.

---

### Step 4 — Model Files (Auto-Downloaded on First Run)

| File | Source | Notes |
|---|---|---|
| `yolov8n.pt` | Ultralytics CDN | Downloaded automatically on first `ultralytics` import |
| `haarcascade_frontalface_default.xml` | OpenCV GitHub | Downloaded automatically if missing by `register_face.py` / `object_detector.py` |
| ALPR models (`yolo-v9-t-*`, `global-plates-*`) | `fast-alpr` CDN | Downloaded automatically on first `ALPR(...)` call |

---

## ▶️ Running the Application

### Option A — Launcher Script (Recommended)

Double-click `run.bat` or run from terminal. It automatically activates the virtual environment and launches the GUI:

```bat
run.bat
```

### Option B — Graphical Dashboard

```bat
venv\Scripts\activate.bat
python main_gui.py
```

### Option C — Command Line (Headless / CLI)

```bat
venv\Scripts\activate.bat

# Register a new face identity
python register_face.py

# Launch the security monitor (prompts for webcam/video choice)
python object_detector.py

# View the registered dataset summary
python view_dataset.py

# Extract data from Excel files
python excel_extractor.py
```

---

## 📁 Project Structure

```
E:\AR\
│
├── main_gui.py                  # Tkinter GUI dashboard (primary entry point)
├── object_detector.py           # YOLOv8 + ALPR + face recognition main loop
├── register_face.py             # Face dataset harvesting (webcam or photo)
├── view_dataset.py              # CLI summary of registered identities
├── excel_extractor.py           # Batch Excel section extractor
├── run.bat                      # One-click launcher (handles venv activation)
│
├── requirements.txt             # All pip dependencies
├── haarcascade_frontalface_default.xml  # OpenCV face detector (auto-downloaded)
├── yolov8n.pt                   # YOLOv8n weights (auto-downloaded)
│
├── dataset/                     # Face image datasets (created on registration)
│   └── <person_name>/
│       ├── 1.jpg
│       └── ...
│
├── venv/                        # Virtual environment (not committed to git)
│
├── watchlist.json               # Persistent vehicle plate watchlist
├── vehicle_history.json         # Full per-plate visit history
├── appearance_counts.json       # Detection appearance counters
│
├── movement_log.csv             # Object movement alerts log
├── detection.csv                # Per-frame identity detection log
├── vehicle_log.csv              # Vehicle entry/exit event log
└── findings.avi                 # Annotated video output (video mode only)
```

---

## ⚙️ Configuration Constants (`object_detector.py`)

| Constant | Default | Description |
|---|---|---|
| `MOVEMENT_THRESHOLD` | `50 px` | Pixel distance before object movement is flagged |
| `ALERT_COOLDOWN` | `3.0 s` | Minimum seconds between consecutive movement alerts |
| `PLATE_CAPTURE_MIN_W` | `0.15` | Minimum vehicle width fraction for plate read attempt |
| `PLATE_CAPTURE_MAX_W` | `0.70` | Maximum vehicle width fraction for plate read attempt |
| `DIRECTION_SMOOTH_FRAMES` | `5` | Frames averaged to determine vehicle entry/exit direction |
| `FUZZY_MATCH_THRESHOLD` | `0.80` | Character similarity ratio to count as watchlist match |

---

## 🔒 Detection Modes

The GUI and `object_detector.main()` both support a `detection_mode` parameter:

| Mode | Description |
|---|---|
| `people` | Face recognition + object movement only (vehicles ignored) |
| `vehicles` | Vehicle detection + ALPR + watchlist only (people ignored) |
| `both` | Full pipeline — people, vehicles, and object movement *(default)* |

---

## 📝 Notes

- `winsound` is **Windows-only**. The project will not run on Linux/macOS without replacing audio alerts.
- `fast-alpr` downloads ONNX model weights (~50 MB) on first use; an internet connection is required on initial startup.
- The `venv/` directory is excluded from version control via `.gitignore`.
