# Gesture-Based Screen Navigation

A lightweight machine learning pipeline that maps real-time webcam hand gestures to system-level keyboard actions and mouse scroll events. The project uses MediaPipe Hands for skeleton tracking, a Random Forest classifier for static pose recognition, and a sliding spatial buffer for dynamic swipe detection.

## Tech Stack
* Python 3.10–3.12 (MediaPipe `0.10.14` does not support Python 3.13+)
* OpenCV (`cv2`)
* MediaPipe Hands
* Scikit-learn (`1.9.1`, `RandomForestClassifier`)
* Pandas & NumPy
* PyAutoGUI
* Joblib

---

## Environment Setup

Clone the repository and install the required dependencies using `pip`:

```bash
pip install -r requirements.txt
```

If PyAutoGUI fails on Linux environments, make sure `xdotool` or `scrot` dependencies are installed via system package managers. On Windows, no extra native packages are required.

---

## Data Collection

Run the collection script with a target label and a recording session ID:

```bash
python src/collect_data.py --label SELECT --session session1
```

Available label names are `SELECT`, `BACK`, `OPEN`, and `NONE`. Inside the OpenCV window:
* `1`–`4`: Switch label (`1`: `SELECT`, `2`: `BACK`, `3`: `OPEN`, `4`: `NONE`)
* `A`: Start recording frames to the in-memory buffer
* `T`: Stop recording (keeps buffered frames)
* `S`: Append buffered frames to `data/gestures.csv` and clear buffer
* `C`: Clear buffered frames without saving
* `Q` / `Esc`: Quit

Record **at least two distinct `--session` IDs** (e.g. separate sittings or lighting conditions) so training evaluation does not leak adjacent video frames. Legacy CSVs without a `session` column must be re-collected.

> **Lighting Setup Warning:**  
> Collect your training samples under the exact fluorescent lighting environment where you plan to demonstrate or present the project. High-frequency flicker from cheap lab ballast lights creates visual noise that drops MediaPipe landmark detection confidence below the 0.7 threshold. If you collect data under natural sunlight at home and test under flickering lab tube lights, hand tracking will drop keyframes or fail entirely.

---

## Training

Once you have gathered sample frames in `data/gestures.csv`, train the model:

```bash
python src/train_model.py
```

The script loads the 63 normalized 3D landmark features, splits the dataset by `session` using `GroupShuffleSplit` (80/20 session split), fits a 100-tree Random Forest classifier, prints accuracy/classification metrics on the held-out session(s), and exports the model to `gesture_model.pkl`. No latency or accuracy numbers are pre-claimed because results depend on your camera, lighting, and recorded sessions.

## Publishing & Loading the Model (GitHub Release Asset)

`gesture_model.pkl` is git-ignored so large/binary pickle files are not committed to Git history. To share a trained model:

1. Create a GitHub Release (e.g. `v1.0.0`).
2. Attach `gesture_model.pkl` (trained with `scikit-learn==1.9.1`) as a release asset, plus a SHA-256 checksum (`Get-FileHash gesture_model.pkl -Algorithm SHA256` or `sha256sum gesture_model.pkl`).
3. Users download `gesture_model.pkl` into the repository root and verify the checksum before running `python src/main.py`.

> **Security:** Joblib/pickle files can execute arbitrary code when loaded. Only load `gesture_model.pkl` if you trained it yourself or verified it from a trusted release.

---

## Live Execution & Calibration

To start real-time navigation:

```bash
python src/main.py
```

### Gesture-to-Action Mapping

* `SELECT` (held for 5 consecutive frames, confidence ≥ `0.70`): `Enter`
* `BACK` (held for 5 consecutive frames, confidence ≥ `0.70`): `Esc`
* `OPEN` + wrist swipe across 15 frames: left (`Alt+Left`), right (`Alt+Right`), up (`scroll +300`), down (`scroll -300`)
* `NONE` (or confidence < `0.70`): no action

Press `Q`, `Esc`, or close the window to quit. PyAutoGUI fail-safe stays **enabled**: slam the mouse cursor to a screen corner to abort immediately.

### Running Tests

```bash
pytest -v
```

Tests cover landmark normalization, swipe detection, cooldown timing, and confidence gating without requiring a webcam or sending key presses.

### Optional Local Dashboard

A single-page local web dashboard is also available (binds strictly to `127.0.0.1` with cross-site `POST` requests blocked):

```bash
python src/web_app.py
```

Open `http://127.0.0.1:8000` and click **Start Camera** to begin local tracking.

### Privacy & Limits

* **Privacy:** All webcam frames stay on your machine. The desktop scripts (`src/main.py`, `src/collect_data.py`, `src/calibrate.py`) process frames strictly in memory, and `src/web_app.py` binds only to `127.0.0.1` with no external CDN assets or outbound network calls.
* **Limits:** Single hand only; tracking degrades under motion blur, poor lighting, or flickering ballast lights; `OPEN` swipes require steady hand speed and camera-specific threshold tuning (`src/calibrate.py`). No measured latency or accuracy claims are made.

### Calibrating Swipe Thresholds

Dynamic swipes rely on measuring the distance traveled by the wrist (landmark 0) across a 15-frame window when the model classifies an `OPEN` hand shape. Because different 720p webcams ship with different physical Fields of View (FOV) and lens distortion profiles, moving your hand 6 inches horizontally produces significantly different coordinate deltas depending on your hardware and distance from the lens.

To calibrate the swipe trigger for your specific camera, run:

```bash
python src/calibrate.py
```

Adjust the `Threshold x100` slider (default `25` = `0.25`) while performing natural swipes, then update `SWIPE_THRESHOLD_X` / `SWIPE_THRESHOLD_Y` in `src/main.py` to match.

---

## Known Hardware Constraints

* **Frame Dropping at 30 FPS:** Budget 720p webcams suffer from motion blur when moving your arm quickly across the frame. Fast swipes cause MediaPipe to lose tracking for 2 to 4 consecutive frames, which empties or breaks the temporal deque buffer (`collections.deque(maxlen=15)`). Move your hand at a steady, moderate pace for reliable trajectory calculations.
* **Input Flooding & Debounce Logic:** Because an open palm gesture persists across multiple consecutive camera frames at 30 FPS, a single swipe motion would fire the target hotkey 5 to 10 times in less than half a second. To prevent flooding your OS event loop with repeated key events, we built a 1.5-second refractory timer using `time.time()`. Once any static command or dynamic swipe fires, `last_action_time` updates, blocking subsequent triggers until the 1.5-second cooldown expires.
* **Buffer Purging:** Every trigger event forces a call to `wrist_buffer.clear()`. This purges residual coordinate history so that leftover spatial points do not immediately trigger a secondary false swipe when the cooldown ends.
