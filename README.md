# Smart Density Traffic Analyzer

This project is a research-oriented academic implementation of a **Smart Density Traffic Analyzer** with an optional **traffic signal optimization** module for suitable scenes.

It is structured around two operating modes:

- `Density Analysis Mode`
- `Signal Optimization Mode` when the scene supports controlled traffic signaling

The code is intentionally modular so you can plug in:

- YOLO for vehicle detection
- SORT for vehicle tracking
- Real traffic video frames
- Future LSTM-based prediction

## Current capabilities

- Vehicle type weighting for density calculation
- Lane-wise density computation before the stop line
- Rolling traffic history buffer
- Moving-average placeholder prediction
- Traditional fixed-timer signal logic
- Intelligent predictive signal logic
- Side-by-side metrics comparison
- Demo simulation loop with synthetic detections
- Extra 4-way intersection simulation mode

## Research-style pipeline

The implementation now follows a paper-style traffic analysis pipeline:

1. `Vehicle Detection`
2. `Vehicle Tracking`
3. `Lane Group Detection`
4. `Dominant Motion Direction Estimation`
5. `Scene Classification`
6. `Weighted Traffic Density Analysis`
7. `Temporal Density Prediction`
8. `Optional Signal Optimization`

This makes the project suitable for both:

- general traffic density analysis on road videos
- adaptive signal optimization on intersection-like videos

## Operating modes

### Density Analysis Mode

Used when the video looks like:

- single-lane traffic
- opposite-direction road traffic
- mixed-direction multilane traffic
- non-intersection scenes

In this mode, the project still performs:

- detection
- tracking
- lane analysis
- density analysis
- prediction

But signal comparison is disabled.

### Signal Optimization Mode

Used only when the scene looks suitable for controlled signaling, such as:

- same-direction approach lanes
- intersection-like incoming flows

In this mode, the project compares:

- fixed traditional timing
- predictive density-aware timing

## Project structure

```text
media/
  your_videos_here.mp4
src/
  intelligent_traffic_management/
    __init__.py
    config.py
    models.py
    density.py
    history.py
    predictor.py
    signals.py
    controller.py
    media_utils.py
main.py
requirements.txt
```

## How to run

1. Create a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the demo:

```bash
python main.py
```

4. Run with a real video from the `media` folder:

```bash
python main.py --video traffic.mp4
```

Optional:

```bash
python main.py --video traffic.mp4 --max-frames 300
```

Show the live dashboard:

```bash
python main.py --video traffic.mp4 --detector motion --predictor pseudo_lstm --show
```

If you want the window to fill more of the screen when resized or maximized:

```bash
python main.py --video traffic.mp4 --detector yolo --weights yolo11n.pt --predictor pseudo_lstm --show --fill-window
```

Tune video calibration from the command line:

```bash
python main.py --video traffic.mp4 --detector motion --incoming-ratio 0.55 --stop-line-ratio 0.45 --min-contour-area 1200
```

Choose a detector mode:

```bash
python main.py --video traffic.mp4 --detector motion
```

YOLO detector mode:

```bash
python main.py --video traffic.mp4 --detector yolo --weights yolo11n.pt
```

Choose a prediction mode:

```bash
python main.py --video traffic.mp4 --detector motion --predictor pseudo_lstm
```

Run the extra 4-way intersection simulation:

```bash
python main.py --simulate-4way --show
```

This uses this project's own timing and prediction logic for a 4-way junction demo.

If you want the original reference repo simulation as a separate visual reference:

```bash
python main.py --simulate-4way-repo
```

## How to connect your real CV pipeline

Put your input videos inside the project-level `media` folder:

```text
C:\Users\suraa\Documents\New project\media
```

The app now looks there first. If that folder is empty, it falls back to the older package media folder.

The project now supports a real video-input flow. It opens a file from the project `media` folder and processes frames in sequence.

At this stage:

- video loading is real
- frame iteration is real
- traffic logic pipeline is real
- `demo` detector produces synthetic detections
- `motion` detector uses OpenCV background subtraction as a temporary bridge
- `yolo` detector uses Ultralytics YOLO plus a lightweight SORT-style tracker fallback
- `moving_average` predictor is the current baseline
- `pseudo_lstm` predictor is a trend-aware placeholder for the future trained LSTM version

This project is now presented as a **Smart Density Traffic Analyzer** first. Signal optimization is treated as an optional feature that only activates for scene types that look suitable for controlled traffic signaling.

The `motion` detector is not a replacement for YOLO + SORT. It is only there so you can test real video flow, lane density, history, and prediction on actual footage before integrating the full model pipeline.

The `yolo` detector is the new real CV path. It:

- detects `car`, `motorcycle`, `bus`, and `truck`
- assigns stable IDs with a lightweight tracker fallback
- maps detections into lane 1 or lane 2
- classifies incoming/outgoing and before-stop-line state
- feeds weighted density into the smart controller
- can be visualized live with the OpenCV dashboard

## Are we on track for LSTM and automatic lane detection?

Yes.

- The project now has a dedicated predictor layer, so a real LSTM model can later replace the placeholder predictor without rewriting the traffic controller.
- The motion detector now supports automatic lane split estimation, which is a first step toward automatic lane detection.
- Final comparison metrics include total processed vehicles and per-lane service counts for both traditional and intelligent systems.

## Recommended command

```bash
python main.py --video traffic.mp4 --detector motion --predictor pseudo_lstm --max-frames 300
```

## YOLO setup notes

To use YOLO mode you need:

1. `opencv-python`
2. `ultralytics`
3. a YOLO weights file such as `yolo11n.pt`

Example:

```bash
python main.py --video traffic.mp4 --detector yolo --weights yolo11n.pt --predictor pseudo_lstm --max-frames 300
```

If the detector cannot load YOLO, the project will fall back to demo mode with a readable error message.

## Live comparison view

Use `--show` during video mode to open a live dashboard window. It displays:

- the video frame with detection boxes
- automatic lane split line
- detected lane guide lines
- stop line and incoming/outgoing region markers
- traditional signal status
- intelligent signal status
- lane-by-lane traffic lights with `GREEN / YELLOW / RED` states and timers
- current and predicted densities
- final comparison metrics as they update

Press `q` to close the dashboard window early.

The in-project 4-way simulation supports `--show`. It opens a separate visual dashboard with:

- one traditional 4-way controller
- one AI predictive 4-way controller
- north, east, south, and west queue counts
- red, yellow, and green traffic lights
- processed totals and predicted demand

## CSV exports

Each run now exports CSV files by default to the `outputs` folder:

- `traffic_history.csv`
- `comparison_summary.csv`

Example:

```bash
python main.py --video traffic.mp4 --detector motion --predictor pseudo_lstm --export-dir outputs
```

The history CSV includes per-step density, predicted density, signal state, lane split, and processed totals. The summary CSV includes the final comparison metrics plus the detector and predictor settings used for that run.

## Suggested academic framing

Use the project as:

- a `density analyzer` for any traffic video
- a `signal optimizer` only for valid control scenes

That gives you a stronger final narrative:

- the system first understands the traffic scene
- then it decides whether signal optimization is applicable
- otherwise it remains in density-analysis mode

Replace the placeholder detections in `main.py` with YOLO + SORT output and convert each tracked object into a `VehicleDetection`.

Each detection should include:

- unique tracker ID
- class label: `car`, `motorcycle`, `truck`, `bus`
- center position
- whether it is incoming or outgoing

The main controller already expects lane-wise detections and will:

- compute weighted densities
- update traffic history
- predict future demand
- choose the smart lane
- compute green duration
- compare against the traditional signal

## Recommended next steps

1. Add your OpenCV frame reader.
2. Convert YOLO detections into `VehicleDetection`.
3. Add lane-mapping logic from pixel coordinates.
4. Add UI rendering using your two-panel simulation window.
5. Replace moving average with LSTM later.

## Notes

This scaffold preserves the core academic direction:

- computer vision
- traffic analytics
- adaptive and predictive signaling
- measurable comparison between systems
