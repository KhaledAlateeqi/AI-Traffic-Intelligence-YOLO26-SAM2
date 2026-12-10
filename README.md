# AI Traffic Intelligence: YOLO26 + SAM 2.1 + ByteTrack

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO26-111F68)
![SAM 2.1](https://img.shields.io/badge/Segmentation-SAM%202.1%20Tiny-4B0082)
![ByteTrack](https://img.shields.io/badge/Tracking-ByteTrack-2E8B57)
![Supervision](https://img.shields.io/badge/Roboflow-Supervision-6E4AFF)
![Platform](https://img.shields.io/badge/Runs%20on-Kaggle-20BEFF?logo=kaggle&logoColor=white)

An end-to-end computer vision pipeline for traffic video. It detects vehicles with YOLO26, keeps a
stable ID on each vehicle with ByteTrack, segments every tracked vehicle with SAM 2.1 Tiny, and turns
the result into traffic analytics: a line-crossing counter on screen, a per-frame CSV, and YOLO
label exports.

The whole pipeline lives in one notebook, `traffic_intelligence_pipeline.ipynb`.

## Pipeline

```
Input Video -> YOLO26 Detection -> ByteTrack Tracking -> SAM 2.1 Tiny Segmentation -> Line-Crossing Analytics & CSV/YOLO Export
```

| Stage | What happens |
| --- | --- |
| Input video | A traffic clip is read frame by frame. If the sample video is missing, the notebook downloads Roboflow's `vehicles.mp4` example. |
| YOLO26 detection | `yolo26s.pt` runs on each frame at confidence `0.35`, limited to vehicle classes: car (2), motorcycle (3), bus (5), truck (7). |
| ByteTrack tracking | `ByteTrackTracker` from the `trackers` package assigns and keeps a track ID per vehicle, so the same car keeps the same ID while it is in frame. |
| SAM 2.1 Tiny segmentation | `sam2.1_t.pt` is prompted with the tracked bounding boxes, giving an instance mask per vehicle. Masks are drawn as a translucent overlay, coloured per track. |
| Line-crossing analytics | A Roboflow Supervision `LineZone` across the lower part of the frame counts vehicles crossing it, split into in and out. |
| Export | Annotated video, a per-frame CSV, and YOLO txt labels for every 30th frame. |

## Tech stack

- **YOLO26** (`ultralytics`) for real-time vehicle detection
- **ByteTrack** (`trackers`) for multi-object tracking
- **SAM 2.1 Tiny** (`ultralytics` `SAM`) for promptable instance segmentation
- **Roboflow Supervision** for detection utilities, annotators, video I/O and line-zone counting
- **OpenCV** for drawing the on-frame HUD
- **pandas** for the analytics table
- **PyTorch** as the model runtime

## Repository structure

```
.
├── traffic_intelligence_pipeline.ipynb   # the full pipeline
├── requirements.txt                      # Python dependencies
├── .gitignore                            # excludes weights, videos, CSVs and caches
└── README.md
```

Model weights (`*.pt`), demo videos (`*.mp4`) and generated CSVs are intentionally not tracked.
They are downloaded or created when the notebook runs.

## Installation

The notebook was written for Kaggle, where `ultralytics`, `supervision` and `trackers` are installed
in its first cell:

```python
!pip install -q ultralytics supervision trackers
```

To run it locally, install the full set of dependencies:

```bash
pip install -r requirements.txt
```

A CUDA-capable GPU is strongly recommended: the pipeline runs two models per frame.

## Usage

### On Kaggle

1. Create a notebook and upload `traffic_intelligence_pipeline.ipynb`.
2. Turn on a GPU accelerator (a T4 is enough) and enable internet access, so the model weights and
   the sample video can download.
3. Run both cells in order.

### Locally

The paths in the notebook are absolute Kaggle paths (`/kaggle/working/...`). Point them at your own
folders before running:

```python
SOURCE_VIDEO = "sample_traffic.mp4"
OUTPUT_VIDEO = "output/traffic_output.mp4"
OUTPUT_CSV = "output/traffic_analytics.csv"
```

You can also drop in your own footage instead of the downloaded sample.

### Knobs worth tuning

| Setting | Where | Effect |
| --- | --- | --- |
| `VEHICLE_CLASSES` | notebook | Which COCO classes count as vehicles. |
| `conf=0.35` | detector call | Lower it to catch distant vehicles, raise it to cut false positives. |
| `ByteTrackTracker(track_activation_threshold=0.25, minimum_consecutive_frames=1)` | notebook | How easily a new track starts. |
| `LineZone(start=sv.Point(0, h * 0.65), end=sv.Point(w, h * 0.65))` | notebook | Position of the counting line; `0.65` puts it 65% down the frame. |

## Outputs

The notebook writes everything to `/kaggle/working/output/`:

- `traffic_output.mp4` - the annotated video: boxes, track IDs, masks, counting line, and an on-frame
  HUD with active vehicles, total unique vehicles, and in/out counts.
- `traffic_analytics.csv` - one row per frame: `frame`, `active_vehicles`, `total_unique_vehicles`,
  `line_in`, `line_out`.
- `annotations/frame_XXXXX.txt` - YOLO-format detection labels, saved every 30th frame.

## Notes and limitations

- The numbers this pipeline produces depend entirely on the clip it is given. No accuracy figures or
  benchmarks are claimed here.
- The segmentation overlay is applied only when SAM 2.1 returns exactly one mask per detection for
  that frame; otherwise the frame keeps boxes and labels only.
- The sample clip is a public Roboflow Supervision example video, downloaded on first run. For real
  use, point `SOURCE_VIDEO` at your own footage and adjust the counting line to the road layout.
- The line counter is a single straight line; it does not distinguish direction beyond in/out, and
  dense, overlapping traffic can cause track switches that inflate the unique-vehicle count.
