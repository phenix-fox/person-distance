# depth_selflearn

Person distance estimation from a single camera.

**Depth Anything V2** (metric depth) + **YOLOv8** person detection, with an
online self-learning calibrator that improves every time you tell it the true
distance of a person.

---

## What it does

- Detects people with YOLOv8 (`yolov8n.pt`).
- Estimates metric depth with Depth Anything V2 (Small / Base / Large).
- Fuses three estimators, weighted by their measured error:
  - **H** – pinhole height model `distance = f * real_height / box_height`
  - **D** – depth power-law correction
  - **R** – ridge regression on image features (needs >= 8 samples)
- Every new teaching sample is appended to `distance_samples.csv` and the
  model is retrained and saved to `distance_model.json` immediately.
- Shows a telemetry bar (FPS, GFLOP/frame, GFLOPS, app RAM, system RAM, CPU,
  GPU memory) and writes a CSV log every 0.5 s to `telemetry_logs/`.

## How to teach it

1. Start the program.
2. Enter the person's height in metres (e.g. `1.72`) when asked,
   or pass `--person-height 1.72`.
3. Put that person at a spot whose distance you measured with a tape/laser.
4. **Left-click the person's box**, type the true distance (e.g. `4.5`) in the
   pop-up and press **OK**.
5. Repeat at several distances and positions. Accuracy improves as samples grow.

| Key / action | Function |
|---|---|
| left click on person | enter true distance |
| `h` | change person height |
| `u` | undo last sample |
| `q` | quit |

## Files

| File | Purpose |
|---|---|
| `depth_selflearn.py` | main program |
| `requirements.txt` | Python dependencies |
| `yolov8n.pt` | YOLOv8 weights (auto-downloaded if missing) |
| `distance_samples.csv` | accumulated teaching samples |
| `distance_model.json` | learned model + history |
| `telemetry_logs/` | runtime telemetry CSV/PNG (generated) |

## Install on Ubuntu 22.04.5 LTS

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip python3-tk \
  libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libxcb-xinerama0 \
  libgomp1 v4l-utils ffmpeg git

git clone https://github.com/<your-user>/<your-repo>.git
cd <your-repo>

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

# CPU-only PyTorch (small download)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

Verify:

```bash
python -c "import cv2, torch, transformers, ultralytics, psutil, tkinter; print('OK')"
```

## Check the camera

```bash
v4l2-ctl --list-devices
ls -l /dev/video*
python -c "import cv2; c=cv2.VideoCapture(0); print(c.isOpened()); c.release()"
```

Permission problem (`Permission denied` on `/dev/video*`):

```bash
sudo usermod -aG video $USER    # then log out / log in
```

## Run

```bash
source .venv/bin/activate

# built-in / first camera
python depth_selflearn.py --source 0 --person-height 1.72

# external 1280x720 camera
python depth_selflearn.py --source 0 --cam-width 1280 --cam-height 720 --person-height 1.72

# outdoor scene
python depth_selflearn.py --source 0 --metric outdoor --person-height 1.72

# video file (click calibration still works)
python depth_selflearn.py --source /home/user/videos/test.mp4
```

Useful options:

| Option | Default | Meaning |
|---|---|---|
| `--source` | `1` | camera index, video file, or stream URL |
| `--model` | `Small` | depth model: `Small`, `Base`, `Large` |
| `--metric` | `indoor` | `indoor` or `outdoor` |
| `--width` / `--height` | `518` / `392` | depth input size (multiples of 14) |
| `--cam-width` / `--cam-height` | `640` / `480` | requested camera resolution |
| `--person-height` | ask | person height in metres |
| `--conf` | `0.35` | YOLO confidence threshold |
| `--threads` | `0` | torch CPU threads (0 = auto) |
| `--smooth` | `0.5` | distance smoothing, 0..0.9 |

On first run the depth model (~100 MB) is downloaded to `~/.cache/huggingface`.

## Remote desktop (NoMachine) notes

- The OpenCV window and Tkinter pop-up work over NoMachine, but the **camera
  must be attached to the Ubuntu machine**, not to the client PC.
- Ubuntu VM (VirtualBox/VMware): enable USB 3.0 and pass the webcam to the VM.
- No camera available: use a video file or a phone IP camera
  (`http://<phone-ip>:8080/video`).

If the window fails to open on a Wayland session:

```bash
QT_QPA_PLATFORM=xcb python depth_selflearn.py --source 0
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Could not open video source` | try `--source 1/2/4`, check `v4l2-ctl --list-devices`, close other apps using the camera |
| Black frames | use `--source /dev/video0` or another index |
| `No module named tkinter` | `sudo apt install python3-tk`, recreate venv |
| `xcb` / Qt plugin error | install libs above, use `QT_QPA_PLATFORM=xcb` |
| Low FPS on CPU | `--width 322 --height 322`, close other apps, or install CUDA PyTorch |
| Model download slow | copy `~/.cache/huggingface` from another machine |

## Optional: NVIDIA GPU

```bash
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.cuda.is_available())"
```

CUDA is used automatically when available.
