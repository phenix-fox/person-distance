"""
Self-learning person distance estimator
(Depth Anything V2 metric depth + YOLOv8 person detection)

HOW TO TEACH IT
  1. Run the program (camera 1 by default via run_cam1.bat).
  2. The terminal asks for the person's HEIGHT before the camera starts
     (e.g. 1.72).  Press 'h' in the window later to change it.
  3. Have that person stand (or sit) at a spot whose distance you measured
     with a tape / laser meter.
  4. LEFT-CLICK that person's box.  A small pop-up box opens: type the TRUE
     distance in metres (e.g. 4.5) and press OK.
  5. Repeat at many distances / positions.  Every sample is saved to
     distance_samples.csv and the model re-trains immediately.  The next
     run loads all samples, so it keeps improving.

KEYS (in the image window)
  click   enter true distance    h   change person height
  u       undo last sample       q   quit

WHAT IT LEARNS (3 estimators, fused by their measured accuracy)
  H  pinhole height model : distance = f * real_height / box_height
     (learns the camera focal length f; used for standing, uncut boxes)
  D  depth model correction: distance = a * depth_model + b
     (fixes the scale/offset error of the depth network in your scene)
  R  ridge regression on all cues (box height, depth, box shape, foot
     position, cut-off box).  Kicks in after 8 samples; handles seated
     and partially visible people.
  Each estimator's error is measured with leave-one-out cross-validation
  on your samples; more accurate estimators get more weight.  The panel
  shows the current average error so you can watch it improve.
"""

import argparse
import csv
import json
import math
import os
import threading
import time
from datetime import datetime

import cv2
import numpy as np

SAMPLE_FIELDS = [
    "timestamp", "true_dist", "person_h", "hn", "wn", "foot",
    "clipped", "depth", "frame_w", "frame_h", "n_frames",
]

DEFAULT_PERSON_HEIGHT = 1.70
DEFAULT_FOCAL_NORM = 1.07     # focal length / frame height (~50 deg vertical FOV)
PRIOR_ERR = {"H": 0.50, "D": 0.35, "R": 1.0}   # log-error used before enough data
STANDING_ASPECT = 1.8         # box_h / box_w above this = standing person


# ----------------------------------------------------------------------------
# Learning
# ----------------------------------------------------------------------------
def _f(s, k, default=0.0):
    try:
        return float(s.get(k, default))
    except (TypeError, ValueError):
        return default


def is_standing(s):
    hn, wn = _f(s, "hn"), _f(s, "wn")
    return wn > 0 and hn / wn >= STANDING_ASPECT and not int(_f(s, "clipped"))


def ridge_row(s):
    hn = max(_f(s, "hn"), 1e-4)
    wn = max(_f(s, "wn"), 1e-4)
    H = _f(s, "person_h", DEFAULT_PERSON_HEIGHT) or DEFAULT_PERSON_HEIGHT
    depth = max(_f(s, "depth"), 0.05)
    return [
        math.log(H / hn),
        math.log(depth),
        math.log(hn / wn),
        _f(s, "clipped"),
        _f(s, "foot"),
    ]


def fit_height(samples):
    vals = [
        math.log(s["true_dist"] * s["hn"] / s["person_h"])
        for s in samples if is_standing(s) and s["hn"] > 0
    ]
    if not vals:
        return None
    return {"f": float(math.exp(np.median(vals))), "n": len(vals)}


def pred_height(p, s):
    # Not used until it has learned the camera focal length from a standing
    # person: an untrained guess (esp. with a wide-angle lens) is very wrong.
    if not p or not is_standing(s) or s["hn"] <= 0:
        return None
    return p["f"] * s["person_h"] / s["hn"]


def fit_depth(samples):
    """Power-law correction  true = a * depth^b  (fitted in log space).

    Always positive, works at close range, and copes with the depth model
    being too short far away and too long close up.  Outlier samples
    (bad measurements) are down-weighted.
    """
    pts = [(s["depth"], s["true_dist"]) for s in samples if s["depth"] > 0.02]
    if not pts:
        return None
    lx = np.log([p[0] for p in pts])
    ly = np.log([p[1] for p in pts])
    if len(pts) < 4 or np.ptp(lx) < 0.4:
        a = float(np.exp(np.median(ly - lx)))          # scale only
        return {"a": a, "b": 1.0, "n": len(pts)}
    w = np.ones_like(lx)
    for _ in range(3):                                  # robust re-weighting
        b, la = np.polyfit(lx, ly, 1, w=w)
        r = ly - (la + b * lx)
        mad = np.median(np.abs(r)) + 1e-3
        w = 1.0 / np.maximum(1.0, np.abs(r) / (2.5 * mad))
    b = float(np.clip(b, 0.3, 3.0))
    la = float(np.average(ly - b * lx, weights=w))
    return {"a": float(np.exp(la)), "b": b, "n": len(pts)}


def pred_depth(p, s):
    if s["depth"] <= 0.02:
        return None
    a, b = (p["a"], p["b"]) if p else (1.0, 1.0)
    return float(np.clip(a * s["depth"] ** b, 0.1, 200.0))


def fit_ridge(samples, lam=1.0, min_n=8):
    if len(samples) < min_n:
        return None
    X = np.array([ridge_row(s) for s in samples], dtype=np.float64)
    y = np.log(np.array([s["true_dist"] for s in samples], dtype=np.float64))
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-6] = 1.0
    Z = (X - mu) / sd
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    w = np.linalg.solve(A, Z.T @ (y - y.mean()))
    return {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(),
            "b": float(y.mean()), "n": len(samples)}


def pred_ridge(p, s):
    if not p:
        return None
    z = (np.array(ridge_row(s)) - np.array(p["mu"])) / np.array(p["sd"])
    return float(np.clip(math.exp(p["b"] + float(z @ np.array(p["w"]))), 0.1, 200.0))


ESTIMATORS = {
    "H": (fit_height, pred_height),
    "D": (fit_depth, pred_depth),
    "R": (fit_ridge, pred_ridge),
}


class DistanceLearner:
    def __init__(self, samples=None):
        self.samples = list(samples or [])
        self.train()

    def train(self):
        self.params = {k: fit(self.samples) for k, (fit, _) in ESTIMATORS.items()}
        self.loo = self._leave_one_out()

    def _leave_one_out(self):
        """Honest accuracy: predict each sample with a model trained without it."""
        n = len(self.samples)
        preds = {k: [None] * n for k in ESTIMATORS}
        if n >= 2:
            for i in range(n):
                rest = self.samples[:i] + self.samples[i + 1:]
                for k, (fit, pred) in ESTIMATORS.items():
                    p = fit(rest)
                    if p is None and k == "R":
                        continue
                    preds[k][i] = pred(p, self.samples[i])

        stats = {}
        for k in ESTIMATORS:
            pairs = [(p, s["true_dist"]) for p, s in zip(preds[k], self.samples) if p]
            if len(pairs) >= 2:
                le = [math.log(p / t) for p, t in pairs]
                stats[k] = {
                    "log_rmse": float(np.sqrt(np.mean(np.square(le)))),
                    "mae": float(np.mean([abs(p - t) for p, t in pairs])),
                    "n": len(pairs),
                }
        self.err = {k: (stats[k]["log_rmse"] if k in stats and stats[k]["n"] >= 3
                        else PRIOR_ERR[k]) for k in ESTIMATORS}
        # with only 1-2 standing samples, trust height less than the depth map
        if self.params["H"] and self.params["H"]["n"] < 3:
            self.err["H"] = max(self.err["H"], self.err["D"] * 1.5)

        fused = []
        for i, s in enumerate(self.samples):
            est = {k: preds[k][i] for k in ESTIMATORS if preds[k][i]}
            f = self._fuse(est)
            if f:
                fused.append((f, s["true_dist"]))
        if len(fused) >= 2:
            stats["fused"] = {
                "mae": float(np.mean([abs(p - t) for p, t in fused])),
                "mape": float(np.mean([abs(p - t) / t for p, t in fused]) * 100),
                "n": len(fused),
            }
        return stats

    def _fuse(self, est):
        if not est:
            return None
        num = den = 0.0
        for k, d in est.items():
            w = 1.0 / (self.err[k] ** 2 + 1e-4)
            num += w * math.log(d)
            den += w
        return math.exp(num / den)

    def estimate(self, s):
        est = {}
        for k, (_, pred) in ESTIMATORS.items():
            v = pred(self.params[k], s)
            if v:
                est[k] = v
        return self._fuse(est), est

    def correct_depth_map(self, depth):
        p = self.params["D"]
        if not p:
            return depth
        return p["a"] * np.power(np.maximum(depth, 0.02), p["b"])

    def add(self, s):
        self.samples.append(s)
        self.train()

    def undo(self):
        if self.samples:
            s = self.samples.pop()
            self.train()
            return s
        return None

    def summary_lines(self):
        n = len(self.samples)
        lines = [f"Samples: {n}"]
        for k, name in (("H", "Height"), ("D", "Depth"), ("R", "Ridge")):
            st = self.loo.get(k)
            if st:
                lines.append(f" {k} {name:<6} err {st['mae']:.2f} m (n={st['n']})")
            elif k == "R" and n < 8:
                lines.append(f" {k} {name:<6} needs {8 - n} more")
            elif k == "H" and not self.params["H"]:
                lines.append(f" {k} {name:<6} OFF: needs a STANDING full-body sample")
            else:
                lines.append(f" {k} {name:<6} prior")
        fs = self.loo.get("fused")
        if fs:
            lines.append(f"FUSED avg err {fs['mae']:.2f} m ({fs['mape']:.1f}%)")
        else:
            lines.append("FUSED avg err: need 2+ samples")
        ph, pd = self.params["H"], self.params["D"]
        lines.append(f"f={ph['f'] if ph else DEFAULT_FOCAL_NORM:.3f}  "
                     f"depth={pd['a'] if pd else 1:.2f}*d^{pd['b'] if pd else 1:.2f}")
        return lines


def load_samples(path):
    if not path or not os.path.exists(path):
        return []
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                s = {k: float(row[k]) for k in SAMPLE_FIELDS if k != "timestamp"}
                s["timestamp"] = row.get("timestamp", "")
                if s["true_dist"] > 0 and s["hn"] > 0:
                    out.append(s)
            except (KeyError, ValueError, TypeError):
                continue
    return out


def write_samples(path, samples):
    if not path:
        return
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SAMPLE_FIELDS)
        w.writeheader()
        for s in samples:
            w.writerow({k: s.get(k, "") for k in SAMPLE_FIELDS})
    os.replace(tmp, path)


def save_model(path, learner, session_id):
    if not path:
        return
    history = []
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                history = json.load(f).get("history", [])
        except (OSError, ValueError):
            history = []
    fs = learner.loo.get("fused")
    entry = {"session": session_id, "samples": len(learner.samples),
             "mae_m": fs["mae"] if fs else None, "mape": fs["mape"] if fs else None}
    history = [h for h in history if h.get("session") != session_id] + [entry]
    data = {"saved_at": datetime.now().isoformat(timespec="seconds"),
            "params": learner.params, "errors": learner.loo, "history": history}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return history


def load_history(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("history", [])
    except (OSError, ValueError):
        return []


# ----------------------------------------------------------------------------
# Vision helpers
# ----------------------------------------------------------------------------
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_depth_model(size, metric, threads):
    import torch
    from transformers import AutoModelForDepthEstimation

    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = f"depth-anything/Depth-Anything-V2-Metric-{metric.capitalize()}-{size}-hf"
    print(f"Loading {name} on {device.upper()}...")
    model = AutoModelForDepthEstimation.from_pretrained(name).to(device).eval()
    if device == "cpu":
        n = threads if threads > 0 else max(2, (os.cpu_count() or 4) // 2)
        torch.set_num_threads(n)
        print(f"Using {n} CPU threads.")
    else:
        model = model.half()
    return model, device


def estimate_depth(model, device, frame_bgr, width, height):
    import torch

    img = cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    t = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)
    if device == "cuda":
        t = t.half()
    with torch.inference_mode():
        d = model(pixel_values=t).predicted_depth
    return d.squeeze().float().cpu().numpy()


def box_depth(depth, box, fw, fh):
    """Median depth over the person's torso (avoids background at box edges)."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    sx1, sx2 = x1 + 0.3 * bw, x2 - 0.3 * bw
    sy1, sy2 = y1 + 0.15 * bh, y1 + 0.65 * bh
    rh, rw = depth.shape
    px1 = int(np.clip(sx1 * rw / fw, 0, rw - 1))
    px2 = int(np.clip(sx2 * rw / fw, px1 + 1, rw))
    py1 = int(np.clip(sy1 * rh / fh, 0, rh - 1))
    py2 = int(np.clip(sy2 * rh / fh, py1 + 1, rh))
    patch = depth[py1:py2, px1:px2]
    return float(np.median(patch)) if patch.size else 0.0


def person_features(box, depth, fw, fh, person_h):
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, x2 = max(0.0, x1), min(float(fw), x2)
    y1, y2 = max(0.0, y1), min(float(fh), y2)
    return {
        "hn": (y2 - y1) / fh,
        "wn": (x2 - x1) / fh,
        "foot": y2 / fh,
        # cut off by ANY frame edge -> box height is not the full person
        "clipped": float(y1 <= 2 or y2 >= fh - 3 or x1 <= 2 or x2 >= fw - 3),
        "depth": box_depth(depth, (x1, y1, x2, y2), fw, fh),
        "frame_w": float(fw),
        "frame_h": float(fh),
        "person_h": person_h,
    }


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class Tracker:
    """Keeps a stable ID per person and smooths their distance over time."""

    def __init__(self, alpha=0.5):
        self.tracks, self.next_id, self.alpha = {}, 1, alpha

    def update(self, dets):
        used = set()
        for d in sorted(dets, key=lambda d: -d["conf"]):
            best, best_iou = None, 0.3
            for tid, t in self.tracks.items():
                if tid in used:
                    continue
                v = iou(d["box"], t["box"])
                if v > best_iou:
                    best, best_iou = tid, v
            if best is None:
                best = self.next_id
                self.next_id += 1
                self.tracks[best] = {"box": d["box"], "dist": d["distance"], "miss": 0}
            t = self.tracks[best]
            if d["distance"] and t["dist"]:
                t["dist"] = self.alpha * t["dist"] + (1 - self.alpha) * d["distance"]
            else:
                t["dist"] = d["distance"]
            t["box"], t["miss"] = d["box"], 0
            d["id"], d["distance"] = best, t["dist"]
            used.add(best)
        for tid in list(self.tracks):
            if tid not in used:
                self.tracks[tid]["miss"] += 1
                if self.tracks[tid]["miss"] > 10:
                    del self.tracks[tid]


def band_color(d):
    if d < 2:
        return (0, 0, 255)
    if d < 5:
        return (0, 128, 255)
    if d < 10:
        return (0, 255, 255)
    if d < 15:
        return (0, 255, 0)
    return (255, 200, 0)


def colorize(depth, lo, hi):
    n = np.clip((depth - lo) / max(hi - lo, 1e-3), 0, 1)
    img = ((1.0 - n) * 255).astype(np.uint8)          # near = bright/red
    return cv2.applyColorMap(img, cv2.COLORMAP_TURBO)


def draw_depth_legend(img, lo, hi):
    h, w = img.shape[:2]
    x, y, bw, bh = w - 40, 40, 18, h - 80
    for i in range(bh):
        v = int((1.0 - i / max(bh - 1, 1)) * 255)
        c = cv2.applyColorMap(np.array([[v]], np.uint8), cv2.COLORMAP_TURBO)[0, 0]
        cv2.line(img, (x, y + i), (x + bw, y + i), tuple(int(k) for k in c), 1)
    cv2.rectangle(img, (x, y), (x + bw, y + bh), (255, 255, 255), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for txt, ty in ((f"{lo:.1f}m", y - 8), (f"{hi:.1f}m", y + bh + 18)):
        (tw, _), _ = cv2.getTextSize(txt, font, 0.45, 1)
        cv2.putText(img, txt, (x + bw - tw, ty), font, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, (x + bw - tw, ty), font, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def put(img, text, org, scale=0.5, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_panel(fh, dets, learner, history, ui):
    pw = 460
    p = np.full((fh, pw, 3), 28, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    x, y = 12, 28
    cv2.putText(p, "Person distance (self-learning)", (x, y), font, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
    y += 26
    cv2.putText(p, "ID", (x, y), font, 0.48, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(p, "Dist(m)", (x + 38, y), font, 0.48, (170, 170, 170), 1, cv2.LINE_AA)
    for i, k in enumerate("HDR"):
        cv2.putText(p, k, (x + 150 + i * 70, y), font, 0.48, (170, 170, 170), 1, cv2.LINE_AA)
    y += 8
    cv2.line(p, (x, y), (pw - 12, y), (80, 80, 80), 1)
    y += 20
    if not dets:
        cv2.putText(p, "No person detected", (x, y), font, 0.5, (140, 140, 140), 1, cv2.LINE_AA)
        y += 22
    for d in dets[:6]:
        est = d["est"]
        sel = d["id"] == ui["sel"]
        for i, k in enumerate("HDR"):
            txt = f"{est[k]:.2f}" if k in est else "-"
            cv2.putText(p, txt, (x + 140 + i * 70, y), font, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(p, f"{d['id']:<3}", (x, y), font, 0.5, (255, 0, 255) if sel else (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(p, f"{d['distance']:6.2f}", (x + 38, y), font, 0.55, band_color(d["distance"]), 2, cv2.LINE_AA)
        y += 22

    y = max(y + 10, fh - 290)
    cv2.putText(p, "Learning (leave-one-out error)", (x, y), font, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    y += 8
    cv2.line(p, (x, y), (pw - 12, y), (80, 80, 80), 1)
    y += 20
    for line in learner.summary_lines():
        color = (120, 255, 120) if line.startswith("FUSED") else (225, 225, 225)
        cv2.putText(p, line, (x, y), font, 0.46, color, 1, cv2.LINE_AA)
        y += 19
    runs = [h for h in history if h.get("mae_m") is not None][-3:]
    if runs:
        txt = "Runs: " + "  ".join(f"{h['samples']}s:{h['mae_m']:.2f}m" for h in runs)
        cv2.putText(p, txt, (x, y), font, 0.42, (150, 200, 255), 1, cv2.LINE_AA)
        y += 19

    # input box
    by = fh - 70
    cv2.rectangle(p, (x - 4, by - 4), (pw - 8, fh - 8), (60, 60, 60), -1)
    msg1 = f"Person height: {ui['last_h']:.2f} m   (h = change)"
    msg2 = "Click person -> enter distance | u=undo q=quit"
    cv2.putText(p, msg1, (x, by + 18), font, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(p, msg2, (x, by + 44), font, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    if ui["flash"] and time.time() < ui["flash_until"]:
        cv2.putText(p, ui["flash"], (x, by - 12), font, 0.46, (120, 255, 120), 1, cv2.LINE_AA)
    return p


def open_camera(source, w, h):
    if source.isdigit():
        idx = int(source)
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap = cv2.VideoCapture(idx)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source {source}. Try --source 0")
    if source.isdigit():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap



# ----------------------------------------------------------------------------
# System stats (RAM / CPU / FLOPs)
# ----------------------------------------------------------------------------
def measure_flops(depth_model, device, width, height, yolo, imgsz=640):
    """One-time cost per frame in GFLOP for the depth model and YOLO."""
    depth_g = yolo_g = 0.0
    try:
        import torch
        from torch.utils.flop_counter import FlopCounterMode
        dtype = next(depth_model.parameters()).dtype
        x = torch.zeros(1, 3, height, width, device=device, dtype=dtype)
        with torch.inference_mode(), FlopCounterMode(display=False) as fc:
            depth_model(pixel_values=x)
        depth_g = fc.get_total_flops() / 1e9
    except Exception as exc:
        print(f"  (depth FLOP count failed: {exc})")
    try:
        from ultralytics.utils.torch_utils import get_flops
        yolo_g = float(get_flops(yolo.model, imgsz))
    except Exception as exc:
        print(f"  (YOLO FLOP count failed: {exc})")
    return depth_g, yolo_g


TELEMETRY_FIELDS = ["time", "elapsed_s", "app_ram_gb", "sys_ram_used_gb", "sys_ram_total_gb",
                    "sys_ram_pct", "cpu_pct", "gpu_ram_gb", "gflop_per_frame", "gflops",
                    "cam_fps", "depth_fps", "persons", "samples"]


class SysStats:
    """Measures RAM / CPU / FLOPS every 0.5 s and logs them to a CSV file."""

    def __init__(self, gflop_per_frame, device, log_dir="telemetry_logs"):
        self.gflop = gflop_per_frame
        self.device = device
        self.vals = {}
        self.t = 0.0
        self.t0 = time.time()
        try:
            import psutil
            self.ps = psutil
            self.proc = psutil.Process(os.getpid())
            psutil.cpu_percent(None)
        except ImportError:
            self.ps = None
            print("  psutil not installed -> RAM/CPU not shown (pip install psutil)")
        self.log_file = self.log = self.writer = None
        if log_dir:
            try:
                os.makedirs(log_dir, exist_ok=True)
                name = datetime.now().strftime("telemetry_%Y-%m-%d_%H-%M-%S.csv")
                self.log_file = os.path.abspath(os.path.join(log_dir, name))
                self.log = open(self.log_file, "w", newline="", encoding="utf-8")
                self.writer = csv.DictWriter(self.log, fieldnames=TELEMETRY_FIELDS)
                self.writer.writeheader()
                print(f"Logging telemetry to {self.log_file}")
            except OSError as exc:
                print(f"  could not create telemetry log: {exc}")

    def update(self, depth_fps, cam_fps=0.0, persons=0, samples=0):
        now = time.time()
        if now - self.t < 0.5:
            return self.vals
        self.t = now
        v, row = {}, {"time": datetime.now().isoformat(timespec="seconds"),
                      "elapsed_s": round(now - self.t0, 2)}
        if self.ps:
            vm = self.ps.virtual_memory()
            app = self.proc.memory_info().rss / 1e9
            cpu = self.ps.cpu_percent(None)
            v["App RAM"] = f"{app:.2f} GB"
            v["Sys RAM"] = f"{vm.used / 1e9:.1f}/{vm.total / 1e9:.1f} GB ({vm.percent:.0f}%)"
            v["CPU"] = f"{cpu:.0f}%"
            row.update(app_ram_gb=round(app, 3), sys_ram_used_gb=round(vm.used / 1e9, 3),
                       sys_ram_total_gb=round(vm.total / 1e9, 3), sys_ram_pct=vm.percent,
                       cpu_pct=cpu)
        if self.device == "cuda":
            try:
                import torch
                g = torch.cuda.memory_allocated() / 1e9
                v["GPU RAM"] = f"{g:.2f} GB"
                row["gpu_ram_gb"] = round(g, 3)
            except Exception:
                pass
        if self.gflop > 0:
            v["Model"] = f"{self.gflop:.1f} GFLOP/frame"
            v["Speed"] = f"{self.gflop * depth_fps:.1f} GFLOPS"
            row.update(gflop_per_frame=round(self.gflop, 2),
                       gflops=round(self.gflop * depth_fps, 2))
        row.update(cam_fps=round(cam_fps, 2), depth_fps=round(depth_fps, 2),
                   persons=persons, samples=samples)
        if self.writer:
            try:
                self.writer.writerow(row)
                self.log.flush()          # so the plotter can read it live
            except (OSError, ValueError):
                pass
        self.vals = v
        return v

    def close(self):
        if self.log:
            self.log.close()
            print(f"Telemetry CSV saved: {self.log_file}")


def draw_stats_bar(width, vals, height=56):
    """Big, high-contrast bar: label in grey, value in bright colour."""
    bar = np.full((height, width, 3), 12, np.uint8)
    cv2.line(bar, (0, 0), (width, 0), (90, 90, 90), 2)
    if not vals:
        return bar
    font = cv2.FONT_HERSHEY_SIMPLEX
    colors = {"App RAM": (0, 255, 255), "Sys RAM": (0, 200, 255), "CPU": (255, 255, 0),
              "GPU RAM": (255, 160, 255), "Model": (120, 255, 120), "Speed": (80, 255, 80)}
    items = [(k + ": ", v, colors.get(k, (255, 255, 255))) for k, v in vals.items()]
    gap = 40
    scale = 0.9
    while scale > 0.4:
        total = sum(cv2.getTextSize(a + b, font, scale, 2)[0][0] for a, b, _ in items) + gap * (len(items) - 1)
        if total <= width - 30:
            break
        scale -= 0.05
    x, y = 15, height // 2 + int(12 * scale)
    for label, value, col in items:
        cv2.putText(bar, label, (x, y), font, scale, (190, 190, 190), 2, cv2.LINE_AA)
        x += cv2.getTextSize(label, font, scale, 2)[0][0]
        cv2.putText(bar, value, (x, y), font, scale, col, 2, cv2.LINE_AA)
        x += cv2.getTextSize(value, font, scale, 2)[0][0] + gap
    return bar


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------
def ask_popup(title, prompt, initial=None, minv=0.2, maxv=100.0):
    """Small pop-up box asking for one number. Falls back to the terminal."""
    try:
        import tkinter as tk
        from tkinter import simpledialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.lift()
        val = simpledialog.askfloat(title, prompt, parent=root, initialvalue=initial,
                                    minvalue=minv, maxvalue=maxv)
        root.destroy()
        return val
    except Exception:
        return ask_console(prompt, None, minv, maxv)


def ask_console(prompt, default, minv, maxv):
    while True:
        raw = input(f"{prompt} " + (f"[Enter = {default}]: " if default else ": ")).strip()
        if raw == "" and default is not None:
            return default
        if raw == "":
            return None
        try:
            v = float(raw.replace(",", "."))
        except ValueError:
            print("  Please type a number, e.g. 1.72")
            continue
        if v > 3 and maxv <= 3:
            v /= 100.0                      # typed in cm, e.g. 172
        if minv <= v <= maxv:
            return v
        print(f"  Must be between {minv} and {maxv}")


def run(args):
    from ultralytics import YOLO

    learner = DistanceLearner(load_samples(args.samples))
    session_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    history = load_history(args.model_file)
    print(f"Loaded {len(learner.samples)} samples from {args.samples}")
    for line in learner.summary_lines():
        print("  " + line)

    # ---- person height is asked BEFORE the camera starts ----
    if args.person_height:
        person_h = args.person_height
    else:
        prev = learner.samples[-1]["person_h"] if learner.samples else DEFAULT_PERSON_HEIGHT
        print("\n=== Person height ===")
        person_h = ask_console("Height of the person you will measure, in metres (e.g. 1.72)",
                               round(prev, 2), 0.5, 2.5)
    print(f"Using person height {person_h:.2f} m  (press 'h' in the window to change it)\n")

    depth_model, device = load_depth_model(args.model, args.metric, args.threads)
    print(f"Loading YOLO {args.yolo}...")
    yolo = YOLO(args.yolo)
    print("Measuring model FLOPs (one-time)...")
    depth_g, yolo_g = measure_flops(depth_model, device, args.width, args.height, yolo)
    print(f"Model cost: depth {depth_g:.1f} + yolo {yolo_g:.1f} = {depth_g + yolo_g:.1f} GFLOP/frame")
    stats = SysStats(depth_g + yolo_g, device)
    cap = open_camera(args.source, args.cam_width, args.cam_height)

    ui = {"sel": None, "clicked": None, "last_h": person_h,
          "flash": "", "flash_until": 0.0, "seq_seen": -1}
    track_buf = {}          # track id -> recent feature snapshots
    state = {"frame": None, "res": None, "run": True, "dfps": 0.0, "seq": 0}
    lock = threading.Lock()
    learn_lock = threading.Lock()

    def worker():
        smooth = None
        tracker = Tracker(alpha=args.smooth)
        rng = None
        while state["run"]:
            with lock:
                frame, state["frame"] = state["frame"], None
            if frame is None:
                time.sleep(0.003)
                continue
            t0 = time.time()
            depth = estimate_depth(depth_model, device, frame, args.width, args.height)
            if smooth is not None and smooth.shape == depth.shape:
                depth = 0.3 * smooth + 0.7 * depth
            smooth = depth

            fh, fw = frame.shape[:2]
            res = yolo(frame, conf=args.conf, iou=0.45, classes=[0], verbose=False)[0]
            dets = []
            with learn_lock:
                for b in res.boxes:
                    xyxy = b.xyxy[0].cpu().numpy().tolist()
                    feats = person_features(xyxy, depth, fw, fh, ui["last_h"])
                    if feats["hn"] <= 0:
                        continue
                    dist, est = learner.estimate(feats)
                    if not dist:
                        continue
                    dets.append({"box": xyxy, "conf": float(b.conf[0]), "feats": feats,
                                 "distance": dist, "est": est})
                corrected = learner.correct_depth_map(depth)
            tracker.update(dets)
            dets.sort(key=lambda d: d["distance"])

            lo, hi = np.percentile(corrected, [1, 99])
            if dets:   # make sure every person's distance fits on the colour scale
                hi = max(hi, max(d["distance"] for d in dets) * 1.05)
            if args.max_dist > 0:
                lo, hi = 0.0, args.max_dist
            rng = (lo, hi) if rng is None else (0.8 * rng[0] + 0.2 * lo, 0.8 * rng[1] + 0.2 * hi)
            dt = time.time() - t0
            with lock:
                state["seq"] += 1
                state["res"] = {"depth_color": colorize(corrected, *rng), "range": rng,
                                "dets": dets, "seq": state["seq"]}
                state["dfps"] = 1.0 / max(dt, 1e-6)

    threading.Thread(target=worker, daemon=True).start()

    win = "Self-learning person distance (click a person to enter the distance)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    frame_size = {"w": args.cam_width, "dets": []}

    def on_mouse(event, mx, my, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        fw = frame_size["w"]
        if mx >= 2 * fw:
            return
        if mx >= fw:
            mx -= fw
        hits = [d for d in frame_size["dets"]
                if d["box"][0] <= mx <= d["box"][2] and d["box"][1] <= my <= d["box"][3]]
        if hits:
            d = min(hits, key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))
            ui["clicked"] = d["id"]

    cv2.setMouseCallback(win, on_mouse)

    print("\nRunning. Click a person -> a box pops up -> type the true distance -> OK.")
    print("h = change person height, u = undo last sample, q = quit.\n")
    last, cam_fps = time.time(), 0.0

    def flash(msg):
        ui["flash"], ui["flash_until"] = msg, time.time() + 4
        print(msg)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed.")
            break
        now = time.time()
        cam_fps = 0.9 * cam_fps + 0.1 / max(now - last, 1e-6)
        last = now
        with lock:
            state["frame"] = frame.copy()
            res, dfps = state["res"], state["dfps"]

        fh, fw = frame.shape[:2]
        frame_size["w"] = fw
        view = frame.copy()
        depth_panel = np.zeros_like(frame)
        dets = []
        if res is not None:
            depth_panel = cv2.resize(res["depth_color"], (fw, fh))
            draw_depth_legend(depth_panel, *res["range"])
            dets = res["dets"]
            frame_size["dets"] = dets
            # keep the last ~15 measurements of every person (averaged on click)
            if res["seq"] != ui["seq_seen"]:
                ui["seq_seen"] = res["seq"]
                live = set()
                for d in dets:
                    live.add(d["id"])
                    track_buf[d["id"]] = (track_buf.get(d["id"], []) + [d["feats"]])[-15:]
                for tid in list(track_buf):
                    if tid not in live:
                        del track_buf[tid]

        for d in dets:
            x1, y1, x2, y2 = [int(v) for v in d["box"]]
            sel = d["id"] == ui["sel"]
            color = (255, 0, 255) if sel else band_color(d["distance"])
            label = f"#{d['id']} {d['distance']:.2f}m"
            for img in (view, depth_panel):
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3 if sel else 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                ty = max(y1 - 6, th + 6)
                cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 4, ty + 4), color, -1)
                cv2.putText(img, label, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)

        put(view, f"Cam {cam_fps:.0f}fps | Depth {dfps:.1f}fps | {args.metric} metric | "
                  f"{len(learner.samples)} samples", (10, 22), 0.5, (0, 255, 0))
        put(depth_panel, "Depth (corrected, m)", (10, 22), 0.55, (255, 255, 255))

        panel = draw_panel(fh, dets, learner, history, ui)
        top = np.hstack([view, depth_panel, panel])
        combined = np.vstack([top, draw_stats_bar(top.shape[1], stats.update(dfps, cam_fps, len(dets), len(learner.samples)))])
        cv2.imshow(win, combined)
        key = cv2.waitKey(1) & 0xFF

        # ---- a person was clicked: pop-up asks for the true distance ----
        if ui["clicked"] is not None:
            tid, ui["clicked"] = ui["clicked"], None
            buf = list(track_buf.get(tid, []))
            if not buf:
                flash("Person not visible - keep them in view and click again")
                continue
            ui["sel"] = tid
            shown = next((d["distance"] for d in dets if d["id"] == tid), None)
            top = np.hstack([view, depth_panel, draw_panel(fh, dets, learner, history, ui)])
            cv2.imshow(win, np.vstack([top, draw_stats_bar(top.shape[1], stats.vals)]))
            cv2.waitKey(1)
            dist = ask_popup(
                f"Person #{tid} - true distance",
                f"Person height: {ui['last_h']:.2f} m\n"
                f"Program shows: {shown:.2f} m\n\n"
                "Enter the TRUE measured distance in metres:",
                minv=0.2, maxv=100.0)
            ui["sel"] = None
            if dist is None:
                flash("Cancelled")
                continue
            s = {k: float(np.median([b[k] for b in buf]))
                 for k in ("hn", "wn", "foot", "clipped", "depth", "frame_w", "frame_h")}
            s.update({"timestamp": datetime.now().isoformat(timespec="seconds"),
                      "true_dist": dist, "person_h": ui["last_h"], "n_frames": len(buf)})
            before, _ = learner.estimate(s)
            with learn_lock:
                learner.add(s)
            write_samples(args.samples, learner.samples)
            history = save_model(args.model_file, learner, session_id) or history
            fs = learner.loo.get("fused")
            err = f" | avg err {fs['mae']:.2f} m" if fs else ""
            flash(f"Saved #{len(learner.samples)}: true {dist:.2f} m, was {before:.2f} m{err}")
            continue

        if key == 255:
            continue
        if key == ord("q"):
            break
        if key == ord("h"):
            h = ask_popup("Person height", "Height of the person in metres (e.g. 1.72):",
                          initial=round(ui["last_h"], 2), minv=0.5, maxv=2.5)
            if h:
                with learn_lock:
                    ui["last_h"] = h
                flash(f"Person height set to {h:.2f} m")
        if key == ord("u"):
            with learn_lock:
                s = learner.undo()
            if s:
                write_samples(args.samples, learner.samples)
                history = save_model(args.model_file, learner, session_id) or history
                flash(f"Removed last sample ({s['true_dist']:.2f} m)")

    state["run"] = False
    stats.close()
    cap.release()
    cv2.destroyAllWindows()
    if learner.samples:
        save_model(args.model_file, learner, session_id)
    print("\nFinal model:")
    for line in learner.summary_lines():
        print("  " + line)


def main():
    ap = argparse.ArgumentParser(description="Self-learning person distance estimator")
    ap.add_argument("--source", default="1", help="Camera index or video file (default 1)")
    ap.add_argument("--model", default="Small", choices=["Small", "Base", "Large"])
    ap.add_argument("--metric", default="indoor", choices=["indoor", "outdoor"],
                    help="indoor (rooms, <10-15 m) or outdoor (open areas, up to 80 m)")
    ap.add_argument("--yolo", default="yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--max-dist", type=float, default=0.0,
                    help="Fix depth colour scale to 0..N m (0 = auto-range, recommended)")
    ap.add_argument("--samples", default="distance_samples.csv", help="Training samples file")
    ap.add_argument("--model-file", default="distance_model.json", help="Learned model + history")
    ap.add_argument("--width", type=int, default=518, help="Depth input width (multiple of 14)")
    ap.add_argument("--height", type=int, default=392, help="Depth input height (multiple of 14)")
    ap.add_argument("--cam-width", type=int, default=640)
    ap.add_argument("--cam-height", type=int, default=480)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--person-height", type=float, default=0.0,
                    help="Person height in m (skip the question at start), e.g. 1.72")
    ap.add_argument("--smooth", type=float, default=0.5, help="Distance smoothing 0..0.9")
    args = ap.parse_args()
    args.width = max(14, args.width - args.width % 14)
    args.height = max(14, args.height - args.height % 14)
    run(args)


if __name__ == "__main__":
    main()
