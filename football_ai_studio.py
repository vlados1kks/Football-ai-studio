import gc
import base64
import json
import math
import queue
import shutil
import subprocess
from datetime import datetime
import logging
import os
import sys
import tempfile
import threading
import time
import traceback
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

os.environ.setdefault("YOLO_VERBOSE", "False")

import cv2
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk, ImageDraw
import numpy as np
import torch
from tkinter import filedialog, messagebox
from ultralytics import YOLO


# =============================================================================
# Paths and configuration
# =============================================================================
APP_DIR = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
RESOURCE_DIR = Path(getattr(sys, "_MEIPASS", APP_DIR))
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov"}

# BoT-SORT without the optional ReID model is more compatible with different
# Ultralytics installations and still provides motion/GMC-based tracking.
TRACKER_CONFIG = """tracker_type: botsort
track_high_thresh: 0.25
track_low_thresh: 0.08
new_track_thresh: 0.28
track_buffer: 90
match_thresh: 0.80
fuse_score: True
gmc_method: sparseOptFlow
proximity_thresh: 0.50
appearance_thresh: 0.25
with_reid: False
"""

AI_IMGSZ = 1280
AI_CONF_PERSON_CALIBRATION = 0.22
AI_CONF_TRACK = 0.08
AI_CONF_PERSON_OUTPUT = 0.25
AI_CONF_PERSON_TRACKED = 0.12
MAX_RENDER_GAP_SECONDS = 0.32
ID_LINK_SECONDS = 3.5
ID_RAW_GAP_SECONDS = 0.40
AI_CONF_BALL = 0.06
AI_IOU = 0.45

# Calibration / classification settings
CALIBRATION_SAMPLE_EVERY_N_FRAMES = 2
MIN_SAMPLES_PER_TRACK = 3
MAX_SAMPLES_PER_TRACK = 80
MIN_TRACKS_FOR_TWO_TEAMS = 4
# Offline temporal smoothing: short colour glitches must not change teams.
TEAM_SWITCH_COST = 16.0
TEAM_MIN_EVIDENCE = 1.15
TEAM_GAP_SECONDS = 1.0

# COCO class IDs
CLASS_PERSON = 0
CLASS_BALL = 32

# Distinct, visible BGR colours for the two automatically discovered teams.
TEAM_PALETTE = (
    (0, 165, 255),   # orange
    (255, 110, 30),  # blue
)
UNKNOWN_COLOR = (145, 145, 145)
BALL_COLOR = (0, 255, 255)
REF_COLOR = (0, 220, 255)
ROLE_NAMES = {"REF": "Referee", "GK A": "Goalkeeper A", "GK B": "Goalkeeper B"}


@dataclass(frozen=True)
class ViewOptions:
    show_ids: bool = True
    show_status: bool = True
    detail: bool = False
    merge_ids: bool = True
    calibrate_roles: bool = False
    native_reid: bool = True
    filter_stands: bool = True
    frame_thickness: int = 1
    id_text_percent: int = 90
    badge_percent: int = 80

    @property
    def imgsz(self):
        return 1536 if self.detail else AI_IMGSZ

PROGRESS_EVERY_N_FRAMES = 5
AI_REACH_MIN_PX = 40
AI_REACH_FRAME_RATIO = 0.15

logger = logging.getLogger("football_ai")


class DummyConsole:
    def write(self, _message: str) -> int:
        return 0

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False


if sys.stdout is None:
    sys.stdout = DummyConsole()
if sys.stderr is None:
    sys.stderr = DummyConsole()


class TrackingCancelled(Exception):
    """Raised when the user cancels video processing."""


def setup_logging() -> Path:
    log_path = APP_DIR / "football_ai.log"
    try:
        handler = logging.FileHandler(log_path, encoding="utf-8")
    except OSError:
        log_path = Path(tempfile.gettempdir()) / "football_ai.log"
        handler = logging.FileHandler(log_path, encoding="utf-8")

    if not logger.handlers:
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        )
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return log_path


def can_use_half(device) -> bool:
    if device == "cpu" or not torch.cuda.is_available():
        return False
    try:
        index = int(device) if isinstance(device, (int, str)) and str(device).isdigit() else 0
        major, _ = torch.cuda.get_device_capability(index)
        return major >= 7
    except Exception:
        return False


def get_hardware():
    if torch.cuda.is_available():
        return 0, torch.cuda.get_device_name(0)
    return "cpu", "CPU"


def resolve_model_path() -> str:
    # Prefer the portable .pt model. Use TensorRT only when no .pt is present.
    candidates = []
    for ext in (".pt", ".engine"):
        for base in (RESOURCE_DIR, APP_DIR, Path.cwd()):
            candidate = base / f"yolo11x{ext}"
            if candidate.is_file() and candidate not in candidates:
                candidates.append(candidate)
    return str(candidates[0]) if candidates else "yolo11x.pt"


def create_custom_tracker(reid=False, fps=30.) -> str:
    # Separate configs: calibration never needs an appearance model.
    config = TRACKER_CONFIG.replace('track_buffer: 90',
                                    f'track_buffer: {max(90, round(3.0*fps))}')
    if reid:
        config = config.replace('with_reid: False', 'with_reid: True') + 'model: auto\n'
    name = 'football_botsort_reid.yaml' if reid else 'football_botsort.yaml'
    config_path = APP_DIR / name
    try:
        config_path.write_text(config, encoding='utf-8')
    except OSError:
        config_path = Path(tempfile.gettempdir()) / name
        config_path.write_text(config, encoding='utf-8')
    return str(config_path)


def native_reid_available(model_path):
    # Older Ultralytics versions / exported engines may not expose native features.
    if not str(model_path).lower().endswith('.pt'):
        return False
    try:
        import ultralytics
        config = Path(ultralytics.__file__).parent / 'cfg' / 'trackers' / 'botsort.yaml'
        return any(line.strip().startswith('model:') for line in config.read_text(encoding='utf-8').splitlines())
    except (OSError, ImportError, TypeError):
        return False


def make_output_size(width: int, height: int) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        return 1280, 720
    return width - width % 2, height - height % 2


def build_output_path(video_path: str) -> Path:
    source = Path(video_path)
    folder = source.parent
    try:
        with tempfile.NamedTemporaryFile(dir=folder):
            pass
    except OSError:
        folder = Path(tempfile.gettempdir())
    base = folder / f"football_analyzed_{source.stem}.mp4"
    candidate = base
    n = 2
    while candidate.exists():
        candidate = base.with_name(f"{base.stem}_{n}.mp4")
        n += 1
    return candidate


# =============================================================================
# Video I/O
# =============================================================================
class VideoReader:
    """Background decoder with a bounded queue so inference can keep up."""

    def __init__(self, path: str, cancel_event: threading.Event, queue_size: int = 12):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError("Не удалось открыть видеофайл.")
        self.cancel_event = cancel_event
        self.queue = deque()
        self.max_queue = max(2, queue_size)
        self.condition = threading.Condition()
        self.stopped = False
        self.error: Optional[BaseException] = None
        self.thread = threading.Thread(target=self._decode, daemon=True)
        self.thread.start()

    def _decode(self):
        try:
            while not self.cancel_event.is_set() and not self.stopped:
                ok, frame = self.cap.read()
                if not ok:
                    break
                with self.condition:
                    while len(self.queue) >= self.max_queue and not self.cancel_event.is_set() and not self.stopped:
                        self.condition.wait(timeout=0.1)
                    if self.cancel_event.is_set() or self.stopped:
                        break
                    self.queue.append(frame)
                    self.condition.notify_all()
        except BaseException as exc:
            self.error = exc
            logger.exception("Ошибка декодирования видео")
        finally:
            with self.condition:
                self.stopped = True
                self.condition.notify_all()

    def read(self):
        with self.condition:
            while not self.queue and not self.stopped and not self.cancel_event.is_set():
                self.condition.wait(timeout=0.2)
            if self.cancel_event.is_set():
                return False, None
            if self.queue:
                frame = self.queue.popleft()
                self.condition.notify_all()
                return True, frame
            if self.error is not None:
                raise RuntimeError(f"Ошибка чтения видео: {self.error}") from self.error
            return False, None

    def release(self):
        self.cancel_event  # keep the event referenced until the decoder exits
        with self.condition:
            self.stopped = True
            self.condition.notify_all()
        self.thread.join(timeout=3.0)
        self.cap.release()


class VideoWriterAsync:
    """Asynchronous writer that does not silently drop frames."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(path), fourcc, fps, size)
        if not self.writer.isOpened():
            raise RuntimeError(f"Не удалось создать выходное видео: {path}")
        self.queue = deque()
        self.max_queue = 48
        self.condition = threading.Condition()
        self.stopped = False
        self.error: Optional[BaseException] = None
        self.frames_written = 0
        self.thread = threading.Thread(target=self._write_loop, daemon=True)
        self.thread.start()

    def _write_loop(self):
        try:
            while True:
                with self.condition:
                    while not self.queue and not self.stopped:
                        self.condition.wait(timeout=0.2)
                    if not self.queue and self.stopped:
                        break
                    frame = self.queue.popleft()
                    self.condition.notify_all()
                self.writer.write(frame)
                self.frames_written += 1
        except BaseException as exc:
            self.error = exc
            logger.exception("Ошибка записи видео")
        finally:
            self.writer.release()

    def write(self, frame):
        with self.condition:
            while len(self.queue) >= self.max_queue and not self.stopped and self.error is None:
                self.condition.wait(timeout=0.2)
            if self.stopped:
                raise RuntimeError("Запись видео уже остановлена.")
            if self.error is not None:
                raise RuntimeError(f"Ошибка записи видео: {self.error}") from self.error
            self.queue.append(frame.copy())
            self.condition.notify_all()

    def release(self):
        with self.condition:
            self.stopped = True
            self.condition.notify_all()
        self.thread.join(timeout=30.0)
        if self.thread.is_alive():
            logger.error("Поток записи не завершился за отведённое время")
        if self.error is not None:
            raise RuntimeError(f"Не удалось записать выходное видео: {self.error}") from self.error


# =============================================================================
# Jersey appearance features and automatic two-team calibration
# =============================================================================
def _normalized_sqrt_hist(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32).reshape(-1)
    total = float(values.sum())
    if total <= 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    values /= total
    return np.sqrt(values)


def _shirt_descriptor(crop):
    if crop.size < 12:
        return None, None
    crop = cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Chroma dominates; lightness remains useful for white versus black.
    metric = lab.reshape(-1, 3) * np.array([.32, 1.35, 1.35], np.float32)
    yy, xx = np.mgrid[-1:1:24j, -1:1:24j]
    weights = np.exp(-3*xx**2-2*yy**2).ravel()
    weights *= np.where(hsv[:,:,2].ravel()<25, .35, 1.)
    candidates = metric[::5]
    d = np.linalg.norm(candidates[:,None,:]-metric[None,:,:], axis=2)
    scores = (np.exp(-.5*(d/11)**2)*weights).sum(axis=1)
    mask = d[int(np.argmax(scores))] < 19
    if weights[mask].sum() < .38*weights.sum():
        return None, None
    return (np.average(metric[mask], axis=0, weights=weights[mask]).astype(np.float32),
            np.average(crop.reshape(-1,3)[mask], axis=0, weights=weights[mask]))


def extract_jersey_feature(frame, bbox):
    h,w = frame.shape[:2]
    x1,y1,x2,y2 = map(int,bbox)
    x1,x2,y1,y2 = max(0,x1),min(w,x2),max(0,y1),min(h,y2)
    bw,bh=x2-x1,y2-y1
    if bw < 7 or bh < 17:
        return None,None
    samples=[]
    for top,bottom,side in ((.20,.42,.25),(.26,.47,.30),(.32,.51,.28)):
        f,c=_shirt_descriptor(frame[y1+int(top*bh):y1+int(bottom*bh),x1+int(side*bw):x2-int(side*bw)])
        if f is not None: samples.append((f,c))
    if len(samples)<2: return None,None
    pairs=[(np.linalg.norm(samples[i][0]-samples[j][0]),i,j) for i in range(len(samples)) for j in range(i+1,len(samples))]
    d,i,j=min(pairs)
    if d>22: return None,None
    return (samples[i][0]+samples[j][0])/2,(samples[i][1]+samples[j][1])/2


@dataclass
class TeamCalibration:
    centers: np.ndarray
    radii: np.ndarray
    cluster_sizes: tuple[int, int]
    separation: float
    role_centers: dict = field(default_factory=dict)

    def predict(self, feature: np.ndarray) -> Optional[int]:
        distances = np.linalg.norm(self.centers-feature, axis=1)
        nearest = int(np.argmin(distances))
        if distances[nearest] > self.radii[nearest]: return None
        if distances[1-nearest]-distances[nearest] < max(7., .20*distances[nearest]): return None
        return nearest

    def _kit_hsv(self):
        lab = np.clip(self.centers / np.array([.32, 1.35, 1.35]), 0, 255).astype(np.uint8)
        return cv2.cvtColor(cv2.cvtColor(lab.reshape(1,2,3), cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2HSV)[0]

    def _hue_mask(self, hsv, k):
        ref = self._kit_hsv()[k].astype(float)
        hue, sat, val = hsv[...,0].astype(float), hsv[...,1].astype(float), hsv[...,2].astype(float)
        delta = np.abs(hue-ref[0])
        delta = np.minimum(delta, 180-delta)
        if ref[1] < 65:
            # White/grey shirts: do not count saturated yellow, red, or grass.
            return (sat <= max(72., ref[1]+35.)) | (val < 35)
        if ref[1] >= 100:
            return (delta <= 19) & (sat >= max(48., ref[1]*.28))
        return (sat < 75) | (delta <= 24)

    def _visible_kit_support(self, frame, bbox, others=()):
        """Native torso pixels, with foreground masks and calibrated colour gates."""
        h,w=frame.shape[:2]
        x1,y1,x2,y2=map(float,bbox); bw,bh=x2-x1,y2-y1
        if bw<6 or bh<13: return None
        l,r=max(0,int(x1+.18*bw)),min(w,int(x2-.18*bw))
        t,b=max(0,int(y1+.17*bh)),min(h,int(y1+.54*bh))
        if r-l<3 or b-t<4: return None
        crop=frame[t:b,l:r]
        yy,xx=np.mgrid[t:b,l:r]
        weights=np.exp(-2*((xx-(x1+x2)/2)/max(.32*bw,1))**2-.7*((yy-(y1+.33*bh))/max(.19*bh,1))**2)
        total=float(weights.sum())
        for ox1,oy1,ox2,oy2 in others:
            ow,oh=ox2-ox1,oy2-oy1
            if oy2<y2-.10*bh and oh<1.10*bh: continue
            weights[(xx>=ox1+.15*ow)&(xx<=ox2-.15*ow)&(yy>=oy1+.10*oh)&(yy<=oy1+.75*oh)]=0
        visible=float(weights.sum())
        if visible<max(5.,.16*total): return None
        hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV).astype(float)
        hue,sat,val=hsv.transpose(2,0,1)
        blue,green,red=crop.astype(float).transpose(2,0,1)
        lab=cv2.cvtColor(crop,cv2.COLOR_BGR2LAB).astype(float)*np.array([.32,1.35,1.35])
        kits=self._kit_hsv().astype(float)
        scores=[]
        for k,ref in enumerate(kits):
            delta=np.minimum(abs(hue-ref[0]),180-abs(hue-ref[0]))
            distance=np.linalg.norm(lab-self.centers[k],axis=2)
            if ref[1]<65:
                # White must actually be neutral, not merely bright.
                match=(sat<=max(48.,min(75.,ref[1]+24))) & (distance<32)
                if ref[2]>125: match &= (val>=max(72.,ref[2]*.36))
                else: match &= (val<=min(150.,ref[2]+65))
            elif ref[1]>=90:
                match=(delta<=17)&(sat>=max(45.,ref[1]*.25))&(val>=35)&(distance<65)
                if ref[0]<=12 or ref[0]>=165:
                    # Even faded red/maroon retains red-channel dominance.
                    red_like=(red-green>=12)&(red-blue>=8)&((hue<=15)|(hue>=164))&(sat>=40)&(val>=35)
                    match |= red_like & (distance<75)
            else:
                match=(distance<31)&(delta<=22)&(sat>=25)
            scores.append(float(weights[match].sum()/visible))
        yellow=(hue>=20)&(hue<=39)&(sat>=90)&(val>=90)&(green>=.79*red)&(green-blue>=35)
        yellow_mass=float(weights[yellow].sum()/visible)
        return np.asarray(scores),yellow_mass,visible/total

    def yellow_role_hint(self, frame, bbox):
        # Yellow alone is only a tentative role. Require a dominant yellow
        # torso and no substantial support for either calibrated team.
        kits=self._kit_hsv()
        if any(13<=int(k[0])<=50 and int(k[1])>=65 for k in kits): return None
        result=self._visible_kit_support(frame,bbox)
        if result is None: return None
        scores,yellow,_=result
        if yellow>=.48 and max(scores)<=.18 and yellow>=2.4*max(scores): return 'REF?'
        return None

    def pixel_scores(self, frame, bbox):
        """Weighted visible jersey support for each team (not probabilities)."""
        h,w=frame.shape[:2]
        x1,y1,x2,y2=map(int,bbox)
        x1,x2=max(0,x1),min(w,x2)
        y1,y2=max(0,y1),min(h,y2)
        bw,bh=x2-x1,y2-y1
        if bw<6 or bh<15: return None
        crop=frame[y1+int(.20*bh):y1+int(.57*bh),x1+int(.16*bw):x2-int(.16*bw)]
        if crop.size<24: return None
        crop=cv2.resize(crop,(32,32),interpolation=cv2.INTER_AREA)
        lab=cv2.cvtColor(crop,cv2.COLOR_BGR2LAB).astype(np.float32)
        pixels=lab.reshape(-1,3)*np.array([.32,1.35,1.35],np.float32)
        d=np.linalg.norm(pixels[:,None,:]-self.centers[None,:,:],axis=2)
        yy,xx=np.mgrid[-1:1:32j,-1:1:32j]
        weights=np.exp(-1.6*xx**2-.8*yy**2).ravel()
        sep=float(np.linalg.norm(self.centers[0]-self.centers[1]))
        radius=min(42.,max(18.,sep*.48))
        hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV).reshape(-1,3)
        scores=np.array([weights[(d[:,k]<radius)&(d[:,1-k]-d[:,k]>5)&self._hue_mask(hsv,k)].sum()/weights.sum() for k in range(2)])
        return scores

    def _strict_evidence(self, frame, bbox, others=()):
        result=self._visible_kit_support(frame,bbox,others)
        if result is None: return 0.
        scores,yellow,visible=result
        kits=self._kit_hsv()
        k=int(np.argmax(scores)); other=1-k
        # When a chromatic kit is competing with a neutral kit, a real patch
        # of its colour is more informative than white logos, shorts or glare.
        for j in range(2):
            if kits[j,1]>=90 and kits[1-j,1]<65 and scores[j]>=.19 and scores[j]>=.60*scores[1-j]:
                k=j; other=1-j; break
        a,b=float(scores[k]),float(scores[other])
        if yellow>=.25 and not any(13<=int(v[0])<=50 and int(v[1])>=65 for v in kits) and a<.35: return 0.
        chromatic=kits[k,1]>=90
        if not chromatic and kits[other,1]>=90 and b>=.12: return 0.
        if chromatic and (a>=.19 or (a>=.15 and a>=3*b and yellow<.15)) and (a>=1.35*b or (kits[other,1]<65 and a>=.60*b)):
            strength=min(3.,.75+4*a)
        elif a>=.34 and a-b>=.18 and a>=1.9*b:
            strength=min(3.,.55+4*(a-b))
        else: return 0.
        if others: strength=min(.85,strength)*min(1.,visible/.45)
        return strength if k==0 else -strength

    def evidence(self, frame, bbox):
        return self._strict_evidence(frame,bbox)

    def occluded_evidence(self, frame, bbox, others):
        return self._strict_evidence(frame,bbox,others)

    def predict_pixels(self, frame, bbox):
        scores = self.pixel_scores(frame, bbox)
        if scores is None:
            return None
        best = int(np.argmax(scores))
        a, b = scores[best], scores[1-best]
        return best if a >= .12 and a-b >= .07 and a >= 1.6*b else None

    def role_evidence(self, frame, bbox):
        """Prefer explicitly calibrated colours, then a cautious yellow hint."""
        if self.role_centers:
            feature, _ = extract_jersey_feature(frame, bbox)
            if feature is not None:
                keys = list(self.role_centers)
                centers = np.concatenate((self.centers, np.stack([self.role_centers[k] for k in keys])))
                distances = np.linalg.norm(centers-feature, axis=1)
                ranked = np.argsort(distances)
                best, second = int(ranked[0]), int(ranked[1])
                if best >= 2 and distances[best] <= 25 and distances[second]-distances[best] >= 10 and abs(self.evidence(frame,bbox)) < 1.15:
                    return keys[best-2]
        hint=self.yellow_role_hint(frame,bbox)
        if hint and 'REF' in self.role_centers:
            # A calibrated yellow referee may also be recovered from partial
            # yellow pixels; do not do this for differently coloured referees.
            ref=np.clip(self.role_centers['REF']/np.array([.32,1.35,1.35]),0,255).astype(np.uint8)
            hsv=cv2.cvtColor(cv2.cvtColor(ref.reshape(1,1,3),cv2.COLOR_LAB2BGR),cv2.COLOR_BGR2HSV)[0,0]
            if 16<=int(hsv[0])<=39 and int(hsv[1])>=65:
                # Still ambiguous with a yellow goalkeeper: retain tentative label.
                return 'REF?'
        return hint

    def color(self, team):
        lab=np.clip(self.centers[team]/np.array([.32,1.35,1.35]),0,255).astype(np.uint8)
        bgr=cv2.cvtColor(lab.reshape(1,1,3),cv2.COLOR_LAB2BGR)[0,0]
        # Brighten dark kits for visible outlines without changing their hue.
        if bgr.max()<155:
            bgr=np.clip(bgr.astype(float)*155/max(1,int(bgr.max())),0,255)
        return tuple(int(v) for v in bgr)


def _summarize_track_samples(track_samples: dict[int, list[np.ndarray]],
                             track_colors: dict[int, list[np.ndarray]]):
    features, colors = [], []
    for track_id, samples in track_samples.items():
        if len(samples) < MIN_SAMPLES_PER_TRACK:
            continue
        arr = np.stack(samples)
        dist = np.linalg.norm(arr[:,None,:]-arr[None,:,:],axis=2)
        mask = dist[int(np.argmax((dist<25).sum(axis=1)))]<25
        if mask.mean()<.60:
            continue
        feature = np.median(arr[mask], axis=0).astype(np.float32)
        features.append(feature)
        colour_samples = track_colors.get(track_id, [])
        if colour_samples:
            colors.append(np.median(np.stack(colour_samples, axis=0), axis=0))
        else:
            colors.append(np.array([128, 128, 128], dtype=np.float32))
    return features, colors


def _cluster_two_teams(features, colours) -> TeamCalibration:
    data = np.asarray(features, dtype=np.float32)
    if len(data) < 4:
        raise RuntimeError("Недостаточно наблюдений формы обеих команд.")
    # Bound memory on long clips; equal weight per stable track when available.
    if len(data) > 500:
        data = data[np.linspace(0, len(data)-1, 500).astype(int)]
    distances = np.linalg.norm(data[:,None,:]-data[None,:,:], axis=2)
    support = (distances < 24).sum(axis=1)
    candidates = np.argsort(-support)[:min(100,len(data))].tolist()
    # Include representatives of less frequent colours as well.
    candidates += np.linspace(0,len(data)-1,min(100,len(data))).astype(int).tolist()
    best = None
    for i in candidates:
        for j in np.flatnonzero(distances[i] >= 26):
            a, b = distances[i], distances[j]
            ma = (a < 29) & (a < b)
            mb = (b < 29) & (b < a)
            na, nb = int(ma.sum()), int(mb.sum())
            if min(na,nb) < 2:
                continue
            score = na+nb + .5*min(na,nb) - .015*(a[ma].sum()+b[mb].sum())
            if best is None or score > best[0]:
                best = (score,ma,mb)
    if best is None:
        raise RuntimeError("Не удалось уверенно выделить два цвета формы.")
    groups = [data[best[1]],data[best[2]]]
    centers = np.stack([np.median(g,axis=0) for g in groups])
    sep = float(np.linalg.norm(centers[0]-centers[1]))
    if sep < 22:
        raise RuntimeError("Цвета формы слишком близки.")
    radii = np.array([min(max(29.,np.percentile(np.linalg.norm(g-c,axis=1),90)*1.7+8), max(29.,sep*.65)) for g,c in zip(groups,centers)])
    order = np.argsort(-centers[:,0])
    return TeamCalibration(centers[order], radii[order], tuple(len(groups[i]) for i in order), sep/max(float(radii.mean()),1.))


class PitchBoundary:
    """Conservative per-frame upper grass boundary; fail open on unclear views.

    This is not a field-line detector: people on the grass runoff can remain.
    Only reject boxes with feet clearly above a locally supported grass edge.
    """
    def __init__(self, frame):
        h, w = frame.shape[:2]
        self.width, self.height = w, h
        self.top = None
        self.scale = min(1., 768. / max(1, w), 540. / max(1, h))
        sw, sh = max(1, round(w*self.scale)), max(1, round(h*self.scale))
        if sw < 48 or sh < 48:
            return
        self.sx, self.sy = sw/w, sh/h
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA) if (sw,sh)!=(w,h) else frame
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        grass = cv2.inRange(hsv, (32, 45, 30), (96, 255, 255))
        k = max(3, (round(sh*.009)//2)*2+1)
        grass = cv2.morphologyEx(grass, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
        grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((k,k), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(grass, 8)
        if n <= 1:
            return
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x,y,cw,ch,area = stats[idx]
        # Do not guess on closeups, replays or frames without a large pitch.
        if area < .15*sw*sh or cw < .55*sw or ch < .22*sh or y+ch < .65*sh:
            return
        mask = (labels == idx).astype(np.uint8)
        # Require a substantial vertical run, not a few isolated green pixels.
        run = max(5, round(sh*.025))
        sums = np.vstack([np.zeros((1,sw),np.int32), np.cumsum(mask,axis=0,dtype=np.int32)])
        support = (sums[run:]-sums[:-run]) >= .75*run
        valid = support.any(axis=0)
        if np.count_nonzero(valid) < .55*sw:
            return
        top = np.argmax(support,axis=0).astype(float)
        top[~valid] = np.nan
        # Bridge gaps caused by players, white lines and logos. A nearby grass
        # column may lower the inferred edge, with a slope penalty to preserve
        # the camera's perspective. Never extrapolate across a wide empty area.
        r = max(5, round(sw*.065))
        padded = np.pad(top, (r,r), constant_values=np.nan)
        windows = np.lib.stride_tricks.sliding_window_view(padded, 2*r+1)
        good = np.isfinite(windows).sum(axis=1) >= max(4,r//3)
        penalty = .55 * np.abs(np.arange(-r,r+1))
        candidates = np.where(np.isfinite(windows), windows+penalty, np.inf)
        result = np.full(sw, np.nan)
        result[good] = np.min(candidates[good], axis=1)
        self.top = result

    def allows(self, bbox):
        if self.top is None:
            return True
        x1,y1,x2,y2 = map(float,bbox)
        if not np.isfinite([x1,y1,x2,y2]).all() or x2<=x1 or y2<=y1:
            return True
        cx = int(np.clip(round((x1+x2)*.5*self.sx),0,len(self.top)-1))
        edge = self.top[cx]
        if not np.isfinite(edge):
            return True
        # Small margin for detector jitter and the narrow touchline runoff.
        margin = max(3., min(9., .12*(y2-y1)*self.sy), .009*self.height*self.sy)
        return bool(y2*self.sy >= edge-margin)


def calibrate_teams(video_path: str, model_path: str, tracker_config: str,
                    device, cancel_event: threading.Event,
                    progress_callback: Callable[[int, int, str], None],
                    total_frames: int, imgsz=AI_IMGSZ, filter_stands=True, preview_callback=None) -> TeamCalibration:
    """First pass: track players and learn two dominant jersey appearance groups."""
    logger.info("Начало калибровки команд: %s", video_path)
    model = YOLO(model_path, task="detect")
    use_half = can_use_half(device)
    reader = None
    track_samples: dict[int, list[np.ndarray]] = defaultdict(list)
    track_colors: dict[int, list[np.ndarray]] = defaultdict(list)
    seen = defaultdict(int)
    rng = np.random.default_rng(42)
    fallback_features: list[np.ndarray] = []
    fallback_colours: list[np.ndarray] = []
    frame_index = 0

    try:
        reader = VideoReader(video_path, cancel_event, queue_size=8)
        while True:
            if cancel_event.is_set():
                raise TrackingCancelled()
            ok, frame = reader.read()
            if not ok:
                break

            results = model.track(
                frame,
                persist=True,
                tracker=tracker_config,
                classes=[CLASS_PERSON],
                conf=AI_CONF_PERSON_CALIBRATION,
                iou=AI_IOU,
                imgsz=imgsz,
                device=device,
                half=use_half,
                verbose=False,
            )

            if frame_index % CALIBRATION_SAMPLE_EVERY_N_FRAMES == 0:
                pitch = PitchBoundary(frame) if filter_stands else None
                result = results[0]
                boxes = result.boxes
                if boxes is not None and len(boxes) > 0:
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
                    for index, (bbox, confidence) in enumerate(zip(xyxy, confs)):
                        if float(confidence) < AI_CONF_PERSON_CALIBRATION:
                            continue
                        if pitch is not None and not pitch.allows(bbox):
                            continue
                        # Overlapping detections often produce a mixed torso crop.
                        bx1, by1, bx2, by2 = [float(v) for v in bbox]
                        area = max(1.0, (bx2 - bx1) * (by2 - by1))
                        heavily_overlapped = False
                        for other_index, other_bbox in enumerate(xyxy):
                            if other_index == index:
                                continue
                            ox1, oy1, ox2, oy2 = [float(v) for v in other_bbox]
                            ix1, iy1 = max(bx1, ox1), max(by1, oy1)
                            ix2, iy2 = min(bx2, ox2), min(by2, oy2)
                            if ix2 > ix1 and iy2 > iy1:
                                intersection = (ix2 - ix1) * (iy2 - iy1)
                                other_area = max(1.0, (ox2 - ox1) * (oy2 - oy1))
                                if intersection / min(area, other_area) > 0.25:
                                    heavily_overlapped = True
                                    break
                        if heavily_overlapped:
                            continue
                        feature, median_bgr = extract_jersey_feature(frame, bbox)
                        if feature is None:
                            continue
                        if len(fallback_features) < 3000:
                            fallback_features.append(feature)
                            fallback_colours.append(median_bgr)
                        if ids is not None:
                            track_id = int(ids[index])
                            if len(track_samples[track_id]) >= MAX_SAMPLES_PER_TRACK:
                                # Reservoir sampling retains observations throughout a clip.
                                seen[track_id] += 1
                                slot = int(rng.integers(seen[track_id]+MAX_SAMPLES_PER_TRACK))
                                if slot < MAX_SAMPLES_PER_TRACK:
                                    track_samples[track_id][slot] = feature
                                    track_colors[track_id][slot] = median_bgr
                            else:
                                track_samples[track_id].append(feature)
                                track_colors[track_id].append(median_bgr)

            frame_index += 1
            if preview_callback is not None and (frame_index == 1 or frame_index % PROGRESS_EVERY_N_FRAMES == 0):
                preview_callback(frame)
            if frame_index % PROGRESS_EVERY_N_FRAMES == 0:
                if total_frames > 0:
                    progress_callback(
                        int(min(total_frames, frame_index) * 0.5), total_frames,
                        "Калибровка цветов команд"
                    )

        tracked_features, tracked_colours = _summarize_track_samples(
            track_samples, track_colors
        )

        if len(tracked_features) >= MIN_TRACKS_FOR_TWO_TEAMS:
            features, colours = tracked_features, tracked_colours
            logger.info("Калибровка использует %d устойчивых ID игроков", len(features))
        else:
            # Fallback for clips/Ultralytics versions where tracking IDs are absent.
            if len(fallback_features) < 12:
                raise RuntimeError(
                    "Не удалось собрать достаточно футболок для калибровки. "
                    "Проверьте, что модель yolo11x.pt доступна и игроки хорошо видны."
                )
            features, colours = fallback_features, fallback_colours
            logger.warning("Калибровка использует детекции по кадрам: устойчивых ID игроков мало")

        calibration = _cluster_two_teams(features, colours)
        logger.info(
            "Команды выделены: размеры кластеров=%s, разделение=%.3f",
            calibration.cluster_sizes, calibration.separation
        )
        return calibration
    finally:
        if reader is not None:
            reader.release()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =============================================================================
# Drawing and output
# =============================================================================
def _compact_text(frame, text, x, y, color, scale, thickness=1):
    """Small text with dark outline rather than an opaque label over the player."""
    h,w=frame.shape[:2]
    font=cv2.FONT_HERSHEY_SIMPLEX
    (tw,th),base=cv2.getTextSize(text,font,scale,thickness)
    x=int(np.clip(x,1,max(1,w-tw-2)))
    y=int(np.clip(y,th+2,max(th+2,h-base-2)))
    cv2.putText(frame,text,(x,y),font,scale,(20,20,20),thickness+2,cv2.LINE_AA)
    cv2.putText(frame,text,(x,y),font,scale,color,thickness,cv2.LINE_AA)


def _player_badge(frame, text, center_x, anchor_y, color, unit, view, lower_y):
    """Independent font and padding controls. Keep the label inside the frame."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_factor = float(np.clip(view.id_text_percent, 60, 160)) / 100.
    padding_factor = float(np.clip(view.badge_percent, 40, 160)) / 100.
    scale = max(.18, min(1.45, max(.38, .44 * unit) * text_factor))
    thickness = 1 if scale < .72 else 2
    pad_x = max(1, round(max(5, 5 * unit) * padding_factor))
    pad_y = max(1, round(max(3, 3 * unit) * padding_factor))
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    while (tw + 2 * pad_x + 2 > w or th + base + 2 * pad_y + 2 > h) and scale > .14:
        scale *= .8
        (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    bw, bh = tw + 2 * pad_x, th + base + 2 * pad_y
    if bw >= w or bh >= h:
        return
    left = int(np.clip(center_x - bw // 2, 0, w - bw - 1))
    # Prefer above the head; use below the feet if the top edge is too close.
    top = anchor_y - bh
    if top < 0 and lower_y + bh < h:
        top = lower_y
    top = int(np.clip(top, 0, h - bh - 1))
    right, bottom = left + bw, top + bh
    cv2.rectangle(frame, (left, top), (right, bottom), (16, 16, 16), -1)
    cv2.rectangle(frame, (left, top), (right, bottom), color, 1, cv2.LINE_AA)
    cv2.putText(frame, text, (left + pad_x, bottom - base - pad_y), font,
                scale, (245, 245, 245), thickness, cv2.LINE_AA)


def draw_player(frame, rect, pid, color, team_name, view, closest=False, role=None):
    h,w=frame.shape[:2]
    x1,y1,x2,y2=map(int,rect)
    if x2<=x1 or y2<=y1 or x2<0 or y2<0 or x1>=w or y1>=h:
        return
    x1,x2=int(np.clip(x1,0,w-1)),int(np.clip(x2,0,w-1))
    y1,y2=int(np.clip(y1,0,h-1)),int(np.clip(y2,0,h-1))
    if x2<=x1 or y2<=y1:
        return
    bw,bh=x2-x1,y2-y1
    unit=max(.50,min(2.,h/720.))
    # Draw exactly N pixels, mainly outside the detection, so small players
    # remain visible and a change from 1 to 2 is never lost to rounding.
    thickness=int(np.clip(view.frame_thickness,1,5))
    n=thickness-1
    cv2.rectangle(frame,(x1-n,y1-n),(x2+n,y1),color,-1)
    cv2.rectangle(frame,(x1-n,y2),(x2+n,y2+n),color,-1)
    if y2-y1>1:
        cv2.rectangle(frame,(x1-n,y1+1),(x1,y2-1),color,-1)
        cv2.rectangle(frame,(x2,y1+1),(x2+n,y2-1),color,-1)
    # Highlight possession without thickening the entire frame.
    if closest:
        cx=(x1+x2)//2
        r=max(1,round(2*unit))
        cv2.circle(frame,(cx,min(h-1,y2+max(2,round(3*unit)))),r,color,-1,cv2.LINE_AA)
    prefix=role or ("UNK" if team_name=="Unknown" else "")
    text=(prefix+" "+str(pid)).strip() if view.show_ids and pid is not None else prefix
    if text:
        gap=max(1,round(2*unit))
        _player_badge(frame,text,(x1+x2)//2,y1-gap,color,unit,view,y2+gap)


def draw_ball(frame, rect):
    x1,y1,x2,y2=rect
    cx,cy=(x1+x2)//2,(y1+y2)//2
    r=max(3,min(9,round(max(x2-x1,y2-y1)*.55)))
    cv2.circle(frame,(cx,cy),r,(20,20,20),3,cv2.LINE_AA)
    cv2.circle(frame,(cx,cy),r,BALL_COLOR,1,cv2.LINE_AA)
    d=max(3,round(frame.shape[0]/160))
    cv2.fillConvexPoly(frame,np.array([(cx-d,cy-r-d*2),(cx+d,cy-r-d*2),(cx,cy-r-d)],np.int32),BALL_COLOR,cv2.LINE_AA)


def draw_status(frame, fps: float, hardware_name: str, possession_text: str = ""):
    # FPS here is rendering speed, not neural-network inference speed.
    text=f"Render {fps:.0f} FPS"
    if possession_text:
        text += " | " + possession_text
    scale=max(.33,min(.65,frame.shape[0]/1200))
    _compact_text(frame,text,7,max(12,round(21*frame.shape[0]/720)),(245,245,245),scale)


class FpsCounter:
    def __init__(self, window: int = 12):
        self.window = window
        self.timestamps: list[float] = []

    def tick(self) -> float:
        now = time.perf_counter()
        self.timestamps.append(now)
        if len(self.timestamps) > self.window:
            self.timestamps.pop(0)
        if len(self.timestamps) < 2:
            return 0.0
        span = self.timestamps[-1] - self.timestamps[0]
        return (len(self.timestamps) - 1) / span if span > 0 else 0.0


_initialized_windows: set[str] = set()


def display_and_write(frame, writer: VideoWriterAsync, fps: float,
                      hardware_name: str, window: str,
                      possession_text: str, cancel_event: threading.Event,
                      view=ViewOptions(), preview_callback=None):
    if view.show_status:
        draw_status(frame, fps, hardware_name, possession_text)
    writer.write(frame)
    if cancel_event.is_set():
        raise TrackingCancelled()
    if preview_callback is not None:
        preview_callback(frame)


def is_heavily_overlapped(bbox, other_boxes, threshold: float = 0.25) -> bool:
    """Avoid learning from torso crops mixed with another nearby player."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    area = max(1.0, (x2 - x1) * (y2 - y1))
    for other in other_boxes:
        ox1, oy1, ox2, oy2 = [float(v) for v in other]
        ix1, iy1 = max(x1, ox1), max(y1, oy1)
        ix2, iy2 = min(x2, ox2), min(y2, oy2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        intersection = (ix2 - ix1) * (iy2 - iy1)
        other_area = max(1.0, (ox2 - ox1) * (oy2 - oy1))
        if intersection / min(area, other_area) > threshold:
            return True
    return False


# =============================================================================
# Second pass: classify each tracked player against calibrated team models
# =============================================================================
def smooth_team_evidence(evidence, switch_cost=TEAM_SWITCH_COST):
    """Two-state Viterbi over a track segment. Zero means no visual evidence.

    Return a team for each observation, or None for a wholly uncertain segment.
    A persistent colour change (e.g. tracker ID swap) is corrected retrospectively.
    """
    ev = np.clip(np.asarray(evidence, dtype=np.float64), -3., 3.)
    n = len(ev)
    if n == 0:
        return []
    if max(float(np.maximum(ev, 0).sum()), float(np.maximum(-ev, 0).sum())) < TEAM_MIN_EVIDENCE:
        return [None] * n
    # Weak occluded evidence can support a new track, but cannot overturn
    # an established colour. A true tracker swap needs strong contrary anchors.
    if np.any(np.abs(ev)>=1.15):
        ev[np.abs(ev)<1.15]=0.
        anchors=ev.copy()
        for sign in (1.,-1.):
            idx=np.flatnonzero(anchors*sign>=1.15)
            if len(idx) and np.any(anchors*sign<=-1.15):
                # Ignore isolated contrary anchors; keep repeated ones in a
                # local neighbourhood so real identity swaps remain possible.
                for j in idx:
                    if np.count_nonzero(anchors[max(0,j-5):j+6]*sign>=1.15)<3:
                        ev[j]=0.
    if not np.any(ev): return [None]*n
    # Emission difference is exactly ev; an isolated observation cannot beat the
    # two transition penalties needed to create a spurious island in the middle.
    dp = np.array([ev[0]/2, -ev[0]/2], dtype=np.float64)
    back = np.zeros((n, 2), dtype=np.int8)
    for i in range(1, n):
        a = dp[0] >= dp[1]-switch_cost
        b = dp[1] >= dp[0]-switch_cost
        back[i] = (0 if a else 1, 1 if b else 0)
        dp = np.array([max(dp[0], dp[1]-switch_cost)+ev[i]/2,
                       max(dp[1], dp[0]-switch_cost)-ev[i]/2])
    state = int(np.argmax(dp))
    result = [None] * n
    for i in range(n-1, -1, -1):
        result[i] = state
        if i:
            state = int(back[i, state])
    # Do not assign arbitrary teams to segments with near-balanced evidence
    # and no supported transition (e.g. a referee wearing mixed colours).
    if len(set(result)) == 1:
        total = float(ev.sum())
        if abs(total) < TEAM_MIN_EVIDENCE:
            return [None] * n
    return result


def _track_link_cost(source, target, fps):
    """Motion/scale compatibility for non-concurrent track fragments."""
    fa, pa = source[-1]
    fb, pb = target[0]
    dt = fb-fa
    if not 0 < dt <= max(3, round(.65*fps)):
        return None
    a, b = np.asarray(pa[0], float), np.asarray(pb[0], float)
    ha, hb = a[3]-a[1], b[3]-b[1]
    if min(ha,hb) < 10 or not .52 <= hb/ha <= 1.9:
        return None
    def foot(box):
        return np.array([(box[0]+box[2])/2, box[3]])
    p, q = foot(a), foot(b)
    scale = max(ha,hb)
    recent = source[max(0,len(source)-6)]
    span = fa-recent[0]
    velocity = (p-foot(recent[1][0]))/span if span else np.zeros(2)
    speed = np.linalg.norm(velocity)
    vmax = .16*scale*24/max(fps,1)
    if speed > vmax:
        velocity *= vmax/speed
    direct = np.linalg.norm(q-p)/scale
    predicted = np.linalg.norm(q-p-velocity*dt)/scale
    seconds = dt/max(fps,1)
    if direct > .50+2.0*seconds or predicted > .45+1.5*seconds:
        return None
    if abs(q[1]-p[1])/scale > .45+.6*seconds:
        return None
    return float(.65*predicted+.35*direct+.25*abs(np.log(hb/ha))+.30*seconds)


def resolve_track_teams(observations, source_fps, cancel_event=None):
    """Smooth track segments, then recover uncertain fragments across ID changes.

    Recovery only transfers a team, not a physical player ID. Concurrent tracks
    cannot be linked; contradictory colour evidence blocks recovery.
    """
    gap = max(3, int(source_fps * TEAM_GAP_SECONDS))
    cost = TEAM_SWITCH_COST * max(.85, source_fps / 24.)
    segments = []
    for items in observations.values():
        if cancel_event is not None and cancel_event.is_set():
            raise TrackingCancelled()
        start = 0
        for stop in range(1, len(items)+1):
            if stop < len(items) and items[stop][0]-items[stop-1][0] <= gap:
                continue
            segment = items[start:stop]
            labels = smooth_team_evidence([p[1][2] for p in segment], cost)
            for (_, player), label in zip(segment, labels):
                player[3] = label
            segments.append(segment)
            start = stop
    # Only independently resolved fragments can donate team information.
    # No recursive propagation of uncertain guesses.
    known = [seg for seg in segments if len(seg)>=2 and seg[0][1][3] is not None
             and seg[-1][1][3] is not None]
    unknown = [seg for seg in segments if all(p[3] is None for _,p in seg)]
    # Index fragment endpoints by frame; cost stays bounded for full matches.
    ends, starts = defaultdict(list), defaultdict(list)
    for seg in known:
        ends[seg[-1][0]].append(seg)
        starts[seg[0][0]].append(seg)
    limit = max(3, round(.65*source_fps))
    proposals = []
    for seg in unknown:
        if cancel_event is not None and cancel_event.is_set():
            raise TrackingCancelled()
        candidates = []
        for f in range(seg[0][0]-limit, seg[0][0]):
            for donor in ends.get(f, []):
                score = _track_link_cost(donor, seg, source_fps)
                if score is not None:
                    candidates.append((score, donor[-1][1][3], id(donor), 'end'))
        # Future observations may rescue the start of a track as well.
        for f in range(seg[-1][0]+1, seg[-1][0]+limit+1):
            for donor in starts.get(f, []):
                score = _track_link_cost(seg, donor, source_fps)
                if score is not None:
                    candidates.append((score, donor[0][1][3], id(donor), 'start'))
        if not candidates:
            continue
        candidates.sort()
        score, team, donor_key, side = candidates[0]
        if score > .75 or any(c[1]!=team and c[0]<score+.25 for c in candidates[1:]):
            continue
        signed = sum(p[2] for _,p in seg)*(1 if team==0 else -1)
        if signed < .35:
            continue
        proposals.append((score, seg, team, (donor_key, side)))
    used = set()
    recovered = 0
    for _, seg, team, key in sorted(proposals, key=lambda x:x[0]):
        if key in used:
            continue
        used.add(key)
        for _, p in seg:
            p[3] = team
        recovered += 1
    logger.info("Восстановлено фрагментов после потери ID: %d из %d", recovered, len(unknown))


def resolve_roles(observations, source_fps):
    """Only persistent role evidence may paint a tracked person yellow."""
    regular=defaultdict(list)
    gap=max(3,round(source_fps*TEAM_GAP_SECONDS))
    for pid,items in observations.items():
        start=0
        for end in range(1,len(items)+1):
            if end<len(items) and items[end][0]-items[end-1][0]<=gap: continue
            seg=items[start:end]; start=end
            counts=defaultdict(int)
            for _,p in seg:
                if p[4]: counts[p[4]]+=1
            if counts.get('REF') and counts.get('REF?'): counts['REF']+=counts.pop('REF?')
            role=max(counts,key=counts.get) if counts else None
            strong_team=sum(abs(p[2])>=1.15 for _,p in seg)
            needed=max(3,round(source_fps*.20))
            count=counts.get(role,0)
            # Never grant a role to a single frame, even when the track is short.
            if role and count>=needed and count>=.72*sum(counts.values()) and count>=.32*len(seg) and strong_team<=.25*count:
                for _,p in seg:
                    p[5]=role
                    p[3]=0 if role=='GK A' else 1 if role=='GK B' else None
            else:
                for item in seg:
                    item[1][5]=None
                    regular[pid].append(item)
    return regular


def player_appearance(frame, bbox):
    """Coarse clothing/footwear histograms; no face identification or extra weights."""
    h,w=frame.shape[:2]
    x1,y1,x2,y2=map(int,bbox)
    x1,y1=max(0,x1),max(0,y1); x2,y2=min(w,x2),min(h,y2)
    bw,bh=x2-x1,y2-y1
    if bw<14 or bh<36: return None
    parts=[]
    for top,bottom,side in ((.22,.47,.20),(.48,.68,.17),(.69,.85,.10),(.85,.99,.05)):
        crop=frame[y1+int(top*bh):y1+int(bottom*bh),x1+int(side*bw):x2-int(side*bw)]
        if crop.size<24: return None
        hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV).reshape(-1,3)
        H,S,V=hsv.astype(np.int32).T
        # chromatic hues + brightness of neutral pixels, retaining black footwear.
        codes=np.where(V<48,0,np.where(S<45,1+np.minimum(V//64,3),5+H//15))
        hist=np.bincount(codes,minlength=17).astype(np.float32)
        hist/=max(1.,hist.sum()); parts.append(hist)
    return np.stack(parts)


def appearance_distance(a,b):
    if a is None or b is None: return None
    # Shirt is shared by teammates; shorts, socks and shoes are more useful.
    d=.5*np.abs(a-b).sum(axis=1)
    return float(np.dot(d,[.20,.20,.25,.35]))


def _appearance_summary(items, appearances, end=False):
    # Spread the sample over the fragment; use only clean observations.
    n=len(items); window=items[-min(n,20):] if end else items[:min(n,20)]
    values=[appearances[id(p)] for _,p in window if id(p) in appearances]
    if not values: return None
    med=np.median(np.stack(values),axis=0); med/=np.maximum(med.sum(axis=1,keepdims=True),1e-6)
    return med


class CameraMotion:
    """Background motion in output-pixel coordinates, for offline linking."""
    def __init__(self):
        self.gray=None; self.mask=None; self.offset=np.zeros(2); self.epoch=0

    def update(self, frame, boxes, output_size):
        h,w=frame.shape[:2]; sw=min(640,w); sh=max(1,round(h*sw/w))
        gray=cv2.cvtColor(cv2.resize(frame,(sw,sh),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        mask=np.full(gray.shape,255,np.uint8)
        for x1,y1,x2,y2 in boxes:
            cv2.rectangle(mask,(max(0,int(x1*sw/w)-4),max(0,int(y1*sh/h)-4)),
                          (min(sw-1,int(x2*sw/w)+4),min(sh-1,int(y2*sh/h)+4)),0,-1)
        if self.gray is not None:
            points=cv2.goodFeaturesToTrack(self.gray,200,.015,8,mask=self.mask)
            success=False
            if points is not None and len(points)>=10:
                nxt,st,_=cv2.calcOpticalFlowPyrLK(self.gray,gray,points,None)
                if nxt is not None and st is not None:
                    good=st.ravel()==1; a=points.reshape(-1,2)[good]; b=nxt.reshape(-1,2)[good]
                    if len(a)>=10:
                        matrix,inliers=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=2.5)
                        if matrix is not None and inliers is not None and int(inliers.sum())>=max(8,int(.40*len(a))):
                            delta=np.median((b-a)[inliers.ravel()!=0],axis=0)
                            if np.linalg.norm(delta)<sw*.35:
                                self.offset+=delta*np.array([output_size[0]/sw,output_size[1]/sh]); success=True
            # A large visual discontinuity without a reliable motion estimate is
            # a probable cut. Never stitch identities across it automatically.
            if not success and float(np.mean(cv2.absdiff(gray,self.gray)))>48:
                self.epoch+=1; self.offset=np.zeros(2)
        self.gray=gray; self.mask=mask
        return self.epoch,self.offset.copy()


def reconcile_player_ids(observations, source_fps, cancel_event=None, appearances=None, camera=None):
    """Offline association of tracklets, with bidirectional motion and guarded links.

    IDs are independent of team labels. Allow short duplicate boundary overlaps,
    but never join two different simultaneously visible people. Long, ambiguous
    re-entries are deliberately left unresolved.
    """
    appearances = appearances or {}; camera = camera or {}
    fps=max(1.,source_fps); gap=max(3,round(fps*ID_RAW_GAP_SECONDS))
    def epoch(f): return camera.get(f,(0,np.zeros(2)))[0]
    def foot(item, stabilized=True):
        f,p=item; x1,y1,x2,y2=p[0]
        v=np.array([(x1+x2)/2,y2],float)
        return v-camera.get(f,(0,np.zeros(2)))[1] if stabilized else v
    def height(item): return max(1.,item[1][0][3]-item[1][0][1])
    def iou(a,b):
        inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
        return inter/max(1.,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
    def signature(items):
        votes=defaultdict(float); roles=defaultdict(int)
        for _,p in items:
            if p[3] is not None: votes[p[3]]+=max(.25,abs(p[2]))
            if p[5]: roles['REF' if p[5] in ('REF','REF?') else p[5]]+=1
        role=max(roles,key=roles.get) if roles and max(roles.values())>=max(1,len(items)*.35) else None
        team=max(votes,key=votes.get) if votes and max(votes.values())>=.70*sum(votes.values()) else None
        return team,role
    def velocity(items, end, stabilized=True):
        window=items[-8:] if end else items[:8]
        if len(window)<3: return None
        # Median of pairwise slopes, robust to one bad detection.
        slopes=[(foot(y,stabilized)-foot(x,stabilized))/(y[0]-x[0]) for i,x in enumerate(window) for y in window[i+1:] if y[0]>x[0]]
        if not slopes: return None
        v=np.median(slopes,axis=0); max_v=.24*float(np.median([height(x) for x in window]))*24/fps
        speed=np.linalg.norm(v)
        return v*min(1.,max_v/max(speed,1e-8))
    def summary(items,end):
        seq=items[::-1] if end else items
        vals=[appearances[id(p)] for _,p in seq if id(p) in appearances][:18]
        if not vals: return None
        a=np.median(np.stack(vals),axis=0); return a/np.maximum(a.sum(axis=1,keepdims=True),1e-6)
    segments=[]
    for raw,items in observations.items():
        if not items: continue
        items=sorted(items,key=lambda x:x[0]); start=0; established=None; contrary_start=None; contrary_count=0
        for k,(fi,p) in enumerate(items):
            if k>start:
                prev=items[k-1]; dt=fi-prev[0]
                # A cut or a long gap creates a separate hypothesis, not a new final ID.
                jump=min(np.linalg.norm(foot(items[k],True)-foot(prev,True)),np.linalg.norm(foot(items[k],False)-foot(prev,False))) / max(height(items[k]),height(prev))
                if dt>gap or epoch(fi)!=epoch(prev[0]) or (dt<=2 and jump>1.0):
                    segments.append((raw,items[start:k])); start=k; established=None; contrary_start=None; contrary_count=0
            label=p[3]
            if label is not None and abs(p[2])>=.55 and not p[5]:
                if established is None: established=label
                if label!=established:
                    if contrary_start is None: contrary_start=k; contrary_count=0
                    contrary_count+=1
                    if contrary_count>=max(4,round(.20*fps)):
                        if contrary_start>start: segments.append((raw,items[start:contrary_start]))
                        start=contrary_start; established=label; contrary_start=None; contrary_count=0
                else: contrary_start=None; contrary_count=0
        if start<len(items): segments.append((raw,items[start:]))
    segments.sort(key=lambda x:(x[1][0][0],x[0]))
    n=len(segments); sig=[signature(x[1]) for x in segments]
    app_start=[summary(x[1],False) for x in segments]; app_end=[summary(x[1],True) for x in segments]
    vel_start=[(velocity(x[1],False,True),velocity(x[1],False,False)) for x in segments]
    vel_end=[(velocity(x[1],True,True),velocity(x[1],True,False)) for x in segments]
    ends=defaultdict(list)
    for i,(_,seg) in enumerate(segments): ends[seg[-1][0]].append(i)
    limit=max(3,round(ID_LINK_SECONDS*fps)); overlap_limit=max(1,min(3,round(.10*fps)))
    links=[]
    for j,(raw_b,b) in enumerate(segments):
        if cancel_event is not None and cancel_event.is_set(): raise TrackingCancelled()
        fb=b[0][0]
        for f in range(max(0,fb-limit),fb+overlap_limit):
            for i in ends.get(f,[]):
                if i>=j: continue
                raw_a,a=segments[i]; dt=fb-f; seconds=max(0,dt)/fps; same=raw_a==raw_b
                if a[0][0]>=fb or b[-1][0]<=f or epoch(f)!=epoch(fb): continue
                ta,ra=sig[i]; tb,rb=sig[j]
                if ta is not None and tb is not None and ta!=tb: continue
                if ra and rb and ra!=rb: continue
                if (ra=='REF' and (tb is not None or rb!='REF')) or (rb=='REF' and (ta is not None or ra!='REF')): continue
                visual=appearance_distance(app_end[i],app_start[j])
                if visual is not None and visual>.55: continue
                if dt<=0:
                    shared={k:p for k,p in a if k>=fb}; other={k:p for k,p in b if k<=f}
                    common=set(shared)&set(other)
                    # No merge merely because two players crossed paths.
                    if not common or any(iou(shared[k][0],other[k][0])<.82 for k in common): continue
                    if visual is None or visual>.24: continue
                    score=.18+visual
                    links.append((score,i,j,0)); continue
                ha,hb=height(a[-1]),height(b[0]); scale=max(ha,hb)
                if min(ha,hb)<6 or not .38<=hb/ha<=2.65: continue
                modes=[]
                for k,stabilized in enumerate((True,False)):
                    p,q=foot(a[-1],stabilized),foot(b[0],stabilized)
                    direct=np.linalg.norm(q-p)/scale
                    horizon=min(dt,.85*fps); forward=vel_end[i][k]; backward=vel_start[j][k]
                    residuals=[]
                    if forward is not None: residuals.append(np.linalg.norm(q-p-forward*horizon)/scale)
                    if backward is not None: residuals.append(np.linalg.norm(q-p-backward*horizon)/scale)
                    prediction=float(np.mean(residuals)) if residuals else direct
                    motion=min(direct+.08,prediction)
                    modes.append((motion+.12*k,direct))
                motion,direct=min(modes,key=lambda x:x[0])
                if motion>.43+1.50*seconds or direct>.85+3.0*seconds: continue
                if seconds>1.0 and not same and (visual is None or visual>.22 or ta is None or tb is None): continue
                if seconds>2.0 and not same and (visual is None or visual>.14 or motion>1.35): continue
                if (ta is None or tb is None) and not same and (visual is None or visual>.30) and motion>.28: continue
                if min(len(a),len(b))<2 and not same and motion>.32: continue
                # For very short gaps motion is more useful than noisy shoe colours.
                vis=visual if visual is not None else (.18 if seconds<.25 else .34)
                score=.60*motion+.15*abs(np.log(hb/ha))+.12*seconds+vis*(.62 if seconds<.3 else 1.10)
                if same: score-=.20
                if score>1.0: continue
                links.append((score,i,j,0 if seconds<=.45 else 1))
    parent=list(range(n)); successors=set(); predecessors=set()
    chain_teams=[set() if t is None else {t} for t,r in sig]
    chain_roles=[set() if r is None else {r} for t,r in sig]
    chain_frames=[{f:p for f,p in seg} for _,seg in segments]
    def root(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    merged=0
    # Match reliable short gaps first, then reconsider candidates with unused endpoints.
    # The second pass avoids a failure where a blocked best candidate prevents
    # a compatible runner-up from ever being considered.
    for stage in (0,1):
        while True:
            if cancel_event is not None and cancel_event.is_set(): raise TrackingCancelled()
            out=defaultdict(list); inc=defaultdict(list)
            for score,i,j,tier in links:
                if tier>stage or i in successors or j in predecessors: continue
                ri,rj=root(i),root(j)
                if ri==rj: continue
                teams=chain_teams[ri]|chain_teams[rj]; roles=chain_roles[ri]|chain_roles[rj]
                if len(teams)>1 or len(roles)>1 or ('REF' in roles and teams): continue
                common=chain_frames[ri].keys() & chain_frames[rj].keys()
                if len(common)>overlap_limit or any(iou(chain_frames[ri][f][0],chain_frames[rj][f][0])<.82 for f in common): continue
                out[i].append((score,j)); inc[j].append((score,i))
            accepted=[]
            for j,choices in inc.items():
                choices.sort(); score,i=choices[0]; reverse=sorted(out[i])
                if reverse[0][1]!=j: continue
                margin=.07 if stage==0 else .13
                if len(choices)>1 and choices[1][0]-score<margin: continue
                if len(reverse)>1 and reverse[1][0]-score<margin: continue
                accepted.append((score,i,j))
            if not accepted: break
            for _,i,j in sorted(accepted):
                ri,rj=root(i),root(j)
                if ri==rj or i in successors or j in predecessors: continue
                teams=chain_teams[ri]|chain_teams[rj]; roles=chain_roles[ri]|chain_roles[rj]
                common=chain_frames[ri].keys() & chain_frames[rj].keys()
                if len(teams)>1 or len(roles)>1 or ('REF' in roles and teams): continue
                if len(common)>overlap_limit or any(iou(chain_frames[ri][f][0],chain_frames[rj][f][0])<.82 for f in common): continue
                parent[rj]=ri; chain_teams[ri]=teams; chain_roles[ri]=roles
                chain_frames[ri].update(chain_frames[rj]); chain_frames[rj].clear()
                successors.add(i); predecessors.add(j); merged+=1
    compact={}
    for i,(_,seg) in enumerate(segments):
        r=root(i)
        if r not in compact: compact[r]=len(compact)+1
        for _,p in seg: p[1]=compact[r]
    logger.info('ID reconciliation: %d raw, %d fragments, %d links, %d final',len(observations),n,merged,len(compact))
    return len(compact)


def deduplicate_display_ids(frame_records):
    """Remove only duplicate observations of the same accepted identity."""
    for players,_ in frame_records:
        best={}; keep=[]
        for p in players:
            pid=p[1]
            if pid is None: keep.append(p); continue
            old=best.get(pid)
            if old is None or (abs(p[2]),p[3] is not None,p[5] is not None)>(abs(old[2]),old[3] is not None,old[5] is not None): best[pid]=p
        keep.extend(best.values()); players[:]=keep

def recover_unassigned_ids(frame_records, source_fps, cancel_event=None):
    """Assign a missing ID only when the same identity brackets a detection."""
    tracks=defaultdict(list)
    for fi,(players,_) in enumerate(frame_records):
        for p in players:
            if p[1] is not None: tracks[p[1]].append((fi,p))
    candidates=defaultdict(list)
    limit=max(2,round(.40*source_fps))
    for pid,items in tracks.items():
        if cancel_event is not None and cancel_event.is_set(): raise TrackingCancelled()
        for (fa,a),(fb,b) in zip(items,items[1:]):
            dt=fb-fa
            if not 2<=dt<=limit+1 or (a[3],a[5])!=(b[3],b[5]): continue
            if a[3] is None and not a[5]: continue
            ra,rb=np.asarray(a[0],float),np.asarray(b[0],float)
            scale=max(ra[3]-ra[1],rb[3]-rb[1],1.)
            for fi in range(fa+1,fb):
                predicted=ra+(rb-ra)*(fi-fa)/dt
                for p in frame_records[fi][0]:
                    if p[1] is not None or (p[3] is not None and p[3]!=a[3]) or (p[5] and p[5]!=a[5]): continue
                    if a[3] is not None and p[2]*(1 if a[3]==0 else -1)<-.35: continue
                    if p[4] and not a[5]: continue
                    r=np.asarray(p[0],float)
                    inter=max(0,min(r[2],predicted[2])-max(r[0],predicted[0]))*max(0,min(r[3],predicted[3])-max(r[1],predicted[1]))
                    union=(r[2]-r[0])*(r[3]-r[1])+(predicted[2]-predicted[0])*(predicted[3]-predicted[1])-inter
                    iou=inter/max(1.,union)
                    if iou>=.55 and np.linalg.norm((r[:2]+r[2:]-predicted[:2]-predicted[2:])/2)/scale<.30:
                        candidates[fi].append((iou,pid,p,a))
    count=0
    for fi,choices in candidates.items():
        used=set()
        for score,pid,p,a in sorted(choices,key=lambda c:c[0],reverse=True):
            if p[1] is not None or pid in used: continue
            if any(q is not p and other==pid and val>score-.15 or q is p and other!=pid and val>score-.15 for val,other,q,_ in choices): continue
            p[1]=pid; p[3]=a[3]; p[5]=a[5]; used.add(pid); count+=1
    logger.info('Recovered IDs for %d unassigned detections',count)
    return count


def interpolate_missing_players(frame_records, source_fps, output_size, cancel_event=None):
    """Bridge short internal gaps only. No extrapolation or possession credit."""
    tracks=defaultdict(list)
    for fi,(players,_) in enumerate(frame_records):
        if cancel_event is not None and cancel_event.is_set(): raise TrackingCancelled()
        for p in players:
            if p[1] is not None: tracks[p[1]].append((fi,p))
    max_missing=max(1,round(MAX_RENDER_GAP_SECONDS*source_fps))
    w,h=output_size
    recovered=defaultdict(list)
    def overlap(a,b):
        ix=max(0,min(a[2],b[2])-max(a[0],b[0]))
        iy=max(0,min(a[3],b[3])-max(a[1],b[1]))
        return ix*iy/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    for pid,items in tracks.items():
        if cancel_event is not None and cancel_event.is_set(): raise TrackingCancelled()
        for (fa,a),(fb,b) in zip(items,items[1:]):
            dt=fb-fa
            if not 2<=dt<=max_missing+1 or (a[3],a[5])!=(b[3],b[5]): continue
            if a[3] is None and a[5] is None: continue
            ra,rb=np.asarray(a[0],float),np.asarray(b[0],float)
            ha,hb=ra[3]-ra[1],rb[3]-rb[1]
            if min(ha,hb)<10 or not .72<=hb/ha<=1.40: continue
            ca,cb=(ra[:2]+ra[2:])/2,(rb[:2]+rb[2:])/2
            if np.linalg.norm(cb-ca)>max(ha,hb)*(.35+2.2*dt/max(1,source_fps)): continue
            for fi in range(fa+1,fb):
                r=np.rint(ra+(rb-ra)*(fi-fa)/dt).astype(int)
                r=np.clip(r,[0,0,0,0],[w-1,h-1,w-1,h-1]); r=tuple(map(int,r))
                if r[2]<=r[0] or r[3]<=r[1]: continue
                if any(p[1]==pid or overlap(r,p[0])>.42 for p in frame_records[fi][0]): continue
                if any(overlap(r,p[0])>.42 for p in recovered[fi]): continue
                recovered[fi].append([r,pid,0.,a[3],None,a[5]])
    logger.info('Восстановлено коротких пропусков рамок: %d',sum(map(len,recovered.values())))
    return recovered


def torso_overlapped(bbox, others):
    x1, y1, x2, y2 = map(float, bbox)
    w, h = x2-x1, y2-y1
    torso = (x1+.24*w, y1+.20*h, x2-.24*w, y1+.55*h)
    tx1, ty1, tx2, ty2 = torso
    area = max(1., (tx2-tx1)*(ty2-ty1))
    for ox1, oy1, ox2, oy2 in others:
        overlap = max(0., min(tx2, ox2)-max(tx1, ox1))*max(0., min(ty2, oy2)-max(ty1, oy1))
        if overlap/area > .35:
            return True
    return False


def process_video(video_path: str, writer: VideoWriterAsync, model: YOLO,
                  tracker_config: str, output_size: tuple[int, int], device,
                  hardware_name: str, calibration: TeamCalibration,
                  cancel_event: threading.Event,
                  progress_callback: Callable[[int, int, str], None],
                  total_frames: int, source_fps: float = 24., view=ViewOptions(),
                  preview_callback=None, stats=None) -> tuple[int, int]:
    reader = None
    fps_counter = FpsCounter()
    use_half = can_use_half(device)
    observations = defaultdict(list)
    appearances = {}
    camera = {}
    camera_motion = CameraMotion()
    frame_records = []
    rejected_stands = 0
    possession_history = deque(maxlen=10)
    unique_player_ids = set()
    frame_index = 0
    reach_cap = max(60, int(output_size[1] * AI_REACH_FRAME_RATIO))
    try:
        reader = VideoReader(video_path, cancel_event, queue_size=12)
        while True:
            if cancel_event.is_set():
                raise TrackingCancelled()
            ok, raw_frame = reader.read()
            if not ok:
                break
            try:
                results = model.track(raw_frame, persist=True, tracker=tracker_config,
                                      classes=[CLASS_PERSON, CLASS_BALL], conf=AI_CONF_TRACK,
                                      iou=AI_IOU, imgsz=view.imgsz, device=device,
                                      half=use_half, verbose=False)
            except Exception:
                if frame_index != 0 or not tracker_config.endswith('_reid.yaml'):
                    raise
                logger.exception('Native ReID unavailable; restarting with compatible tracker')
                tracker_config = create_custom_tracker(False, source_fps)
                model = YOLO(resolve_model_path(), task='detect')
                results = model.track(raw_frame, persist=True, tracker=tracker_config,
                                      classes=[CLASS_PERSON, CLASS_BALL], conf=AI_CONF_TRACK,
                                      iou=AI_IOU, imgsz=view.imgsz, device=device,
                                      half=use_half, verbose=False)
            sx = output_size[0]/raw_frame.shape[1]
            sy = output_size[1]/raw_frame.shape[0]
            players, balls_data = [], []
            boxes = results[0].boxes
            motion_boxes = []
            pitch = PitchBoundary(raw_frame) if view.filter_stands else None
            if boxes is not None and len(boxes):
                coords = boxes.xyxy.cpu().numpy()
                classes = boxes.cls.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()
                ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
                person_indices = [i for i in range(len(coords)) if classes[i] == CLASS_PERSON and confs[i] >= (AI_CONF_PERSON_TRACKED if ids is not None and ids[i]>=0 else AI_CONF_PERSON_OUTPUT)]
                # Exclude stand detections before building appearance and ID history.
                if pitch is not None:
                    accepted = [i for i in person_indices if pitch.allows(coords[i])]
                    rejected_stands += len(person_indices)-len(accepted)
                    person_indices = accepted
                person_set = set(person_indices)
                motion_boxes = [coords[i] for i in person_indices]
                for i, (bbox, cls, conf) in enumerate(zip(coords, classes, confs)):
                    x1,y1,x2,y2 = map(float, bbox)
                    rect = (int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy))
                    if cls == CLASS_BALL and conf >= AI_CONF_BALL:
                        balls_data.append((rect, float(conf)))
                    if cls != CLASS_PERSON or i not in person_set:
                        continue
                    pid = int(ids[i]) if ids is not None and ids[i] >= 0 else None
                    if conf < (AI_CONF_PERSON_TRACKED if pid is not None else AI_CONF_PERSON_OUTPUT):
                        continue
                    others = [coords[j] for j in person_indices if j != i]
                    overlapped=torso_overlapped(bbox, others)
                    role_hit=None if overlapped else calibration.role_evidence(raw_frame,bbox)
                    ev = (calibration.occluded_evidence(raw_frame, bbox, others)
                          if overlapped else calibration.evidence(raw_frame, bbox))
                    # No ID: accept only decisive appearance, not an arbitrary inherited team.
                    team = (0 if ev > 0 else 1) if pid is None and abs(ev) >= TEAM_MIN_EVIDENCE else None
                    record = [rect, pid, ev, team, role_hit, None]
                    players.append(record)
                    if pid is not None:
                        unique_player_ids.add(pid)
                        observations[pid].append((frame_index, record))
                        if view.merge_ids and not overlapped and conf>=AI_CONF_PERSON_TRACKED:
                            descriptor=player_appearance(raw_frame,bbox)
                            if descriptor is not None: appearances[id(record)]=descriptor
            if view.merge_ids:
                camera[frame_index]=camera_motion.update(raw_frame,motion_boxes,output_size)
            frame_records.append((players, balls_data))
            frame_index += 1
            if preview_callback is not None and (frame_index == 1 or frame_index % PROGRESS_EVERY_N_FRAMES == 0):
                preview_callback(raw_frame)
            if frame_index % PROGRESS_EVERY_N_FRAMES == 0:
                progress_callback(int(total_frames*.5+min(frame_index,total_frames)*.4), total_frames, "Распознавание и сбор истории игроков")
        reader.release()
        reader = None
        if cancel_event.is_set():
            raise TrackingCancelled()
        logger.info("Отсеяно детекций за границей газона: %d", rejected_stands)
        progress_callback(int(total_frames*.9), total_frames, "Проверка команд и восстановление ID")
        regular = resolve_roles(observations, source_fps)
        resolve_track_teams(regular, source_fps, cancel_event)
        raw_id_count=len(unique_player_ids)
        final_id_count=reconcile_player_ids(observations, source_fps, cancel_event, appearances, camera) if view.merge_ids else raw_id_count
        logger.info("ID: исходные=%d, итоговые=%d", raw_id_count, final_id_count)
        if view.merge_ids:
            deduplicate_display_ids(frame_records)
            recover_unassigned_ids(frame_records,source_fps,cancel_event)
        recovered_frames=interpolate_missing_players(frame_records,source_fps,output_size,cancel_event)
        team_colors=[calibration.color(0),calibration.color(1)]
        if stats is not None:
            stats.update(source_fps=float(source_fps), raw_ids=int(raw_id_count),
                         team_colors=[list(map(int,c)) for c in team_colors],
                         ball_frames=0, near_a=0, near_b=0, rejected_stands=int(rejected_stands),
                         ref_frames=0, unknown_frames=0)
        progress_callback(int(total_frames*.9), total_frames, "Разметка проверенных команд")
        # Second decoding pass: no inference, only draw final team labels.
        reader = VideoReader(video_path, cancel_event, queue_size=12)
        for frame_index, (players, balls_data) in enumerate(frame_records):
            if cancel_event.is_set():
                raise TrackingCancelled()
            ok, raw_frame = reader.read()
            if not ok:
                raise RuntimeError("Повторное чтение видео завершилось раньше ожидаемого")
            frame = cv2.resize(raw_frame, output_size, interpolation=cv2.INTER_AREA)
            players_data = []
            for rect, pid, ev, team, role_hit, role in players:
                team_name = "Team A" if team == 0 else "Team B" if team == 1 else "Unknown"
                color = team_colors[team] if team is not None else UNKNOWN_COLOR
                if role in ("REF", "REF?"): color,team_name=REF_COLOR,role
                players_data.append((rect, pid, color, team_name, role))
            # Pick the highest-confidence ball.
            best_ball = max(balls_data, key=lambda item: item[1]) if balls_data else None
            ball_center = None
            if best_ball is not None:
                bx1, by1, bx2, by2 = best_ball[0]
                ball_center = ((bx1 + bx2) // 2, (by1 + by2) // 2)

            # Possession is a proximity estimate, not proof of ball control.
            possession_text = ""
            closest_player_id = None
            if ball_center is not None and players_data:
                minimum_distance = float("inf")
                for (x1, y1, x2, y2), player_id, _color, team_name, _role in players_data:
                    if player_id is None or team_name not in ("Team A","Team B"):
                        continue
                    player_height = max(1, y2 - y1)
                    feet = ((x1 + x2) // 2, y2)
                    distance = float(np.hypot(ball_center[0] - feet[0], ball_center[1] - feet[1]))
                    max_reach = max(5, min(int(player_height * 0.65), reach_cap))
                    if distance < minimum_distance and distance < max_reach:
                        minimum_distance = distance
                        closest_player_id = player_id
                if closest_player_id is not None:
                    team = next(p[3] for p in players_data if p[1]==closest_player_id)
                    possession_history.append((closest_player_id,team))
                else:
                    possession_history.clear()
            else:
                possession_history.clear()

            if possession_history:
                id_counts: dict[int, int] = defaultdict(int)
                for pid, _team in possession_history:
                    id_counts[pid] += 1
                stable_id = max(id_counts, key=id_counts.get)
                stable_team = next(
                    team for pid, team in reversed(possession_history) if pid == stable_id
                )
                possession_text = f"Near ball: {stable_team} #{stable_id}"

            if stats is not None:
                stats['ball_frames'] += int(best_ball is not None)
                stats['ref_frames'] += int(any(p[4] in ('REF','REF?') for p in players_data))
                stats['unknown_frames'] += int(any(p[3] == 'Unknown' for p in players_data))
                # Count only frames with a current detected ball and nearby classified player.
                if closest_player_id is not None:
                    current_team = next(p[3] for p in players_data if p[1] == closest_player_id)
                    if current_team == 'Team A': stats['near_a'] += 1
                    elif current_team == 'Team B': stats['near_b'] += 1
            for rect, player_id, color, team_name, role in players_data:
                draw_player(frame,rect,player_id,color,team_name,view,
                            player_id is not None and player_id==closest_player_id,role)
            recovered = recovered_frames.get(frame_index, [])
            render_pitch = PitchBoundary(frame) if recovered and view.filter_stands else None
            for rect,pid,ev,team,role_hit,role in recovered:
                if render_pitch is not None and not render_pitch.allows(rect):
                    continue
                team_name = "Team A" if team==0 else "Team B" if team==1 else "Unknown"
                color = team_colors[team] if team is not None else UNKNOWN_COLOR
                if role in ("REF","REF?"): color,team_name=REF_COLOR,role
                draw_player(frame,rect,pid,color,team_name,view,False,role)
            if best_ball is not None:
                draw_ball(frame,best_ball[0])

            fps = fps_counter.tick()
            display_and_write(
                frame, writer, fps, hardware_name,
                "Football AI", possession_text, cancel_event, view, preview_callback
            )

            if frame_index % PROGRESS_EVERY_N_FRAMES == 0:
                progress_callback(int(total_frames*.9+min(frame_index+1,total_frames)*.1), total_frames, "Разметка проверенных команд")
        return len(frame_records), final_id_count
    finally:
        if reader is not None:
            reader.release()


# =============================================================================
# Main processing orchestration
# =============================================================================
def run_tracking(video_path: str, cancel_event: threading.Event,
                 progress_callback: Callable[[int, int, str], None], manual=False, view=ViewOptions(),
                 preview_callback=None, stats=None, manual_samples=None):
    device, hardware_name = get_hardware()
    output_path = build_output_path(video_path)
    writer = None
    completed = False
    frames_processed = 0
    unique_players = 0
    started = time.perf_counter()
    _initialized_windows.clear()

    probe = cv2.VideoCapture(video_path)
    try:
        if not probe.isOpened():
            raise RuntimeError("Не удалось открыть видеофайл.")
        source_fps = probe.get(cv2.CAP_PROP_FPS)
        fps = float(source_fps) if source_fps and source_fps > 0 else 30.0
        total_frames = int(probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, first_frame = probe.read()
    finally:
        probe.release()

    if not ok or first_frame is None:
        raise RuntimeError("Видео пустое или повреждено.")

    output_size = make_output_size(first_frame.shape[1], first_frame.shape[0])
    model_path = resolve_model_path()
    tracker_config = create_custom_tracker(False, fps)
    logger.info("Модель: %s | Устройство: %s", model_path, hardware_name)

    try:
        # Pass 1: automatically learn the two dominant shirt appearance groups.
        if manual:
            if manual_samples is None:
                raise RuntimeError("Сначала завершите ручную калибровку в видеоплеере.")
            calibration = manual_samples
            progress_callback(int(total_frames*.5), total_frames, "Ручная калибровка завершена")
        else:
            calibration = calibrate_teams(
                video_path, model_path, tracker_config, device,
                cancel_event, progress_callback, total_frames, view.imgsz, view.filter_stands, preview_callback
            )
        if cancel_event.is_set():
            raise TrackingCancelled()

        logger.info(
            "Калибровка завершена: Team A=%d, Team B=%d, separation=%.3f",
            calibration.cluster_sizes[0], calibration.cluster_sizes[1],
            calibration.separation
        )

        # Pass 2: re-run tracking, classify players against the learned models,
        # and write the annotated video. A fresh YOLO instance resets tracker state.
        model = YOLO(model_path, task="detect")
        if view.native_reid and native_reid_available(model_path):
            tracker_config = create_custom_tracker(True, fps)
            logger.info('Native ReID enabled (auto)')
        writer = VideoWriterAsync(output_path, fps, output_size)
        progress_callback(int(total_frames * 0.5), total_frames, "Повторная обработка видео")
        frames_processed, unique_players = process_video(
            video_path, writer, model, tracker_config, output_size, device,
            hardware_name, calibration, cancel_event, progress_callback, total_frames, fps, view, preview_callback, stats
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        writer.release()
        if writer.thread.is_alive() or writer.frames_written != frames_processed:
            raise RuntimeError("Запись видео не завершена полностью.")
        writer = None
        completed = not cancel_event.is_set()
        if completed:
            progress_callback(total_frames if total_frames > 0 else frames_processed,
                              total_frames if total_frames > 0 else frames_processed,
                              "Готово")
    except TrackingCancelled:
        logger.info("Обработка отменена пользователем")
        completed = False
    finally:
        if writer is not None:
            writer.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        _initialized_windows.clear()

        if not completed and output_path.exists():
            try:
                output_path.unlink()
            except OSError:
                logger.warning("Не удалось удалить неполный файл: %s", output_path)

    elapsed = time.perf_counter() - started
    if stats is not None:
        stats.update(frames=int(frames_processed), players=int(unique_players), elapsed=float(elapsed),
                     hardware=str(hardware_name), model=Path(model_path).name)
    return output_path if completed else None, completed, frames_processed, unique_players, elapsed


def save_report(video_path: str, output_path: Path, frames: int,
                unique_players: int, elapsed: float, stats=None) -> Optional[Path]:
    try:
        report_path = output_path.with_suffix(".txt")
        with report_path.open("w", encoding="utf-8") as report:
            report.write("Football AI — отчёт об анализе\n")
            report.write("=" * 44 + "\n")
            report.write(f"Исходное видео: {video_path}\n")
            report.write(f"Результат: {output_path}\n")
            report.write(f"Обработано кадров: {frames}\n")
            report.write(f"Итоговых ID (не число реальных футболистов): {unique_players}\n")
            report.write(f"Время обработки: {elapsed:.1f} сек\n")
            if elapsed > 0:
                report.write(f"Средняя скорость: {frames / elapsed:.2f} FPS\n")
            if stats:
                a,b = stats.get('near_a',0),stats.get('near_b',0)
                report.write(f"Кадров с обнаруженным мячом: {stats.get('ball_frames',0)} / {frames}\n")
                report.write(f"Кадров с мячом возле игрока команды: {a+b} / {frames}\n")
                if a+b:
                    report.write(f"Оценка владения среди определённых кадров: A {100*a/(a+b):.1f}% / B {100*b/(a+b):.1f}%\n")
                else:
                    report.write("Оценка владения: недостаточно данных.\n")
                report.write("Метод: расстояние от обнаруженного мяча до ног игрока; не доказательство контроля мяча.\n")
                report.write(f"Исходные ID: {stats.get('raw_ids','—')}\n")
                report.write(f"Отсеяно детекций вне газона: {stats.get('rejected_stands',0)}\n")
        return report_path
    except OSError:
        logger.exception("Не удалось сохранить отчёт")
        return None


# =============================================================================
# Tkinter UI
# =============================================================================

# Studio interface. All Tk operations run on the main thread; only the
# inference worker touches YOLO. A single-slot preview avoids frame backlog.
BG = '#0e151d'
PANEL = '#18222d'
FIELD = '#253441'
TEXT = '#eef4f7'
MUTED = '#a4b4c3'
ACCENT = '#62dfb1'
BORDER = '#30434f'
CARD = '#202d38'


# Embedded high-resolution crop of the supplied demonstration video. This keeps
# the preview self-contained in both the Python file and PyInstaller builds.
_STUDIO_PREVIEW_JPEG = (
    b"/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgICAgMCAgIDAwMDBAYEBAQEBAgGBgUGCQgKCgkICQkKDA8MCgsOCwkJDRENDg8Q"
    b"EBEQCgwSExIQEw8QEBD/2wBDAQMDAwQDBAgEBAgQCwkLEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQ"
    b"EBAQEBAQEBD/wAARCAJsA9wDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUF"
    b"BAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVW"
    b"V1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi"
    b"4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAEC"
    b"AxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVm"
    b"Z2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq"
    b"8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD9GlvYm55/KnC+h6fMPwqilrqI4yPyqT7Nfbckj0xXWZ3Lf2+HP8X5U4ahEPvB/wAqorba"
    b"g3enx2uoBuGOMd6B2Lw1O3HB3flUqajbscYf8qzjBes2Bz7gU9be86bjUtjRpfbYh2c/hR9vjAJ2OfwrMePUl43HHalVb88NIRnp"
    b"xTA0l1RQfuP+VSjVIgPmR8/SslY9Rz98/TFAXUByJP0pCNZ9VhAOyOQ/hUZ1Nc/6uT8qzSl+Rgy4H0phjv8APMv04osBo/2kRz5T"
    b"cUh1YEcW0n5VltHfdpie9N8nUuokb1ppAan9qsf+XWQ0h1Run2SXmsvydSPIlb86PI1Lr5z/AJ0mBqDU5e1nJihtSm7Wb8e9ZRg1"
    b"I8+Yx/4FSeRqOfvvj/epAbH224PS2I+poN5c/wDPvj6msoWt6TzKw/4FS/Y7wnmc8e9UBp/bLw9LdfxbFH2u9/590/77FZ39m3L9"
    b"ZWJ92qQaPKTy5A/36HoMvLdX/wDDbof+B0vnajnP2eL/AL7qpHo8ik/vc/Vql/sWTOfMT/vo1LYWJnmvwOUtx9XpklxeeWyyPbLn"
    b"/apjaI5HLRn65qF9GlXlZI/pRq0J3TPN/iH43k02yvtBtLG3uJ/LJMQO4y59PSvhz4t6PZi+j1PQYdOtNQBLPZWUnmmE/wATOegO"
    b"e1fYvxA8A6drXii6l0/xatnq8NsWEedu0dvrmvlDxT4O1P4X6td3l1c2Ur6wWaSeZPldvRM964cSpNWOmjY4OGG3uLvTpNORb25f"
    b"5rl2ypRj7+9UfFiaXaG50SHTo59RlADzuS3k5/u10mrXGj6Rpn2TSbwXOoTqJ5poFIihY/wlu9cLpV8bbV92sRPerJIN8hOAinqc"
    b"158Z2djqaI/FXgLUPCek2VpqDQSXWpW/2mJonDNt9yP5VymlyTWcsUbcSNJgM3Qe5r3TxB4C8M6Z428Paz4c+0XOh31urT+dKZNs"
    b"p6gZ+7n0rzj4s6b4f0/4iz2Wj4j08orlY2BCE/eHHeqqQt7yHTd9Gd4fEGl+O44ND8QXDQarpltmzmjGY5BjoPevMr/TNe0+ZrWY"
    b"psWXLDadw56/Sn+GtVn8PeIl1Tw1O7mJQEaSPzNp74BrV1jxVqusJd6hqc6xzglmZkCE+wHes51G42LULO5hak0VjqkMtrLLLGkS"
    b"s0vl7fm7gVs+GfD9n4+1wSXdxIunwA/aCF+fp1xWFpNlqvie7zbXyqyjcfNfChfao9P8SXXgrxNFqOlh1eBts6M+Fn55x6is8PB8"
    b"3MwqVFax1Fzong4a5c6fokOraxpFmd0kixFdqgdCfQGqPxAHhPTYdPuPCmmzwFkzIJHBOe23Fb2s/EOx1HVzfT2Nz4b0rUIwL1Lf"
    b"BE/HPTsa9UiP7OF58I59Vsb2zGpwLsUvjzj9Aa9VKMlY422nex47oGqWM3hb7U97ex6uWxslkLq47AE9B7VVtNWuvHsp8Bp4Kttw"
    b"O6S8gG2ZeeSa12ufBsxso/C+lXF9rV7hImKkQxnPBYe9ZWr+DfiIviq503TRBYatZxCe9ms3wqoeRuIPSso07s1c00SeMvg/e+F4"
    b"0+wwy31uIg/7wZYMOox6Vn3F3NceHxPcT6fZNhU8uNwjSDoMr1JFdf8ADb4p3ngP4lWEnxRhOvadEuyaK1PmeYCOMDpn2rQ8c+GP"
    b"gt4y+Iusa3rU934M027AuNBuLyAw5bGSNvpmtnSjYyVRp6nksVhJZXkEVz4fE8ciiTzN+A4+nUVWhkt/DutXmrat4Wlk06Q/ubfg"
    b"FT7buv1q9ZLPqvieXRNL1JtTv0l2Wrbh5U6g/ezXsPin4Z/ED4pN4c8Ma1Z6boF7bgxWsgYBZmI/iNcaoO+hq6qsef8Agf4sf2Lf"
    b"6vceFvD+lWkd3ZNG9tqpBTOPvJ6NXJ/BrX9Q8K+K11a20q3nu7mV+ZlxGrMxPT0pnxh+FHjD4Y+J08K+I9Phle12yPeWzFkkz2pv"
    b"ibxu3ifTdG0/SdJi0u40riW4tV2PMOnPvWytFWJXvao6jxZros/HN7qPjXT1a01UbblbRMgemwd688v9T06y1+XUvDdlNZ2IYeV5"
    b"i4cgfxH3NegeM/CXh+08O6FrF38WbXVhfv5ZtOGlsmI53heRXEX4gtZTA4OoWEQIWaKMgsvrzWFa8ti4nc/FHWfhb4o8CadceGvt"
    b"MPiGGIfa5GU+XIccgep96f8ACr4T/EKLwfbfFHw1rd1Y6Vczi0v7m3fDRknG1x6V5XZ3sASaFrdpLeY/udgyR/8AXr6X/Yu8S6j4"
    b"kuvE3wK+zxy22vWTS24mfC279PM+oPNbUby0YpaK439q/RvHXgz4RaH4R8SQzXNhcTR3NlexyboyepBx3r5g0/SLmbQrjV4pX+2R"
    b"E7IycMw9q+yfjp44gsfgJqXwg8a3FtqOu6BeeRbyebiUlTw4U+gr4113UJY9NiCMUYL95TyWx1NXVmvhMoJ7noPheLxfr3wuk1CG"
    b"xmQ2chaS+yQuwdVY9DWbrq6VP4btZ01ORL4gLNbNyHz/ABCvWfAHiPR9U/Zqi+Fng2/hufEviTUYoruw/wCWqqTzIvtUv7R3wP8A"
    b"CfwY8JaLd3Grzy+IroIHsCmUHHJ3Vn7JtXNFKzPONH8c+J4dCs/CUUdstnbuJYzIpy/+yT6VzfjvULy31J44YYYLif5porM5Rc9A"
    b"MV1uk3thb6As/iDT3jwhW0njIXDH+FgfvfhXSfAfwx4Y13fJ4htFma8vwvns4HlID1wfanTp67lSkrHb/C9/h7onwR1LUrxGjn2q"
    b"txKYs7HY4wp7V6P8ffjbpOk/B7wr4M8CeN4tbh1DyF1SygjDG2sgoLBnxkE81xX7WNl4D8PeErG08CyxvZefFHc20Bw0xHYqOvrW"
    b"JY/BxtB+Ck3jGRJLSHVV3TNMowiHoAT0rqd4ow0bOm0/4ueCfG/inSPBHhbU/wDhGPAltpwF2t/CIy0y/wB1/wCIVmftNeIXTwbZ"
    b"2PhrxQbmziLRI0c/M8Z6BUH8I9a8g0Hwj8Rtd8LvY6R8NJr3w7f3QC64QT9njDfOB68V0/xa8F6N4KudFf4Tadf63JDbBtYurmNp"
    b"UslA5jAP3R15o1cQ0UjzDwH47+IHgHR76Lw1rU9hDfr5V2nlhkkU9jn2rU1rWtS8U6HDH4n1m/V7Zd1hbPP+4cd8L61T1nxAV046"
    b"VDaDZOplcuoBVv8AZ9q5q31iS3likeVG8oYjWQbgPpmuFylGWpta6Or0rwhc6do8fjS9aCOx80QrE74d2P8AdXqaoajYW9xqBigV"
    b"roGQFWKFVj9sV7R8OPhufjt4fudQ1nVbWwuNEtzJZFBsViBz8vdjXjY1DU7XULmO7ABgdoyduCdpxnFZVns0aU3pZnp+s6/8OdRt"
    b"NH8Pad4Jmht47fZeXco2fvsfeQ9xms/UdW8IrPaeD9UvU1HTrU+b9qjQmRFP8Kj1FZeq+PY/FXh6HSzoe25sRtF6AFjC/wC1jqa4"
    b"WO2F9qiW6XAEy/MecAj61fPpcOVPY7HVIdGvde+zeGH1GbQYnQfvoWWTn7x2e1dvr19oFtoreHPBGqw6plA0wkj2zj1C59K4LRfi"
    b"N4h8J6k+k2MMMRvExKXXLMB3VjwK6NdK0Dx5PPqml63Lpl3BAWvpLvCNK/8AdjA7VXMprQTXKzX8L6J4RuvCBOsQapb68Xza3JTN"
    b"uwz0c+1d/wDDuTXbTxLYajH4ivbnxHpsqC306GHfaNCerOw/rXkfw6ttcso7jxO9vPqmgaRcBL6Bpd0Z57r1Fe9aL8ffCPwc1XU/"
    b"F/hrwWklhrlosKMsgf7I5GOQeSvtV0Wk7MyqK6PV/iF8QNd8b3Fz4CvL2zubswBJNOsogvDD+J+p9xXonhi50T9n/wANeHtE8Rap"
    b"G0GpReTLaMd7o+OAijmvDdJfwn4g8IHxNp5uNL8XXqtM+q20hSOAHkM3qPavPPh4/iPT/iFYaj8QNZTWbe4uxDY6vJOfLgbPO4P0"
    b"z612p2MFHQ+gPFvxFk0vxHL4p8VX8eneHtLXNjplxxPLk8sVHIz2B616Z4I1b/hPVW/8M+GNYtdO1mELJqg/cgLj7oU9veujufgl"
    b"8PfGF7D4m1KG31aO5tvJn3fOkw7EHpketUvAej+NPAWsS+HLHxJZ6p4XVyLK0nTZc2qk/c3fxAdqpE9bHR/8K/8ABXh/Sit3Y3Wo"
    b"SQLukLys8je+K2vD8Wl3umrcW1nNbQLwiSjDAUeJImnjW7s55YrmEEfu+dw/ukd65rwPrWq61eppni/TbjTNUtmaS2UcR3MOeuKu"
    b"1hNHem3hubN4IwAJFK59K5Kz+HD6drEF5BqRurSNsvbXA3AHrlc12+0ABVGPwpfL9qGyb9iNUijXZFGEUdAowBSgA0/y6UR470XQ"
    b"ajAMU2pglM8s+lF0DEIzSbfenlSOvFIQadwsIPlNKTng0jdOlJkZ70CZIHwBxR5ntTM5paLCJVbPOKfUKcfjUgbHGKze5SHUUmaW"
    b"kMKKKKACikpaACiikyOtAATik3e1NLAg9sVG0gUZJ/Wmk2BMTmkyBUBuYQMtKo/Gon1C0U4+0J+dPlAt7hRuFZx1a0XpIW+gNA1a"
    b"FjhYZif93pT5QNEmkDeorOOoSn7llKfqMUgutSdvksAo/wBpqOUDSDUhbJxWcX1U8bYU/GjbqLAbrhF/3RT5Qui+Wz0pCTzis/7L"
    b"cPw1/J+FNbTlx89zM2OfvU7W0AvGZAcGRR+NI11AoyZkA+tUjp1r/Ejn33VJ9islIIhUZ9TTsK499RtFHNwD9OajbVLMfxP7fLT9"
    b"llEP+WK/XFNe9tF+XzIyAO1AyFtSBP7u3lb/AIDQLu8b7lg+PUnFObVrRPuuzewWozrCOcR28zfhT8wBm1WUjZbRqPdqa1vqp5a5"
    b"hjz6DNI2oXJxtsZTz3oF1qD8pZbf940bksQWN8xJfUfyWkfTmON2oTH6U5W1Uk5SJOfrSGLUWyXvkUey9KLajT0GrpForbnaZ89c"
    b"k07+zrIEgWo/Fqi8ls4m1Vsd8DFMe3sFyZL+Rv8AgdD0EtS2kVpCciGFfqBSG7tlODLDx6YrPYaQD8xMn1JNI02mg4TTsj1waWpQ"
    b"/dRmmFsUnmVqZEu/HSlD7e9QGXFJ5me1AFlZwvHPFJ5hzz65qvuzTtw/vUWDmJ2lz0NIXzn3qHd+NJ5uetOwKV2TvKTj5qTdhcZ6"
    b"1WeQKevWk84HvSt0Kb6lhn4xSFjUIkHQHmk80etOxPMTZNN31GJR60zeCMg0WEpE2/HSgOc4zUWeOuc0ZI60h3LO4Uzd71HvJoDG"
    b"m2CfclBqRDzVcMaerUkDLBcjHNPWQY5qqXJPNKHNDBOxdVhinh8d6pq5A61KsvPJ4pJXKTLO8Edajk56VE03y9Oao3WtWkM62plI"
    b"kc4UYzmi1mF7le68L6LPcyaqdHgmvnH+skHJPbn0r5H/AGxfC3ii+j0Vr/SYFtLKfcstv9xCeze3vX2P5x27S+azPE2n6Dqukyw6"
    b"7YxXVuELOkgBGAKyqxTWppCXKz8z9D1DStQiu9D1GdbKd8RgW1v5hlx/Kqer/CPxdYWzautxBFZIBItpdLsnkTu2PSvXtQ1H4dw/"
    b"GO78U+G/DAm07RoMCxt4mzcTA9T2qn8QPh98X/jGw+KGmWA0y1h8zZaTSkYiUdMcfKBXmvDxvzHX7S5wNp4b1zU9Kj1W0u5NMWCP"
    b"zoo3kzbShfQn1xXkPjTxFJ4jm+2fYraC7PyMkSbQMdT7mqut674usrmfTbjWbg2fnMq2xclVP+znoM1RltL2GBF1Q7Z5AJFIPO09"
    b"KwqS53yI0i+XU6T4XLLe3l3bpZtLOibQ5UnywR14+lXfiFp/iW/0kahqHiDTLi0sgFTyFCMOehHU/WneH/hr8WNM0Obxn4b068/s"
    b"e6jInuLY5+QDqcdB1qto9v4MPhZr6/vWl1VJQBZtna6E8n0zWipKK1B1GZ2kWem6dbf2qZ4LuNIwGjSUhpMdhViTU/Bus6ayuj28"
    b"5BJEvJQ+gPpWP4ltLM64L3w1iCzEQLCQBQDjkCum8N22h3vhe9u7zTJL26KfuDCMsj49PSocewdLsw9NmTVGg0jUkR7WMFEkZsBR"
    b"6muw+EvgbwVqeqappHijU7LTU5+y3szhYx3wM9a8uu9Ru0drO6tmh5GVAwc1b0nVLOHUI5tWWS4tQApifr7Yz0rCNSalY1tFrQ31"
    b"0jWvD3xB1HS/B2s2yxoQDcxfOskQ/ijJ6Gu0034XeI/HMF5r/gPxtAfKj8u+aS58mWYjOQc/e71zHhDwJrOr6lqniawvBaWVijM0"
    b"TMNwT0Han+ENFmuW1GCe+vIYrkO1tDFGSZZD0HHQ12RbMJRW5jnw/oCqml32pXNpqkUufKQ5RmB5O8dK2fihp2tX2s+FtJ8U/Ei0"
    b"16yuFEOnorLI9ocfdkx0B6DNWvD3wy8SXCG78SatLoF2CTbw39oQLhQeMVi+PfgxrOg6I3j5r7TkKTIMRqySM+7ggVvFTMZcp6pL"
    b"+zt4aT4f3M1zK+l+KrTZNCEn2OyE8FAOTmpdX0n49+HtFtPDV3HH4ttZbUXC3uCl5bRAdiOhHqKs23xbttI8MaMfjb4BnsLBYxFZ"
    b"6nZMZJZjjhmIOQOhrkU+K+p6Dql7rPw3+KE2q/boZIWtdTjJ8i3IxtyeM89q0laK1MlHmlocR/wtfSNW06/0vxRdahNMEZIpZH3t"
    b"vXjGTXJxyi+tYzo1r5cyjCMxBLZ71iz+HtSFxNMthI/myNJuRSRljk4/OqcV/daZqD2VzvTYNxU/KRXnScpyO1WjGxIumOkD3B4u"
    b"45cS7V4610ul3sWr3ken+ItTMG1QqNEuAw7BhWJo9/cJqCvNIPs7yr5isfvoTzmvRvGQ8K+IhpHhrwrpi2zTTIkt4CNzH/CrUVch"
    b"staz4U0K88JX2q+D7WNbrRlE0qs3Cgclhj1ri/ht8WtY+HvxKsvifodliXyhFJEAUSX1wfevU/HnwG8R/DOwsb3QvFA1rTdZAhux"
    b"bfMYiw6SAfw+9eL/ABFvNa8FXNr4Ku7GOGK0eO+glQYZlzkD/dzXbGmkjGUuh0PxF8R61418V33ibVrd4rrUpTcCNwSE3dACe1cX"
    b"4gtEs7P99dJNKRlo1P3PrXoXxG8Q+NfEtn4c1TU9F0rTkkhUQtYsALhf7zj1rzPXdPuptRnSVf3sy/Pg1xVV79zog7I3/hbH4ust"
    b"QtPHng2KO5fRp1kMWcSAr1x3xXvP7Svxi1T4veGvByeIvDlvpl1BI7ssZPmTjGNz55B9BXmf7Kuk69afE/T44tsNo2SRc8QyMP4W"
    b"zxXS/tWfEbVvEnxGtbLWNAstLfRgRHJa42zp0BGOoreMly2RnrzHnvijxPfX8Gj6HeBmstPb9wrJyM9c4/SvQ/g54R0/xh4lmsG1"
    b"SfTLWOITRp5hG9gOQxrV+AXhHwp491abxX40t0/s+18t7ZQNsbMp5ViegPWvqT9qS2+Efwf+FMni3Q9Cs9N17ULIQaU1uAFmlkXG"
    b"Md8DmnGk273IqOx8l6f400zX/Gk1347Nra6H4MupPI8rDtdSrwquOrZIxXpOvzfEL4+zeH/D95q0egeGtQulitdLjQ+WoHR5CO2O"
    b"1ePfAn4T6Lq2uW+qeLPEdqhnU3D2srHMrnnbj616r8JPiLBoXx9g022t7iXToZJLf7HKMxI3QFK062IaW59CaNpPxP8Agpp8Hgzw"
    b"l4w0DX9KYbDo08IiWRv9lz0z615n41v9Us/BXivUNLaysdX1m9jtbvRLFxNJDHn5wO+PU16P8SPFHwajs7yXxH4rtF1GUlIrDefP"
    b"Rjn7m3sP0r4o0L4nv8J/ibL4p0zT7i7c+YojvVYhkPAJJ6/WtHJJEbs6r4+eH9E8Eat4TvPsCxnULQNcRBspKigcD0rx19U8Man4"
    b"gmS10N4bbcDFCWyYz65qx8TfFvjPxT4lTXPEYjjg1EmS1hRtyxJ/dX0+lZOmQCKVrj7I0aSqVyR1b61xYmXu6HVTO90Dx1rfhrU2"
    b"/sG2+yXAXbEA5ZSe3y9Kn0jxTp4sdR0LXNDE+pahIZpbnHzRsx52j3ritB02W6ne1bUWimTLiUtyAOwJpi3us3OqldFikubqBseY"
    b"ELNnNcsJOaNGrM9U8c+IdMvfD9kNL8FR6BDZARz3gl+acgdSvqa4m00628Q3CXGkf6kEJcPIduz3B71butL1rUbc6p8Qbe+vINoW"
    b"KBX2kEdCAODWdcatBa6dBp8FlJb2QJcGRNrn2z3rZ2W4kzV8V+EE8KatAmoXkWrkRJNGYpMoVPRc+tdh4cv9DOmDUb34c3qPAwZ3"
    b"nf8AdFP9n1rzW11xTcKszrIqMCA/OR6A13t149stVkis/FcVymlww7beG0PKEDg/7VVSUdwlK+47xGLdtVnvvCuoSWuhagUFxbpI"
    b"UVHbg5U9R717OnwG8QfCtNL8bXWmRa94evIka5tpgZFjVxkuPTAryDQfh74h8d263vgGwl1KCRzF5ROPK5+Usexr3nw58Tfir4Xv"
    b"7L4VftCy3un+GIrYI0MVkGleEjA+f+ICqjFTkKVrE3ivxD4G8KfDfUNY8G6utzJcsIl06UFHQN02Z4IrL+BNtc/E2e3s/iToMt14"
    b"UBbfJDASAQP4ivINdC3wr0T40eI4PBnw5vkl8KaGyXLOsOy62g/dOecGvob4a/D268EDUdG8O6nc6FpsWwyJcQB/NOPmNdCjJtLo"
    b"Yt21Oq+G2mW3ww0efTPCt5LqnhdgZ7SIhmltv9kFuStbekmPxZJHrtpqUccSFgWA53dwa43V9G8G+E9Mute1L4oapaRMTsLOI4Vc"
    b"9gvp7V4/4I+P/g74c+MTpcnmXeianc7Zp3kzGjMf9YB2z1rWVWFN2ZPI5K59cQ+HWYbo7+VQPmDnk5rg/COh+JfEHjXWl8c6hPBf"
    b"aVOP7Ne1OxXtz0YH17EV6Vo/ibwzrFvHNoer2d3AyBlMEgYbT0NWzPpvni5Lx+ao2hsc49K05uZXRk/MsxxNGqozlyowWPU0+qv9"
    b"pWmf9aT9FNNOqQZwscre4Q0rNiLlFVP7RXGVtZjn/ZoN7ck/Lp8mPUmlysC3RVMXOpP92xVf95qUvqh6LCp/OiwFlulJkVVddWPS"
    b"aAD6VH5OpfxXyD0wKpAXCrEcKaZgnkCqxtbpuuoMM+gpBp/9+9lb2ziqQmi6gx1I/Ogug5LqMe9VDYQD7zyH6tR9l09T86gn/aal"
    b"YdrFlrmBf+WyfnTDqFsp5lU/SoGXTEOSsIx75pBeaZEcK0Q+gppCZN/adt0Vy30FH9ornCxSMPYVCmoWI+6en+zTn1SBfuq5HXha"
    b"mw9iUX0n8NpIactzeMOLM/i1Qf2rnkQTH2C0q6hdE5FjIfqcUONlcTldkxk1FjhYI192agpqbHmaFB7DNM8/UW+7aKuf7zUOdWbo"
    b"sK/U5pFMVoNQY83qgey002ErH572VvpTdmqMf+PiFR3wM0ptrkk+ZqmB7ACnsSL/AGXD0M8xH+9TW0yyJw7ykehemeREP9Zqzkf7"
    b"wqJk00DMl9I3vupq4bkx0/T1PMQIH95qR00yMH5bce2Qar50kjnzZB6kHijdpqnEdgze/l9aW7GT/bNOQYEkQ+i5pp1G0DfK7n6J"
    b"SJMn/LHTHH/AAKf596fuafj0JIFUtAaXUQ6mhOFguGJ6fJSNeXYx5WnTH/eOKkMuqlRthiX6tSAas33pYlB9OaV7Da7Efnak3K2H"
    b"X1emMNVY8Rwp9TU6w3xHz3mD7LxTTYzHAa8kPc44qkyWiMW+pvw11En0FNazlxltWIA64AFTHTY25eaVvq1OXTLIHJiLfVjTuFim"
    b"be3AHmao+B6tTWTR1/1ly8h/3jWgbCyAA+zJj6Uq28KHKQoPoKW4mmZ+/Rl+7bvIfoTTxcWy48rSifqtaAUL0UD8KGpWKRSE1yf9"
    b"VpiD64FKr6qR8sUKY96uZpmDTQmViurHpcQr+GaY1pev/rNS6ei8Vd/Ck25zSGUv7OcZLXsrZ9OKQaZESGkllc+7VeIxSUAUvsFl"
    b"/wA8M/U9aX7HbDGy3QY9qssnPFNpgRrGidI0H0WlLN/dH5ClIpKQGB5gIOaBKMmqoJPFLuwK6DnLBkzSGXHpUIOe9B56mgCTzD69"
    b"6XzCe+KjyKTtmgCXzcDk00vnoajODTwBg0DsxrPupN23tUmzOM00RBuO4o0uFxBJ7U/dQIQM+1LsOSBT06Ba+wzeaUH0pfKORxSl"
    b"NvOMUtR2uN5FOAzxilx0zSqQO9A+UULtGKOacORmlqWGwMcDpQpNOIJAx3oXA6mn1EgJ55pelBCnjIpRj2pMbHKc9KNxBpFZR/8A"
    b"ro3L6j86d9AQOzspAYqT0I7Vz0ukw6ZcPqs88k5JyzN1H0FdENrc5H51HdQRy25DsPb61LdikcE/jm31DxXbaTbW18kPXeUIEp9K"
    b"6Dxh4e0fxtpUmkXepzQRvhZRbSFXb/ZyOgrhPiN8QtCaxOnQQXYuosxNd20PEJ927Vb+Duq+GrfSZLPTNRub+7LE3NxKGYM/X75r"
    b"Nu40jwdL34h/DPxqfh74I8C2uoWs8xlkv7uLBZSeF3Y5xz+deh6b450m+8Ur4E8V3o0a7WP95axf6lsjpk8YrvPiXq2nzaJFqKgJ"
    b"dW8hw8Ay649T2rxfUPA2m/GIXXifUTcwx2EJt1vIAUeVx0I7nHrWTRd7bHiPx9+BWh2HjVtA0W5Ml5qm68sZNyhFBP3SfX0rzXV/"
    b"gr468M6HFrniyzMVnHcKvB3SzjPQAdR9K9zvfhz4TvY7fQrTV9Uv9Xgmys0pcsG7HJ6Y9K7u9sfil4VtLS71U6dr8elQFYYZY9qi"
    b"P+Lr1bHesnSS1Rspt7nx/wCO/HV3ot3F4f8Ahj4p1S20c2+L6NJGWNpT95Ch9q8+jnu4wbvTrGeeGLPmiOMtj1PHavof4w3ngXXB"
    b"Dqx8EnR/EF/b7YNOtBlT83+tfHel+DGu6P8ACi+vNO1XQLaZdStfliviAhYg5yT0Fc8o3lZs1V9zyDwZ4F8WfFi3uZdIuLG2t9O/"
    b"eP50gUnFb/hzxX8QPg1LePe+E4Z9NulMDzSpuQDpvQ460/xprnhrw7q8lx4UurcRaxIft9tbkiK3HP3fXmrHw++I9prA1DwF488Q"
    b"3UmmTDbZSeUJFiyMZNaKMVohXlJ2ex51cs/iKaS606aFmSTzHDNljk9K7C98OeK/E/h9YP8AhXM2nWqJlb2KLPmMO5bsD6Vy58H+"
    b"MPDXju40/wAMaat7IF82D5eJ0zw6+h9q9c0H4+6hHpFr4Ke5v7KS2uANStb8gxOw6qOOPrWfs0ncvnsrI4DxB4nX/hHIvD2v6DLp"
    b"2oWAA820Yosxx1kA65rsfhB9k8Q3Wi/2VI1v4gsJVuII7iT91cAfw8/zq58Xkg8TarZeKr7w39l0BGRb+Sy/eb+ONuOprmX07Q47"
    b"i58aQ3l9/wAIjpoX7E8KlLmOTsD0JGew7VcYy5tCJyvE/Qa58KSfFXRbN9e0W00/WrRFAWORWjQDrtPU185ftE6Vf+Eb/wD4QyLT"
    b"H8SW2pW7SeVIuDasoxkOB+VJL8bzoPhPwj8SrwX8dzbBoWtIWIW8iI44/rXU/EP41av4q+DVz4r0f4XXNjeShV+3TAOkaE/ng967"
    b"E1Y5Xc8j0HQtL1H4MNPZ6ZF4omXzIporq8xJp+BycHpj0r5glE3h+8a2Fp50UjEq6j3/AKV2elS2dzqepWmuPqNpq2rHzLeDTXdY"
    b"pAfvFk7ivc5PCnw98d6No/w98PaNdwXNoEmv9SnhMRGByOe1c005aG9N2R8xQaj4s0+5Oq6dK72ka43sPkXPseK1PhXZ+GdU+JEM"
    b"nj+A6hZXqMsoY5YE9G+or1fxroPhL4PXsdjaTr4i0Bn2XsGAZVY/3SeK8v8AiR4N0d9Jh+J/g25SK0E6xtZxT5mhUnkHFZezSRTl"
    b"dmH480TSNO8Uatp2izhNOgumW2I6+X2B96k0PUdDurq00nUQ1pauNslyj/OhHTHpU3iW98LXPhqzfRdJuI7kn/SLqeTJZvQD096p"
    b"eF/hv4u8a6fda54c0WfULTS8m6MQyYxjk4rDld7o06Hu/gy41rw74X13QB4kRLW4haa0llIaSRByAMnjNeF/Gfx1N4/v9I1fV9Kj"
    b"tdSsbL7LMykYmRT8v411mqt4B1rwPb6V4cttSPi1nWFZS5Kb+hGO30q18S/hF4c0j4axXFzqLx+LtOhWa6t1bKBD6+5rtTdjmktd"
    b"DyOxv7vU44W+1uFtvuI7khB7Cnrd3cmpK1xIr2wyXlHUCtb4OeHNB8Wa61hr+q/2daRQNK8pOOgyR9awr8QR3l1bWO4QJM6xnuyZ"
    b"4J+tc1RXZ0Q2Ot0fxpdb/sehXJls4TuXcMMDnnBHas/xreL4l1V9V1HUpTO8IjwRkRheij2rT0nw7ommfCx/FdrqoTXFuvJ+yggE"
    b"oT941hQb7ofZZoQ7zfKDnHJrNLlZbSaPSvBnii78K+BbdYbqZtLuJyL2BBgEjphuxNVtU+JXjn4i69pNj4ggvdc8NaDclrGylIIh"
    b"H+9XA6rPq2mq3h/7aywKFkeBSChPr9a9c/Z/1vwppmvrbfES3uY9H1SDyN8Z25c9GBraNWT0Ri49ztPAa6DafE6y1zxx4eSwsrkL"
    b"HHZucbB/C2emK6n436V4Rt7+88Y+Ansl020kSOYxyAOzn723HPSvHvip4wnh1W+8NNaPeW1kWXTrlidyRH7pLDrx61xvhe71TWrz"
    b"T9K1LVLK10w3AE00rbdg9SP4qr2ii9SOS+x6l4m+Inwkbw+9z4Z0t21m1WN4p5lyTLn58k81xHjn4sQ/EXT7Tw83h6FZEZWmvlUK"
    b"8nqv0FR/Few0iw8YW+m6THbvHdIkS3FtxFcn+8o7fWta+sbb4PeGJNLutCh1rWtaXfAMq72oxkMQPrSlLmNIxitzhvH+leGNKu9K"
    b"sfDl7JeLJBvmeQndG393BrR0ay8ReLdFl0nRPDs+pT2AD+Zbr/qUPdsdRXAXmoT3N611dGVpW4YkYx/hXbeCvHOv+CrS7u/CniOb"
    b"Sr29gMMjRrnzE7qc8VjKS2ZStfQyYLTV/t/9mW9obm8JKlEGTkda7+TwfefDTSIvEdxqbWNxqwMf7sh3Bxkoy/w8d68z0V7u4upJ"
    b"YdSltLkbm81Hw7MTng0T3erRoX1L7ZPL5v8ArJXZ8g9+aw5lF2Rdmzv7/wAaz+IfCtv4WtppEt9OuGnjuChMzueoZh0X2rI0mSXV"
    b"LqCy8Vp5lsjHBVucen0r1v4W/FO/+Gvh1vDGhfDLQfGtzffvHkuRmW2B59ORVDw74dX4m/EW6s9dsLDwnPdfvVWVtlrB6gE459q3"
    b"cOZE3sdZ8KPgp4c+IGrS6Jeix0a0eETRTAj96o6qGzwa+gdV/Zk+H/hzwtajw5pdt4mtLk+Vc73BltyB1RhXzlc/DLTfEniP+x/C"
    b"3xFtbHX7WdbOK1Scqkw6eZGwOD719F2H2/8AZ8+GLWPjLxnaX+oSXaBpI5Q/2fP8RAOc+tbU4RijCpJnLfs16DYeAfGGq+AVubg6"
    b"X4jeRbNX4nSVc5H61c8TeMfC1ppeo2nxE1u71xNNvJbGxWSNXv41B6L3IX1Ndd4j8AaJqPh+D4meGPiVDNr0LLd20/k5gLEdgOR+"
    b"FfN3i7SZru/1zx14z1axutXdTHbSWJ2rK56vtzxz1rWcVGN4ii23Y9g+B1nqVhqmreJvh/r3nx6mmxbCMiK6jZegZewr3Gf4j/FL"
    b"Q/D1yviPwMNScRl5JHvERlx655NfmzYaj4s0a4mk0291KO7b5lNlKUcZ6nIrsPEnxl8deI/D2n6T4g1fU5Lyw+Xzndkkdeyv68d6"
    b"5Y4twVjZ00z2746fG7Tvjz4Tt/BuleGbvQdRs3Ms0ssymKTb2XHWvNvgP4GXUr1fG73aXa6DdpG8E7hoXbOCrKe1eeaD4oTUNdsv"
    b"7RV4LGFtk6KdzOp689a9P8Vx6HoOo2h8J2V3a6HqcaJE6goJps8FvbNcrn7efMaRSij9CfAPjf4RS7NP0q+0TSb0bRNYtMsRDEdF"
    b"zwR9K9DW80hTvjaJwejINwP41+fHh7XhP470T4YfHLwJptyNTEaaVqtsfLnjzyu5gRn6195+HtMj8O6NbaTZ6Y2y1QRrubcxA7k9"
    b"69fDv3bHDVVmazalaRnCBsHsI6F1RGOFjlbP+zTDcXsmDHZqmP7xFKDqjdBAg9MV02Mhx1Nh8q2U5Pb5aPtd8+SthJ/wJqjddVbA"
    b"+0RD14oWC/wAbxQfYUWDV6Ehk1Qj5bRF/wB5qcv9rEfMLcfjUJtLgj572T8KVbEYw9xMwP8AtVLVylpoSGPUyebiADuMdKjaC7Jw"
    b"9/GB7ClOm2p/56Z9d5oGm2gOSjMfdqYxpt0x8+p4/EU0w2I5k1Bj9GqwtlZr0t1/Hmni3thyII8/7tAFEjSgebuQ/wDAjSZ0gE/J"
    b"JJ+BNX9kIIxEn/fNPUjsB+VNCtczjNp2Rs093Pb5aUXMfSPSn/FMVoljng0cnq1FwsUkuJs5GmEZ+lPD6hkFbZEBHU1aOR3NLuOA"
    b"PSgTKYTVsAgwqD780oj1J/vXSL7CredwxQEBpXCxWFjdvw9+MD+6Kctgw+/dyN9KscJ+NGfSkxormwhb780p/GnfYbQdYy31apwM"
    b"9aXAFIZXFnZg5FqmaetvAPuwIPwqRmx2zTd/tTFcXaF6AflS7j60m7d2opWGJ82ckmlopCfaqAQ5FJSk5pKACiiigAooooARqbT6"
    b"QgGgBtFKRikoARqSnUjUAJRRRQA1qSnEZpuMUAIehqOpaay56AUARnpTakKkDJpm00Acfsh7XxP1pPKjbkXvH8qs+RPxm1jPcc05"
    b"YJuf9Ej/ADre5lylbyY1Uf6c34Ck2R/8/wBJ+Qq6IZ9237In1NKYLgDm0jpcwcpQMcZ/5fiMeop4gU4H9oAZ9qt+RcHpZofwpPs8"
    b"24N/ZopNspKxCtunP/EwGPUinGBR/wAxEfXFWvszsvzWSD2NBtZf+gep9wajnZVioYozhTqe7PYU028XX7Yc9KsNbyq3GnqOMUCG"
    b"Y5/0D9apMmxX8iNc/wCnnrTvLgUAC+Occ1OImAwLJetHkuTxYpn607sCs0UeP+Qgw/CkEcI/5iZz9KstbznG6wQ/8CpPsswBH9nR"
    b"+/NCbArlLf8Ai1F/wFGy0/6CMv5VbWGUf8wuPB/2qkS2lb/mGxfnRdgUljtCPl1CQmlaK3OCb5/pjpV77HcKcixiA9jSGCbodMUg"
    b"ehobCxT8m03YF5J0pwtrPP8Ax+SMD71bEbgjOnKnp3qRVl7QR4PbbS1AqC3sGODcyH8cU4xaYBzNJn2NXdl3nCQwADrletKIr/PE"
    b"duB/u0rlWKPkaYw/1s3HuRR9n0r+/P8A99GtFRqP8SQ7T3IoY3w6JAx9MUXAzvs+jnG6SZfqTzXPeLvGvhHwhbpJdm7maRgoWLJ/"
    b"GusnfVPLPlW8DHBwK+fvFTfHGHxsmlQ2mlT/AG12SzedMxxp3PucdKmUmFjA8VXeh6/8QoYB4rkt9EuV3PaW3Iyeu4ep4r1i38Pa"
    b"fpXh+0ufBjTyLZBmktU5E6genrWF4Z+Gel+HNPuL650i1i12Yt50ko+/k5+QHoan+Fkmq6NrevX+pS4soz/oqysQsHr+dQkzRRPO"
    b"Y/idcS+L72yv9Afw9b6iwjt7XUYy7NJznA966vw78S/h/oF03h/xvPJoV0pxCBbMltKp6Hd0FN162g8c6xq/iOyubCLxBpsZh0wS"
    b"SK23IzvAPWvP5PCfiHxpfDQ/jH4mjuL+1Ku0NvCscbLjKGpbs7Ae3+FvEPhXX9ZktdOt7C4skbcLiBAWcex69ag+Kfg/XdT0+WbR"
    b"I3uIokyIBHl+OwrxNvilYfC/xDF4F8Padbrc7kYaixGyMH+8Oma73QPj83ij4o6Z4Qi8XQzRQr+/MS/u5pPTI/lRzXFqfCHxDt/i"
    b"R4J8aXup3ukXmnXTMxQXi5KJn+EHpXKad4w8T+KNXNvdRwardXv3jOnygDgAY+7X6V/tZ/B2/wDid4bW00K2hOrTyKkd1s/1cWMl"
    b"mP6V8hSfsjeMPCHhXVtY0zxRaf2lYK3mwRnO/HOAR3rgrUJSd0zpp1Vsz5/17Q3t7thrYMSc7QvQsOwNUNEvNX8PTN4p0GCBljXy"
    b"WSddy4ByOO9S6sPE17LJo+r20yMucGbgg+oqLSZbzw2xuLmwa6tcbSj/AHQfU+lcqU6crM1bUjtfhxr/AIn8Y6pd32k6uJNfUHyY"
    b"R8skQ67UHcVm6h4T1jTNZuNV8cabNsmlzdI/yyGQ9z/jXSeFPhD8WvDemwfGzwVoly2nWj/apJ4cF1iJ5wO4rpfHHjL4afF25tfE"
    b"Ft4ye2vpIvJ1GzuYyMSAY3BR3znpXoct4GD3sX/hT8HfEvxG0HUNe8GeOrfRrSzcpbabfSCRWI/i2nn8aZ4b8A+Mvhh4uSP476F5"
    b"+ka8DDYXykizVjkBnXoM5rynwn4jk8J67c6Rca9Lp9jbTbYruIksBnjI7ivc/HHxi+IniP4d3nw/1zT18V6VPbCay1WNceQq9Gb0"
    b"xVppKxnKLuUNc8KeKfg3rsWm309rrfhq7bz7bcN7BDztjJ4xz2r3a+8Ua1Z/CtvFN34ct/8AhGZgIWSL5mi4xllr4Y1v4leOLtdG"
    b"0/Vb661DTrTZ5DbSCmOMKe/HavpP4faf4R8aRWFlL8Vby3a9QJ/Z4kKoTj7rA9D26UQqNspwSR4lrmvR6b8Z9P8AG3hu3g1Ww00o"
    b"zJGpKGMn5hj2r9AprbR9U8MQeJ/BlhZJrWv6fm382JWWM7M9favmD4qfA7TvAniC00820vh3RryI/wDExyZIgT3LDpmuO+HGp6dd"
    b"6b4m8I+OfHOtGaxLx6Jd2tywhliA+QAjp9K05epmrlDxT8DPEl54Y1HxDZ682q+IBPKbrT1B8uFdx3OT2PoK8guvh94s8O+Ez4lm"
    b"t2i0qRzG6lzhnB54r64+Bup3198N9V8Of8I7qUlzcTeX/aRQ7NhOBljyTXP/ABvstD8JT2PwPk1a41mfUYUuhAUG+KRv4amdLm1K"
    b"U7OzPluf4f3ureCpfHtvcOohfYkKoSrj1z0Fe8fsd/EDTvh7Y39h4m1b7BpviaMw+aE34fpgjsK6r9nDxh4a8J2Hi74BfFfTrXT5"
    b"mgmfTRcxjK71O0knpWV+xno3hXXrXXtFl0+O91WwvpoAhTeZIt5AKg8cDvRCkloEqmmh574nk8K/Bj4ly69aEXlpcSuYoY080oDz"
    b"5+P6VwnxU8aad4nubnWNCu9SkOooPOe4OPNHuvbHYV7R8R/h8nws+NltPqFjHq+iXo82IMQzWyk4Kyelcp+0T4EsfC2uaD8TfD2n"
    b"W0Gj3zDzbaPmNZB0yO2azaaHB31Z4N4V1OWISrHYhcqSrtxt7U6PabqSea6WSSTkoOMe9bfxI1lta8Rf8JFDYW2mwSWywm3tSAmR"
    b"1bArklvbeaJp7eAjZwz1zNu50J3RrWuvwzWn9kS2qxiOTJm7t7VKJr2ORJCIzHuBUZ5I9a55o2nkjhj3B5W4wOWPtV2+N9D5MYjl"
    b"ikXGY3GDUuLlsHNY7C103TNfmNjp6NFfPGXALfe9etfTGm/sleJrDw54V8YXOrRatpc7RsIInDfZiexx3zXgeo/DTXvCuj6L441F"
    b"0toNUmSKOPOHjU9WJ9K+j9PvPHHg7wmmr+FtRe70iyg+1XnmuTDK2MnZ2OAOtdVKnbVmNSfRHAftGeDfG/hG7ltDpVq8NzEpWSPm"
    b"Xb2xXinh2GO9EjTyW0L2q7mWc8MfQe9e9eIvjza/FzQLuW/8MapeeIhCyaXLYKNkCkfelHcCuH/Zb+BfiT4tfFAaTMqtbaVIJtT3"
    b"ghWGeQPeipR53oKE+VWZzun+CPHvje7tLzSvDF81tHIAkgQ7UweqntXe/GL4SeKvhnpul+Mkklt5ZYAtxNcS7mBI6AHpX6SeG/C3"
    b"hDwhq8Gg2mlsLS0g3Sbk2xoAP1r4R/aj+Lev/tMfEr/hRnwn02CTRrK7PzKuHuJ1ODubsorWNHlWopTXQ+Xl8ZalL4UuvB1vodnI"
    b"by4857zyy0685wCOgNSJ4F8ZTaINbsNGlktF/jXll+q9a9K+EfgfxR8MfjGY/FnhJ9V0vSb1bTWUhi84R/Qeo9K+of2yPEPwptPD"
    b"Gj3fwXisF12+kVD9kyvkrjLGaLtj3rOVBNA52R8o/Dbwdp3iHV7VJPDGsXjRQlpPske+Tf3+TqcVF4m1HW9Ov5tE1vw41nCjnbHd"
    b"W7RyYzwfyqf4ZfETx5+zz8ULPxNrF1Hd75Xu5Ys/LIkmN2B2+lfRv7SvxG8BfEDw/wCE/ifaGG7jv3ZbyxgRfPjUjufXNc7oKV+5"
    b"tTr9z5U0fXL/AEDV11HTZry3kwQRbsUZlPbJrofGviiPxLYw20Et9JLGQ5nncZAxypA6n3rc8G2dx8Vdd/4QrwvpdujXjFIZrgfv"
    b"Lde2416Z8NPhT4Tk8B+OvAXji5tLLxlosrtb/aeHdQMjyv7+cVlGlUTLc0z5/wDCcsGh6qTc6fc3155e+BI925D65HOK9h+H/h6b"
    b"x7omoLfC5a9u3Jk0820jtKo7o7dDXpXwr+FcltpnhX4tfDS507WNeMgtNT0O8XBERYBvlPcYzn3r6Bg+BnxAj+Ji+JhNZabo15GG"
    b"ks7XANvLjqPau2nTdtTCckfECeIviD8HfFVhcW1hfCysnIsbS+QmJ17qU71m/EbxlpPjfxA/iLV/CZ0nVJlDMkRKQr7qg9a+4fid"
    b"8H4tDjj8XePNWg1SysJg1uIosvGSeNw7j6V498TvCfhfxz420HxLLd6akDItpLawgRuin7rOvrRVhK1kxQmrnkHg7x1o+hSNrSaY"
    b"JHa3NuJYcMUYjgsDWfqnjKW5iGpeKY4p5lB+xSQwqNqns+Ote06t+xpoPhXxGNf8SfESOy8I38Rma9jkCpG5HCMeleW/EjwDHpFx"
    b"p6eF9QGqaVdhooJ1YOG5wG46fjXH7OXU6FJHmcNykWqw6zFZHAmWYr0DHOfyr628O67rf7Q2hR6X4c8NaRpd5oiI0NrczALIy/xJ"
    b"/vY6V5N4p+H1lpvw+0S18Q30Oi3FtdpFcTwgkyxyH7x+grr/AA/8Cdd+Ffi/SPEfhjxadZ0xZop2dJifOt2PUAemaKNKz2IqTSPd"
    b"/ih8Bl+Ivhjw34uv7yTR9Ts/LgmdW8vyHHGA/UDPevoz4Z6DeeG/BVlpmoXc9zPEgDSTSeYzeh3d6fZaHp+v+DpdF1Ii6s75AwKn"
    b"oGGfzFami6XHoelW+kW88ksVqgjRpDlsDpk161ONjklK5obsikLHsabRWpmO3e9Lk+tMxmlwaAHZoJGetIBTgue1Ax270NIHpce1"
    b"RjgmktRskDZoyaaoNO2n0pMEMyacGNIVK9RSqM1Qhcn1oyfWl2k0mKWgBuPel3e1G2nLHmloLW4it7U9W9qTy8UoXHrSuikI5zik"
    b"Wnbc9aUJSug6jSSOnenjPek2EkVJs+tJtARsM4pu0VN5YPWk8sUKSE0RgAUuM9Kk8taNoXpQ5IauR7TShOKfRS5mMjKe1GypKKOZ"
    b"gR7KTb9Kloo5gItvtRs9qkIHejj2o5gIVXNOaM4yP5U+kqrgR7D3NIVqRjSUNgR4FBX2p+BSMKEwIyppuDUpWk207gR4OKQjNS7f"
    b"ek2+1AEQHrS7fanhKXaaAISO2KjKN9as7KQpQBzijNPAANNSnA5rVkDhwRTky2Seec0ygEjpSWoE1KPXNMVs9aeDQAtLkjpSZFFS"
    b"MKKKKYgwPSjYOu0UU8dKAGbKChPHrT6KdwGqmOtKBj60tGeMUXAPxoJI70U09aQCs3PWo9/zcdaSTcRxSomD0pp2AkVjkZNShhjO"
    b"ajwKKlq47kjMAKi3+h+lOAzRtp2C40NjjFY3iXQZ9aawmtblIZLK4E2SvJA7Vt7c9KUIe4osmFzA8S6fpfiJorG6vxBfJ88QDDOf"
    b"celeV/ELxDB4CtJbnxbcxJpoJiZo8MWOMcDvXb/Ey3ttLsZNfhtrn7c8fkC5t1LPEp7getfIPjS1+K3jLwNrfh6Hw5eavHazu9pe"
    b"zIVcp1JIPVqyqPlRrCzOC8Rt8RvB/i+Dxr8Pjb3n2pmubeC5l3IFJ+VWGentXuX7P3j1vifDqWtePLaz/wCErjysqQjCxKvQKPSv"
    b"iOK88SeHxcT6jJexyWbbPsc07Z46jBr0D4JfEO/8PfEGy1CDw5eiXVP3ZtzJtE2fSuGGIbnZm7pdUe0fGaw8GprEVo06299ezAzt"
    b"PlUGe+48Z9q7TwX8HbP4Z3kHjDRtR06O1uYFkFxs8795jOfavHP2yvE97D4etPCereDv7Lv9TnS+gk8ze6oO2e1Yf7NnxV0jSbga"
    b"D8ZfFepjRVQLZW3JjDMcAsfTPetIy98i2h9jeH/El78aPB+oaTq3i5dJuWSSGOGxkxcMgyA57jNfI/w88LfGbwX4x1u3s9cuLnSo"
    b"b5ojHeOZTNGWwGXPXPrSftGeOPD/AIA+LHh/xX8I9VVbGa3Bv1tZSQ/IGCPUivsrwhYfDb4maHoHjqyjlidbVYzFFlNrYySR35rZ"
    b"ayM5NI8p+PPg34UyfDGAazoV5p2vbA9g8FqS8lyw4DsBwM+tfMFh8MvD+l6LFbfFzWpNI1PUJQlrbD5kkyeCwHQV+nesz+HP7Nit"
    b"b2Fb6BsKpZA5GOBk9q+Ef2sPC+k6FrGu69rVtNGb6MJoqOp2KMc7felUprcSqPZG/feKPGXwU8AXPgzQtLXV7Z7XFtcW0w+zxq46"
    b"kHrXxFqHh6bUdWku0ikhumlLsYo/vuTyFau407xR4p17T9N8PwX+oXcm9YvJl3LGF6dfp2r7J+Do+D3jL4bTeAWg0+z8QaPmSZJ1"
    b"Czgjrgnk1CV0Wnyu7PiLwn4POreItP8ACt1o979svmwqzRnDj69ya+lNd8E678JPBQ8LmG+8OnWFMUr3qh4JISPuhj90+1c58cNS"
    b"0GGyh1H4b6251/QmybXytrIQeWU9a7r4a/H7S/j18INU+HXxrv7K11aKNorAyHZPNKBhX+ahRUSnPm2PBPhfocXijxIvh231DbD4"
    b"blNxAZowYJZATgE9cVU1Xxl4hb4syfEHw14f062ayu1sr3T4VDI2w4aREH55rStvhtrHhnxPZeBY9QuYtc1AMYjbzDyZYz0Ut2OK"
    b"ji+F3xJ0H4m3+meH7dNO8R6VELn7POwk+0KR1HrmqVraCkmz7Xi+I3wf+N3w0bR49WtbnUootkunzAh94HI29gK+FPj74bPwd8S6"
    b"RqHhHxHbXlhcXBdtNjk3iEjGVb0Brc0jT9Q0DXZ/iFo1wZdYtZCdcs4vkMaj7+femePfFPw88f8AhS88QWPhmWC8MUhaeD503E8E"
    b"+nSq5tCLM+s/2b/2gfh98XbKz8DWumw6NqEUKGeLhUcKOSG4zXH/ABr+Bngfwr40vPiedbuH1jzVfTbWSUkSFTz83Ye1fPHwBtPA"
    b"GsSweGfFOq3FhcmPfb3tgGFwz9kGK+gbP4gXV5bz/DjxCsen6ZbN5UN9rkDfbSvTcpI5FUtiWmfKH7WWqHxR4w0vx7aaNe6XcS2n"
    b"2Wdm4EjL/ECOtWv2NfiLL4X8b3nhmK4itLnxApSHUX4Ns/c5ruv2lPDWiWln/ZUPie31O0srVrqKcON7Pj7u0c/hXg3hxrzw9HpO"
    b"tS6fEtpeSrGLwcFd3bPasW2maxV0fVXiTV08HeJ/FPgrVvDV94m+2wD/AInCSrJHC7Dhmf69q8a8YjVPEFrpvw/tfFFtfWdyfOkt"
    b"kkDNAy9MntXpnws0f4kalretQ/DvTU8RaS8Sm4S5lygnK8sfYdhXzh4q8IeKfCvxkuNBvEFjqckheeOym6Z/hB9s0TTlGwr8pyPi"
    b"/wAMeKdPy1zaSiyErIk+cjg9KdpggutPbT7a3DbBh2969U8XfBv4w/2Bd3c3hnVZtNEZkSUAlMY/1n/168Usxf6XDHFHcMu9ikjK"
    b"OWPeud03FG0JKR1vgvwrf+KdbSHTYZmksT5vmRruKEd8V2nwN+H99+0V8a/+EV1+/eCCTdDNdxx7RHs4BI9eKn+C3xR0P4RWWt6n"
    b"qEHmX2o2bwWqFcgsRgE+ldf+xV4su9H8UXvhlNKKa34huXuLa9b5dik5bGfauija1yamjPZ/iVrvw6/Z/wBA1/4T+O7KTxZq6weT"
    b"pVw8Y2xxsuAcngY45r5Mh8ZeObvwufCmlanq09owKPAkhZNp6IB2FfT37cXgLRZdU8Mx+Er9tW13XZVtrxHl3yRlR19l9q+c/Fml"
    b"6v8AA/WLeDSNTBvZVWaYY3mGX0Of5VpJ22ISTPVdH8YfCf4M/D43fhs3T+MdQsvLudOvLdlKOVwSCegFd7+xf8T9S+E9wbXU9Lj1"
    b"D/hLpTceeDm5hY8kAf3a+dPhjb698ZvjDplz43vUk+1SoZ7iVQieWD0AHFeufFbXNF+Bvxhmn+GOsW15DZ2ysm9d8CSH7wAPU/Sp"
    b"u9xcup6h+258bm0yyh0T4aeKdct/EN04+3WZQ42no2e3pivOv2KvFvhb4a6b4k8SeMdDH/CUM5ls5b0mPBPJOT6mvIrRfiJ8QPHF"
    b"38QZJHvfPm8ySZxiNcdAOwAr12++L10vw613QPGXgHw7qF2kLRQXYkCXcZYYVwP4se1XztkuNj1j4DfEyz8NWPj744eOUhvYfE+o"
    b"F7HTrQhnkuE4AQEZOeOa9C8I+F/hz8U7e98YeLtHtdJvddYecZI1hkgzyqx/3j6mvij4O+N/Efh240GZdJttT1C3cxWel3OQC7Hi"
    b"Rh04r2r/AIXnfX3iq88FfGbwpPaaxYkXunjQbUzlZAMrgL0WhtiufQlz+xH4B8Zaqut+Mb7zbYKIbKMx7G8r1b613MP7GHwctfDF"
    b"z4Yh0LCSodk4b95EcdVritP8A/GD4i+EtJ8deHPjNItzGFlGnSx7YyvaJ+4bt7V2vw0vfibq3iu40HxLHf8Ahie1j8xS0n2iG7XH"
    b"LK3b6UlT6iTszy34XeHtB+F2u6joejeAl1C40xmR9XdQjmI+nGCa9M1LwV8I/iudK8ayWUcGqWUmReJHtZyp5RyPy5rr9W8M+MtM"
    b"iuxoF5p+oQS7pLh7m3+Y8fdGORXglt4q03wN4kmi0b4q2fhfVb0+Y+kX1rvglbP8Ct6n0q1FIcpXPovSPBnw+TeNNs7S2kRvN/cE"
    b"JIrHuTXhv7RNl8TPAepaV4z074iXX9nGVUOlv125+8T3Wu7sPA/jOT7R8Utc8RCW+FoGS3tYvLh244+Tua8nk+FWofFLU7nWfHXx"
    b"Mvw+pbrZbRhkwr2UKPu0nvoSeg+P/iNa2GhaYbzWrLUEvIY3lRFEiISOFHbOa+WPi98IvFOiacfH3iLUFs7HV7sPZxIMzluq5x26"
    b"V6h8K/Alh8NfEXiTwX8SdWl/sLTSs2htOpC3Qxzlz0YHtWL4ubTPjLqKeGLbxJepHp7G7sZrgZt1kTkRe3piokuYqxzel6x4S8Y+"
    b"BLC1+Ln9qOLN1hNhDIyqy/wyNH3r6Y8P/CP4OaV4IW/8DxAw31kTbxFRIolx1OfuHNang3wfp3xc8F2MHjbw3pq/ZQIZ3iQRTKyj"
    b"GVI5wfek1r4FeF/CMmnT+DPEOpaUIGX7TbpclxLHnsp4zQopbhexP4Y/Z18E+I/hwNH8X2T30t6wneSQfvInB6DPau50j4O+CNDu"
    b"9PvdOsRHJYWzWvl9Y5EPqvY8Vp+DNc8NXVt/ZemeJU1GeDhlf5ZV9ivrXSlADkCuiMYohtsitbW2soFtrOERRoMKo6CpcGnBMU4L"
    b"mqJGbaNoqTy6UxUrodiIL6VII81LHHjNPUVLlYdiERGnCPFTYB7UoXHap5wsRBKPJFTYxSN1pczGRLHj2p2zAp1FLmYEZHOKFXNS"
    b"UU+YBNoxTDH6VKBmjbSTaAjROeRT9p9KdjHNJuxQ22Kw0qRzSAZpS2RikBxRqMXbTgBnrSA5oHBpAOAApaQHNGf9oUALRUZb3pNx"
    b"p2AlppIqPd70FqOVgPoqPdRvp8oElGfeoi9G+jlAkJ96NwqMNQWz3p8oDyc0lNz70ZPrRawDqMj1ptFABnNFFFABTSeadTWoANxp"
    b"QfWm0o70AKMdaWiigBKCOOKWkosA2k3e1Ocioy3vRYDms4pd1RbuKUOa3MiTdTg1RZo3GhoauTbvSpDIeOagU5GKA3vRYdyYSetK"
    b"JOf/AK9V9xpwalYCyXGRzSq3Azmq27NOB9DRYCxkUoJqAORn3pVkIHSiwE+72oLCofM+tBl9KEBNuo3CoRJ68U7dnpTsBITSdTTM"
    b"5pwxUgOwKUAZoo6UAKRikoooAcvSlpoODThQAvTpS0EZooAQwxyjZIisp6hhkV5Z8S/C/jg63Z6j4U1W1s9NU4vICuA4z2r1QHFV"
    b"9R0601e3NnfKWhf7wBxmpkuYuMuU/PH9rPwFo1r45s08GJJf63q8Znnto03LC47475rtfgJ+z7Yax4Qn1L4v6Ddw6sATaSCQxtGu"
    b"ONhHQ16x8XvD2q+EfFFp4p8NeH7CSAEQGeZd0qHgKFHU1oap8R9f8N2Sab4q8O3OpxXaeZHLp6bpRx/d7VyKglK50e10Pjn46fCj"
    b"U7DUtH1vQdT1nWZY7vD218xkKqDgKGPBz6V7J4U+GHwa8d+ErXVPFPgzUNO8SafBultI7VkLEd8Hgr61zfiL4vaZ4iW5itbTVNHt"
    b"9Mu1mVtUgIfcDyRj+Ve46B8Z/DPi/wAPrKtlc3b2Ua5mgQK7YHJU9+mcVpypMycnY8ntPCPgHxP5nhyX4e2EGqQybIYHbFyR2Zl7"
    b"evNd1D8F/ih8PdLXW9N8SLHIUzBpiHMYXsBjivNPD/xHsfh58S/FPiG209/Exv4Bci6u02SW2ByrfoOK7fwB+2d4O1rRPO+KGv2H"
    b"h6ZZsRwxozgR54GccdqErMlE+g3X7ROgSt4kg8L2uqI2Wl0z7Rh5c9CfTFGqfE+/+Oelal4R1z4BX7axoWfNiaVf3R65Rjya9f0z"
    b"4yfDW9tf7R03xLp01rIBJ56PliuOOnNMtfi18N7e8fW9D068nuLjIeW3tGBk+vHNaWvoO9j5a+HPwY8Wab4g1LXfFHwuuGsNQZWs"
    b"FjkG+yYdRt711Hxa+Do17SEuPBnw81HTfEdvgi6dPJ8zHUsQeQeleheMv2qra28Qjw/YeAvEUkUaF5r5bRt0JPA2KOvPFeQeOf2n"
    b"tU1fWIvDt3oviRjN8sMt5Ktqif7w+8eaTSiNu5ma14cbxR4UEd38BfENrrmkqFvtTsnWQTFRjA7lTXzv4803wodHbV5dSk0zxDp8"
    b"oEen3EflTsB9ecV9T+EfG/7RQ8TL4d8NaxZGwmUTTXUVuZorcEfdY+oHeuL+I37NNl438Zya94n8WXOtqzbL+7ghCeTKf4FA7epr"
    b"Ka5loXF2PmF/GmqeJ9c0i0sbg6fcWYz56THez4HO49K9H8O/Dz4seMtZi13RPFs+oPY/625tZ83SAdRnqwHpWd8VvhL4K8CW93Ya"
    b"RDOt9bOk9qZkKvdxk/MoHp15rp47P4TN8PbXWPh3qfivwl4xdFiVoS0dvLL3BJPSsYprc0m1Y8v8deGNd8L3ur6/BqVxf2bymK7m"
    b"M3lOZD97eueTmrPgb4iat4E8Catodp4KstX0jWgfMupUKtFnrtPSs3xLomtaPID470W/ufNlWW41ASt5UwI546E1cufFcVtoi+Dv"
    b"DgW58MzMHd2G2SM9duT2ptkx1PZP2Rv+EX1rSNajGnRweINHkF5YSKR5iL1wD36V9TeD/E3hj4oWTeO9f0CF9f0QPaXFrNCGZ0H8"
    b"eO+a/OTwrFqHh74g2GnWuq32iWmsTLbpeQPtAVvVumPrX23Omv8A7NGmj4k63q1rrVokSQZKYW5DDjIHU+9bwdyJxseVftCeD/BP"
    b"iWcatoUVpo1uZSZLqQFWDY+ZSDwBXxx491Wxs7hPD/hrUp7jRoTuKuPlMo/iX0FfbGneGIfjNrn/AAufVLbyfhzHI0l5bycDzQcs"
    b"dv8AdrzL9pn4ffDrUtJvfFfgSCxhtZTHDYLbcKSOpxTk7Chdnc/sU+BPHPij4cvdeG/FsOm2V1cML4eeFlcL1XnkHB61zXifwt4O"
    b"8L/tWwp4Y0S41+00u0Saa1mcu1xOT83zHk815X+zl42g+Gnjqxg8TX0x0S7YLcwpOyRhuzED9a+l/Bet+AdL+OXiz4kXuuafeR6f"
    b"YLLp0Ucg2suPljGOrZ/GoTKnG59PeHdasfGOhf8ACL6/YPos2s2xia1YDdBGRyATxwK/Lv8AaO8D+Ffhf8VfEfgvwpe/b7CxlXyJ"
    b"yd3zNywyOOtfZHjL43at8SPD7G88H3GmNMmP7UtpSjxg/wAOPp6V8xfHzwL4K0/wVout6BrD3ms3dyftSbyzBfV+4P1oq/CFJWdj"
    b"wi9Q3EEMRXczFVQDnB9q97+DOn2Wv+KNP0/XJ7rw5qunWDvp91nyiWHuexrzn4NeHv8AhI/i54U0Sewe8tX1KNriFfvNGDk4FfZH"
    b"7eum+Evhrq3g/wAZeGfDcMsHktZ3MH3QqgfKGb1NZ0dEVVR83al8YtUPj2PUNZ1e2N54TncWoI/4+ZBkbmPfNYHji/uvjL4lhmVS"
    b"PEmrOHlhU4hSMD+H3ryS7Nzq/iG619LZoYp7kzBOqoCeAD6V618ODYWPiJPEuo3HkJYW7XAYN8xI7Adz7VTdyLNbH1Z+y/ZfBL4K"
    b"/B7WPGvxdvLCTXtPlkii06dg0rY+4EHvXii+APi1+1946vPGugeDYtH0Nj9nhmWPZDDHngnHUkV5hd6rH8VPH1q1xmz068ulV1nf"
    b"JUZ+ZzjjJFfr98JItB0T4aWXhD4WaIHtorVVNwU2xO+Pvk9+a1h7+hLbR8w+E/gH8S7/AMIQ/A/Wv7C0iwyG/tK3i/0m5C9fm7D1"
    b"rwPxJ8OF1f462Xw+8Bka8PD90I9QvmGPlGAV9GAFdb8evjZ8Qta8V30EviqTw1baXcNpCS6eSVnk3YfJ6gY716L8L3+CXgW1j1jw"
    b"bpni7xBr1xEr6kLGzeZWYjk7yOuc5+tXy2J57n0xp3wO+GUfw8vFh0Sw1OUWpcyIoSbeq8hXHK8j9a8/+Gv7OvhnxNolj8SPCEF7"
    b"4W8XwSsVubgmdPlJAV1bsec1J8MPi54C0vTru28X+GPFel3NxdmWGO5sZt5i7Z2jFdanxW+E2nrIltc+NrGzdi7406UxDPU9KdiW"
    b"yTwxc/EfQviQnhzUPDMN7pr2hnuL2yTZD52e46CvYy+sNAZFs4bdgOGIyR+NcB4P+J3w11YMfB/xHsJSpw1vft5LZ9y+K19U+JQs"
    b"0cy6VPPBEN7XNkpmiC9zuHBq9EI4L4h/Cjx5f3dx4s8HfF7WdC1AIWMEe02zt6FD1zXz/rfwn1rXJ11X456beXWoWC4ttVsLfdv5"
    b"O1iF+6a+mtD+KfhD4k3xig1i3t9MtX2rHOwilnkHUbTziqHjb+3B4hbxNpfiswWUUQhXRQQYZ8dGJ9aiWpQeFdL8baR4I8NQwa9N"
    b"fL56C7Schmjs+2R1JxVfxh4Z8e+Gtam8W+BdP0TUrOeRXWxvSUcsO6MP5Viafd+Of7ZtfFnk217DEpN7p9oxCRL/AHVPc4r1ZNdT"
    b"xhZxGDQLiGzXkGb5TGaFZAcx8U9Z0J/hx9q+JWlW2nPdwqpQRCTZKBwFxzXmelaPpvizTfD8dl4VtrbzpFLRxHBkQH75I6Ejmuk+"
    b"LPjHTfh8YNU1G1n8WwglZLG2ZZCvHAZe2PWuH+GXxLFv4gu/Ffi/wLq2kWd/KG0Wytk37E7gjue9QwubnxxtdT+F1kmvw6nq1roV"
    b"3KtvIlm5BiduFY+3rXTfDOL4hQQ2WtQ6QdbtnUDzr6X5zGehX1+tdZqHi3RfHuhXdre+F72+haJh9muYfL7cHnjNcH8CvFc+lR3e"
    b"n674nu9Gjt7h447TUQDEsX8OyTpx6VLTuB2nhrT9Svda1jVYvDQ0y9tL8EoSA00Z7gjrXsVvloEZs5ZQSD1FeYeDde1TxB4hurnS"
    b"PE+m6xp9nOUb7KwcsPqK9KsdQt79WEWQ8Zw6MMMprRMC2BxQBRwMfNTsZGad+oBwKd1ppGKUHvQxD6KTIHUik3ios2MdS5NMLA9K"
    b"QOWOadhD6Kbk+tALZ69KB2HUUUVIBRRRQAq06mjpmjJoAUmmHpS0UAMopfpRg1YBnFIXx3rmvC3xL8BeNdT1PRfCnivTtT1DRpfI"
    b"v7W3nDSW7+jLVjxJ428H+D4zL4q8R2GmKqGUm4mC4QdT9KNOob7G35mOmaaWJOa8c1/9sP8AZj8NQCbVfjDoaFlZkjjZ5HYA84VV"
    b"z3rz22/4KQfsy3+vx6HZa1rkiySCP7X/AGYywgnvknOMc5xQnG4mn1PqMtQHxXBaX8dPgxrTbdK+J2g3TbQxjS6G8A9Pl69xXY2+"
    b"o2F3CbmynFxGF3/u+SRjPHrVpoVmWmY5zTt5qpZX9lqNql5YzrNDJna6njip/wAMUDQ8McUbjTO3SnLzQApbFJvo2E80CMmkMC2a"
    b"WPJJo8s09Fx1p9BdRdtLtNO5pQM1DYxu2lC07bS4FK4DdtG31p1FK4DCBTGp5phxVANooJAppb3p9AHhqAwPeoS4FRtLjoaEgLBe"
    b"mPLjmq5m4qOWQnODgVQE3m4703zx3qtvx700y802hJmLkgc/pTskUuw9qURnFaGYbj2o3GnBMc0u0ZoGhoJPWnD+tKV44pBQPzFx"
    b"Rg5pw68U7B6k0hWbEA9aXjsaDxSAg96YxQcU/HGaZRnjGaEA6igkCkDVNgFqUdBUXbOaerjgUXAfRmozIc8cUeYcCgCXd7UF+2ah"
    b"8xs8UM+GyODSAshhjrSM3pUAkJHBo3nHNAE24daVWx3qDcQMd6VX9etAFncaC/qai384/rTWfFAE2+guar+YfT9acr5oAZe2VheI"
    b"GvLOKZo/mQuM7T6j3r5n8Y+OviMPi/eeG/B3huzu7eFkDTTuVby/4lT86+mZleSMohwT3NZtr4U0aO8fUbi2WW8k+9MfvH8amUb6"
    b"lJnmNx8MLG4sX1fWtOs47VYi11bSIChc8lvU9TXj3/CG+GrDx9pGmeDvFR0+C/DsYFXYvlr6Z46mvr3VdLgv9LuNPeMOs6FcNyM1"
    b"8m6l+zV4/uPifF8QpLm1NjYA21pYox+aLdnPsazaNDprDwb4P0CTVz4s0WKUTCQ/a2kXy5VI4Bx+tfL3jPwl4emuLm2hEDWU8btc"
    b"fZVVhFk4C7vwFfRvxPh1a58O3+iXixWBmBQoh3NbJj5mb19c15R8JvhLOJbQeJomn0qKQuhgBVbtP77AfeqL6ibNf4MeG9Q+Hvgv"
    b"GjeE9L8Vo6mRHiAa4U9htPcV6t4S/aChEKWfizTY/B62/wArvqMaxuP9wY5rufBMfwbtra8uPCVrLay6cdlzscoU45xnj8RWxZ+C"
    b"fhP8UI21SbSLPW4YwQst04kw3QqB1/GquJGS3hWx+ImmPrOheK5GtJiXa9i2kSnqACORk1wnibwv8PbDSrrUdZ8ORXut6Zbs4lul"
    b"yshGepPSu6v/AIXWHhyaK08EahN4bVG8xYUYSW7e2zsK4XxH4rbVv7U8I/EHw6dLkmjMEGrxRbrObPAYn+Ci1xmZ8ENP8U+INL/4"
    b"Wromp6bo1jeRvb3GnBP9HjjQ4359eM151e6/4xi17xXa/DueLU7a8uPNe5iTMCMPvHPatpH07wn8N7/wBbamDLdN9mmu7Sf92Vfg"
    b"tjsK6DQ/hb4j+HvgiTTfAviCwtNPNuJbuSchzIuOWDE8Egms9hniHxGv/F/ibSbVNH8I2euajcIY3upUZjGw6hSOK8L+NFlpOi+F"
    b"9Fu7PVL3T/EkFwkd/pbufLXHWQD1r7R+FOheN9C0jULHwhp2n6npd5I8h1G4nx5W48kDqOa8Y8X/ALL3iP4ieJ73WNV8UWtzY2Ux"
    b"CyKA29+4yOcDpzUSi2rjjq9Ty7VPidqPjTwBpuhatHE8lkyiGKNARLxyzN3J7ivMdTtNNS8jtpdQMKyn5oxwU+tdpqngDWrbxRqK"
    b"eHIZLuLRZQpNquVGOpxXMeJbRdUF5qUFksF+Meakh+c474rkkp7o7IRiSDxO76UND1UefBC262n2DOR0JNei/DPxwPjFqCfDT4l6"
    b"9dXemW6CPT4fMIAP07kV5d4P+HXjPx7Dcy6Rp0+oQ6eN1wIR80YxnOKzNF0Dxj4W+ImnSaQn2O/gl+02jTfKkm3nBJ/lWlBzUtSK"
    b"vKj6G8Zv4k+BHh/xT8IvDmt3X9j6tbYhtryEh50f73l59PUV518LvHmkaR4X1Hwp4z8FXOqyiFksZF4ELkYDN34r0v4oftIeC/iZ"
    b"oekzeLdAntfHPh2RY5pTF+4mQddp7g184634nTV7vUtX0y+lgubu5LwwqM7U/l+FdNSZjGPUxNc0HXoNLk1x7VmsFmMfnqflBJ4H"
    b"1r3D9k/4Z6b441m8vrzVW0/+ylW4MjLvidRyQwrwlfEWo3Oi3Hh7UZbny3l81Yz8qBs8krXYfC/xT4h069n0LwvrE1jJqMXkTFMb"
    b"ZFPBBzWalZ2ZTV9j6j+MniC38Ttp/wAOvg34mHmyFpb65sxuR9uRsB7nPavm7V/AVzovhjXdU8SeI2ttd0ybbJp0p+eU54OO3HNd"
    b"n8PYL7w94iEfh3W1h1yzfMMLDKs59ce9Ynx1i17Q/DF7r3jOGJ9Rv9QWS7lx++cseoHZBWjd0T8Lucd8AdR1r/hbnhmfw9q0FnqR"
    b"vdsdxMMqhPVT9a+iv2+PFUlxe6J4Jn1GSa5aIz6wGIK7wPkMeO2a+LpNcs/OW90WOWyeJw6urYYMB1BFS3XivxBrV59v1PUr3VZ4"
    b"4iitO5lYL6Z9BWd2tC/iPUvh54V1j4oXemeDtI0u2WO1ffLeIh8zYT/H6iuv/aG8M+AfDupeHPBfw3eW812H93q0cIOxnPGAPrXq"
    b"Hg3xz4D+Av7Omn+MtLurO48Sa7AYPJGDKzt091A9a5X9iPRNN+Jnxru9f8ZySX2q2qHULSJxv847uh9hWkY6GcpcrMrwP+yx49g1"
    b"fTtV8aaXd+HdNuNrJPONsZOejH+HNfo94o+JHhj4LfBGMXurw216tk0Flbwn5rmcptTZjrzivE/2vv2odS8DeDNT8FeLfClrB/bM"
    b"Rt9NkSdWcHHDOnVQOMGvkvS7jw/rXgjw9rsnim98X+O49Qt2WwR3mWygU8kJnAxWsUokydz6X/ZQ/Y4k8ViP4p/Gy7ubi6vLmS+t"
    b"9MkkATLMSGZT1OK+r/EuoaV8OCg0LSreBggEcVsioCvpgd6+M/FP7Rvxe+LGoW/w3+FngbUbbUdNWOZ57KU28sir1Uq4GB9Ks+A7"
    b"v9q2L4nxa/448DXl0lupikjuG3xIuBgkDrih3vcz5bH3dpHiG81jRLfVJdJk8yVciOdRlfxxVmQ3N3CI7rZCh6qqAg+xrye5+L3x"
    b"E0mONZtC0q9jIH7v54SnsMjmudu/2oNVi1T7BqvgO50qyjwZtQiY3Cp9FHP+FWr2FY9g8Q/C/wCG3iCw/s7W/COlSw3GVZzCEdie"
    b"vzDBFfOb/DLxl4V+IM3w38EfGLUdB0UILqx024xJazr1aLeeRivcPDHjLwF4/sU1LTPGsV75J3NG8oiZD3BU8ioPiF4e8DeJYbJ0"
    b"MElxE5WN0l+ZCeOCKGM8X/4WB+z/AKX4qn0L4s+EtM0bV7aQRQ6hFMzx30g7oy8Kc+tdT8ZLLSj8PF1Lwt8PtXE1ztFrOszEFDzv"
    b"xnnjpVDx78O/h8vgfWvDmueHLe31y4i861uWjyZypyCpP3azfhto/wAUdB8IWOvv4lvte0ZFAk0aRfMa3C/xRt3x6U1sBsfBDT/F"
    b"9ppDWYlkist+42upDypC3c7jWj40/aNg0vxXH8JdL0M/aZkBmvYD5sMXqpK/xV1lh4o0LxxabdO1KG9ggH+lkrskh9VcdQRXNNef"
    b"DH4dtf8Aib4c+GB4hnG9ry2Dh383uQx/lUsDz6Pxbp3hfxZb6R4g8I/Z4NZuljbVi37nk8bgeQa9n8Rax8OdW1PSPCEMyyXcUiG2"
    b"ls2y0XuwH8NfJ2peN/E/xiXVdUn0CxaNGkEcEdx5b2m3P3l7kV6H+zj49+FPh57CxsUSfxRcAre3M7HIcfwFm4A9qhaMD6i8bact"
    b"h4UlWysln1LbthCnZvfsa8h0j4P+JL+KeLxUIbuxuiJWsHXO1+pAcdBXpOoeLHvHtrN40+330gjtFdwEHvXUWNnqeiRxrc6h9pcq"
    b"fMDDgE9h7VYHPfCrwH4N8FNdr4T0J9I84j7RBzsLeoru75po4Xks1jWdudxWobZZYLYzzkAsC/4Vzeu+NTaXh0zTLQXl95Rk8ndj"
    b"j0z707WQk7mtDpytepqdxc3ZkC8xq2IgfpWrDqtrNcfZ1L5C5JxwPxrlfCPj6DxRos0t5Yf2NdQhkkgncblYcZ964fUdY8Ufb1ln"
    b"8QjSNEhDG6d15Y9iD6Uikj2uG4iuE8yFw69MipN2K5jwbLatpa3Nlqw1GKYAiVBwa3jJMcFICVHrxRoxPQsMcjimqGPSole4Y8oB"
    b"+NKwuezAA072Jtcl54yacAB3HPpUSxynhnOKDaqxyZWGevNFx2Jdw65AojkjcZWRD24Ncp488c+Dvh1p0eoeLdaWxhnfyo3kOAWP"
    b"AFaXhm1tTpEd7CzSR3f75GY5JVuRSsrDNouAcbh+dGc8Ag/jUAtIC2Ru/OpDbxr9zIz70bATBSBRioREAMb2/OlKZ/jYD60rAS9s"
    b"UVFsIHDkUhjkwSJTSsBNkdM00k5qECXPEgoLSIw3uMH0WnYCUuqcuQB6nsK+Ev2rP+ChF/4IvZvCXwbtI5NT0+5MV/dXcJYJg8BF"
    b"7g+tfSv7TnjnQfBHwf16XWPEo0i61Czlt7CVR+8acr8qqPU1+Les6xqt3fzapql0J5WbLTSj5m98+tKXka0qfONttf8AHln41vfi"
    b"Jba3q+j6rq07XF3dWsz2zTl85AC9ufwpPEPi7xnfXklxd63rN+ZIjEXurx5CATknBPWsu88QTWcQkBd2k6LIcscd8dhXO3niZ7tZ"
    b"odpjL/eIqIu+5coqDsh2qa9d2rC4uby4klDZLAiRlHuSKSLxtHFN9thYs7KFdZF4IFc9dXEEgbzJ2U9uc5NVYdNF2CH1HaMHCqmS"
    b"fToaVkS3zKx6R4X+JepeGPEdl4p8P3iWWpWrb4zGAEJHQOMHK+1fXfwC/wCCit14K1K4tfiIz3+kzQAKkC7nt58nc2Ryy89O1fnl"
    b"Pa3emsrhnP8AcJB5otbuZIWFtuEhYsSp5Bq9loQopn7rfAn45eF7/SdF06z1y3vIdca4urZg3zgbskMvRW5+77V9BWN/BqUK3Fs4"
    b"eNujDoa/B39nb4u3vhLxNpel3jXDRS3Sj7V5nEDt8vfsc81+2vwUUwfDfRbSSd55YLZRNKd2GduTgkAnGcVUJ3VmQ1ZncBBTtp9a"
    b"RpUQjdTftMWOSB+NU2CJVXjNOCjNQ/aoQPvCgXcJ/iFK4E2BRUP2uA/xinfaIcffFAEwGBzS1EJk7MOacJU6bhUtAPopvmL60b19"
    b"aLAOoPSmmRB/EKCykZBosAhGaYymn7h9KQsPWqAiKk0wqQamZsHpScHnFAFaRGxkHFQOGUgGrzKD0pjRDOcVakKxRwx7ZqJlcmr/"
    b"AJKjPHWmSQg8r1ougaKLK2KbgjrVvyj3B4oMZP8ADVcyEkYwHtQWApN2BTGYGrFcd5nbFG/JqKgttFArol80c+1G73qvHin55zQM"
    b"m30ocnqagyAOuKVSOT+FAIk8znBNO3VXLAHk0CQetAMsbuaN2QKgVwc89KduHagVyfccAmjdUIfjGaUMTxSHcnLZwRQGqLPA7Uqk"
    b"5wDSsPcWSRUXczgD3NZV/wCMPDWkKTqWs20AA3fM/avkP9sr9pjV/hz4kj8IaDqIBMImlMJyRnjb9a+VT8YPij46uCgeSMXB2B5T"
    b"gKp6VwYjFypaJHdQwntdz9DfHP7WngTwmk/2VUv2j6BJAua8p0H9vyyvNaktL7T7VLd2xGQ3Kj3rx7Q/2WbjxjpC6n4i8YSRyzL+"
    b"8CtkbiOOKzdQ/YuurK4SbSfFiSKDnaQfm+tckMbJ7noLLND9HfBfi7T/ABt4ft/EGmFfInHGDnmt2vOfgHpFv4d+G2l+HvNRrmzi"
    b"xMF/veteiZIPWvWpT54njV6TpT5RwOKXJpoOaUda0MR+TSUuCegowaGAlOU4NJg5xTkXnrzSAfuCn60oOTSbC2KcqEHmgCRQQMZO"
    b"KzfEFnqdzYONHSJrvgxiU4XPvWmO1OU7TmoaGnY5S68JR61os9j4psLWW5vLdoJ5I1HKsMEA151YeALn4Z+G5TH4oUafp6lka6Qb"
    b"lUdEBr3BuRXE/FTwbo3jTwld6brdpNcwKPMMULlS+O3FS4DufMnijxivxb8S23hrwlYNChAF68Mgjh2Z6sw7n3r0XwH8JfG2meOT"
    b"ezXCaP4fjtBDbrZznYXPViOma8Qg+Efimy+INn4N0N3stJ8QL9re3tZSssUa8HLdele0aFHr/hnxUnh3w5q+oahpOixYvLOdssgx"
    b"wd3fFSlYvoLfRXGp+J/EOhaRfahqWr6ERKpa4IDZHAA6c16l4WtNc8deBTZeLvD9tYXEkJjltpgGJPbn196wPBf/AAjcWs6z8QfC"
    b"9i1xPqUmb2NnG/evBGPatbTvit4a1m+m0+z+0QahCG/cgZPA5z6UwsfNPxl/Z91vwVoOp6r4Y8WG0inmJksQoeMHqFU9Qa+UfAfx"
    b"h1Pwv4kntvGkGoy2pY20yS3bhQc4zt9K+v8Axbe3ekeJL/W/itqurXWl3V2x05LVWMUcYHV0HfPrXkvj3wVF8UdC1B/CXgeUaNvx"
    b"FfzFUmlc8YxUNAeoeB9a0T4aaTdePjd3c+gXCiRog5EIyPuoPQ1u+B/A3hLWfDXiLxl4V8Rz3ml66HvZrMXwAtsjJUYOV+lfLlrp"
    b"3jDUfD9z8KIdWv8ATdR0bAv4Lm4DW0MRHRVPUkVzlp8GvjN4OWS98LyS3+nTxma9Syu2UCLuWHQnHarWwXsfTHw+8YfDzwJpWrS/"
    b"DzSba6Ro3F82oSBNp5BYFvvd/rXyfP4DvvHl/wCJfGVrrKWbRzu8UE3y+co7Adq1Xay8W+JNE0DwVousW814wg1E6jAyq0mcAxjo"
    b"frXsdz+yh4rilj0/T9avBLIQbiPyP9Wvcn/CsZJt2RpGdkfP3wg+JPjb4Z6xqF54VMP+moba8glXcGH97HbFZ/xt8PeOrW2tPFuq"
    b"XsMtjcs0tusRw9u7ct07V6P4p+AHjG68c6voPgzUUs5bGBR57JtSYY5GOuTXkb6L4y1XVLj4X6lcTQarbOYTDcuTGeeCpNTytEtu"
    b"bILvV9b+KXh7StGOiWtsLKQE3tsp82ZgMZkPYVxt9DdeCfE39m3Zhe4RlKlOVY/Wu/8ADvifxh8Fb2+8DXFjDa3Uqhmd4g5Knoy5"
    b"/hrd+Mnw3t7/AOE2m/E60MTagbtfOKddp7Y7c1mk5M3WiseWeIdTn1zxDGLnTzBcTxqixKOXx3GKiZL/AMFa8seraVcwtgM0MmUc"
    b"qe4Pas3SdQvT4t0q/upsXVpcR+XuGMAHgH2r9EvG/wCzpN4v/Zy1bxrqGlWl5r8toLuC4jYM8cQXOAR/KtlBGbnY+cfgZ4e1HXPF"
    b"9l8QtL06SLQ0bypVmlyI5OwJ9DXR/tu+DLXT/Atz4w1OZk1l5oIbe035XymPJA7/AFrhf2VfBuufF671nwDZ/E6bw01hH9tt7bcB"
    b"HcsvUHPoRWd+0r428Rah4Xb4f+LYpJ9X068EZ1B0I89UOBsPpVrQhtyZ81C5aVDHHwVJB+gr6e/Zf+Gfhw/C/wAXfFvxWomi0yCV"
    b"IIGXO98cYr52g06FE3+Xyw7Cvozwv+0h4B0D9l7WPgjDoF2/ifUUaMXyoPJwT3PY0k7sqV4o5L9nLwJffHv4s6L4JvDK9krNPcAK"
    b"WWKMtnaB0HBr6v8AHOmQ/sr+PtP1T4R6HFcXouxpWnxN87XLn7wYf3c12v8AwTo+Cdv8MfAF/wDG3xZDHD9qt98LyjBjiRcs2T2O"
    b"K8X8I65q3xW/amT4ixGe80Ea1LNp9iuXCqpxvUe/rWiRjd3PpLw9+xKfjNct8Tv2jNYmv9c1N/NNjDlIbdTysajsBTPgx8CvAGj/"
    b"ALSmtzeA/DsWn6L4RtxYzEqD5tywzn8K988V/EP4iaT4cvte0v4dO8en27Ts11OIhtUZzivOP2XtF+Imq+GNS+I009jYzeMb99Ra"
    b"KVSxVc4GPbir3Hc9M+J3wmXxLbw634Ku4NA8VWbh4NVjiG7GRlWHRhgd667wjL4hi0uH/hJmjfVFQJPNGAPMI4z+NQNo3jKZD5vi"
    b"e1Un/nlBXC/Eubx/4C0aTxFbeM45YIiA0bWu4sSelNJLUV7nqF55DuGu1jZAP+WiA1zWq6BpN/qMF3a2FvEnSRvLADj+VUNP8E6/"
    b"4jtbLWta8YXISeBJVggj2rhhnmrt98MreS3x/b+rMycqBLhQfpT3J2PPviD8BPA/iLULS8sNLg0ebzMTSxOYknHo201ma3Yf8IDp"
    b"LeH4tPim2IfIuJGO1cdCJf8AGvVZPhvpepaUbWbVdRbzU2nMvIaqHhv4b6MulyaHf3d5MsbkyRTNvDj3zS5R3Od+HE3gfxLpNtcv"
    b"qj6hq6KY57fUG3k+oT2rmfEGtX/wj8c2TR6zPYeCb0sLxJYSFsZu21v7protc+Bem2l68HhnxNeaIbz54WjUMIZR0KnqK858Q+DP"
    b"i1YaZqGl/FzVpfFOmO3+hXMKAeWF6GVe9S1YZqeKrHwL8Q9Qlm8D67d6Vf36sp1DS3Gyc46yL0NeP3vhLx38OI47KeHUJ9OWRvte"
    b"o6ZlpJgT0dexPrXsnwn0X4U2dufE/hicRanajZqmnK5KxY/jVewNdfpvi7Xte1i703w74RiutInGJNWWUYDD+DYe9JoDw3w3+zlp"
    b"/iq0j17w34uOkWd0wuZbFpv3rEdTIo5ye4rurT4I+EvF2mnwsq2ewvtnlsIzG/H8QYc5rU16fwkdYTwtfeD7/TdSONmtWvygZ7HB"
    b"rH+IPjf4o/CS2ii8PaDaavpAhZpL+AbZolx95x3pbDsYWv8AwDt9B12KHRPGWq3727pEkf8AaB8xE6fLzwRXuvhfwnB4DlW8m8Xa"
    b"5qiyRDbY3cvnNux/D6V86eCf2l/hydGNxdaHdjURIZBcCBpGkmPJ5HQV13hH41694rs5/ELeAfEEvztDDKsGEYdm56Cl1Eeu2vjn"
    b"WvEGpzaKvh65thkgSySBQBVb/hEpvDN3falBfz67NfKC1rnLR/7rentXOeHtdh8Q6emiC31KLW0XzBNJCyRRt2Ut3rt7fXPGFhp6"
    b"Wn9i2X9qSYV2ibCso/iBp3A46T4OX95qUd/aeJLmGK7/AHxtZ2KvbP1wDn5hXrUfh671nS4dN8TxWNzHCq4KKDnFZc2lTeKdMt5b"
    b"25Fpf2j/ADFG6A9jXVafHaaZaJaQMSFA5Jzk9+tNagTadp1hpMH2bT7SK3jznbGuAT9Kt5BHWqZu1HOTTheoBhlbPsKrlsTvoXEx"
    b"S5OeT1qmtyx+4rUG4uO0Z+uKTWpS0RfV1CkEUgb8ay3vnhZVldIyxwu6otX1O/0/T3u7ZYpHQjKkdqVrCTufPX7Y+jweMfEPwz8D"
    b"ykkalrqu69iic819MWdtHZWUFhAoEdvGsagegGK+Xfihqo8QftUfDDRZZVkFla3GoEKeFOO9fS8epecMwyRtjrg5wabGaI+XilyO"
    b"9UBePnDAUovDjkCkkBdyKXIqib0jnZ+tH20g4Mf61XKBe3A0FuMVSW9DcbSDSi6P8QI+tHKK5apCfWq5uk7mmtdxcfOPyoSGfBX/"
    b"AAVG8UtDe+B/DMUjHbBdX7qDxyVAJHtg/nX5v+ItcMtyFhBwq5J7Zr9hf2xfgR4f+J/gnWPG9xcMNV0LSWWwUD70gztTr/ET+GK/"
    b"HjXvD+p6Xd3FlqFlNbXCHlHU8H29aynNRdmduHi3HQxmvJJNxdjg/ezWRewtcMYY5MnocGty18P6teMY1gdQOxHX3rL1GyvNJuWE"
    b"ilXHQY61n7WLdhTpyWrRlCy+9vBJA6tSwEoAsKYIPJB5oe4mdjv/ACqHzPJbd+mau63MFubLtLeWh3sB5fHI6CsdGjt8rEFBBPIq"
    b"aK7kk3KrYyOc1C0cbqVHXvTs2JOxueBZrey8ZaNq17cEQW15HLIoGejDnHcV+837P3xYf4heFYd1/bX6QRoqXNtEUU8fdx7V+Alp"
    b"ZzXHl2ltu8yaaOKPa2GDswUEH6kV/QD+z94Ej+HngDRtNaV/N/s23WZNoCiUKNzDHrRGLuTO3Q9RQnOTk/WnZU84FRmZDyTmk8+M"
    b"etbaEakwK91FGExjav5VGs0bY6j8KUyLxyfyp6C1JAI+8an8KUJEzf6pfyqLzCcbQaerMD0pNIauTiOMdYx+VBjgzkxjIqEvMepF"
    b"NDThugxUWKsTmOMcLwKQxIQcGmZkPUCk/enPOPpTsDH+Sv8AeNKyRjgs351GFkx80hAoMSc5Zieo5osIVo4TyS/500wwg53uB9aT"
    b"YgHf86PLQHqfzpWAHWHGPMYfjUbJb5+eWTj3qXC5zxR8vtQrgV8W6n5HkNK4QjgzHPap/l9BQxGKdgKZiYgFQ4z71E8cwOAzirrM"
    b"MdahJJJIpqNxXKTw3RH/AB8EfhTPs932uqukEnmmrwOhNNITMUjtmk2j1qv9vgz1NJ9tiJXBPvWiJLBGKSoDdx/wg01p8470xWLN"
    b"A57VVFwFPOaPta+poGixIe39Kj5xnrTTOGHNJ5w6ZoEDbs0mWpfMUmmGUCgNSRSc807fVf7R/wBMyecUn2hiT+4IoAshiOc09WJ5"
    b"3d6qGduvlkU03L43CM0AaQfBpS+VYqOcHA98VnrJO44UA1YglcMoY/NuHSk1oJaM/IT9oqee9+NXiDUtWfzZVuXjQH+AAngCuPsN"
    b"euoLiJYZ3CqwO3Ndp+0XZ32ofHvxdZW1ozyJqTosaDJIHfFcBb6Tf2+oolxavEVPzB1xXi4lpPU9/CRqNJxWh9ffC34mG+8PR2Nx"
    b"Mv2iMYHPJrrl8Q6hdP5cUvGe54rwX4eQmx077WCpJ6c807xj8V7nR7d9Ms3a2LAh59p+XPoa82SvLQ+ippqGp9g/DPxFq2g63bXN"
    b"1ewm3c7JIi24YNfSEk0U6pPb/wCrcZU+or8mPhxrPxHvLy5mtNdvriCRCYTL/E3Yc1+k3wUXWrf4V+H49fnmnv2g3StKfmGT0/Cv"
    b"ZwM21ZnzubU0nzJHfq3PNPDAVRLzMMY208CfAy+a9NnhmihDfdFPwBwRWeokPWRvwqUBjxvNCQFsoG9KTaAcADNQEYAAkJH1pCq4"
    b"A3sPxpNAXFIAGaXIPQ1TCIeGZvzpwjjJwrHH1pAWhIg+8R+dPRlGSSBVVbePdk5/OpdkIH3Rye9Kw0iczRdPMGabJLbrGzuVKgde"
    b"vFRhYgQcAUMqHgKMelJaaA1c8d0rR4td+IGp+OI3ubWawT7LBB5XWEHkr6ZrmvDUug+Ifi/rtpqUt9p87bXhZJNqSE9Q3rX0PF5M"
    b"Lh0hjU/7KAZribD4baf/AMJPqniXVIoJXu2U2+1MNGB1OfWpcb6jWg/Sfhd4O0uS6mtLGdZLslpXjlKh2PU4Fcvp/wAKPDfw2m1D"
    b"WNGhu5JbyQu7O5dgT2HtXrgIhjVAMBRgVEdko/eqGB7EU0ug3I4U6HpQ08edpUVzLcjdmYZxnsPSuEb4Oajp8d5BpDxrDdSeckKt"
    b"hITnPAr3J1tXOTCpGMAY6UFoEG1I0X2xTUQ5tD5Osv2bdes/G114othBeHV3H257hsZIGPxr3CHwvbaTpf8AY02iWtvG0eySaJAE"
    b"cYr0DdF90hc+gFR3E0JG2Qoy45B5H5VXKrk8x5le/DXwz4stLbRrC0s4jZjMV3AgWWFx3B71haDqWs/Cvxhd2PxW8UrdWN9GsWl6"
    b"nLFtj4P+rkPZumDXqi2OmtLnTbhbSTOTs4BPvWT448Ijxv4bu/Duv29nqFtcRkfOAGU44IPYj1qZRURpnFX+j/Dq/wDEE3ii9v4l"
    b"uljxGVx5cnoDivhL9rDwzBpvxD0n4iWGoJFe6nfi0mtYfkMagcODXtfhrxlb/CXxZL4U+KklxbwaMSdN1BT51q8X8PmY6OAa6f43"
    b"aL4E/aO+G+oX/g+OCbWbW1e4s7pIwjKyDOfXkDpWctS0z45+NvhHSLbQ7HxnJ4he68Q27R5jmkBDwgglcelUPF3xGm1fw5plpp3h"
    b"GfR9LkeJbkTAmCd+Msp7V3HhX4Nad8S/hVceLdS8+O/tIHtly2VR04OR6ZFQ+AtZHxD+Es3wuuPDTanqmg3jKjRQnDAfdJPUVm4W"
    b"Lc76Hjn7QPw8PhXxFo/iC2lj+yavZxSoI12hWGMjj2r7VsvirY6F+znZeDfDvilLrVtY0xobWFXDMhK9D6V8jfGbxjqsvg+L4c+M"
    b"dJNtrPh9iyPgYCdsH6V0nwd1LwD43+H2n+D7JHtPGtrIJEmXrMoOdufehMm1zxGyufEXgbxV5OjahPY6sZvIdoB829jyPzr1r9oK"
    b"38f3HgDSb34g+HFsGt5A9pdmPElwrLyT7VjftK6ZqnhnxVo0k/hObQby0iUtM6n/AEmQHIkJ6V6X8bPjTN8aP2ZrS71zSJbe60hE"
    b"hhnWLdHIRgZ39qHctJI+SZWk+xK8Dglh19Kq+HdOutT1/T9Lhy015dxREeoLDNV7C7kUKjMRjsau2V3Pp+sWupaZNtvLaRZY+P4g"
    b"eDQlYTdz9TPjf8ULrVPAvg79kP4WXLReJNe0mGLUJYl+SxssANkjozGtf9jr4ZXGheMZvD1zosCReAP9Bk1JBzcyEZ2++PWqf7Df"
    b"wU1eDTbj9oP4k3gvdb1K1/cPL1jiVeMe1e1fAvWNH0H4b+JfiLql1HDHdajd308rnapjQnH8q36GbMD9rTxp4l1SfSvgv4FSWfV/"
    b"EMqSXjxvlobIN8+fQEV734U0600bwzpmk2UKQw2drHCsagDbhRkV84/srxy+N9Q8U/HLxcCL/XLuSLTRKceVZg4UKD0B6/jX0fp8"
    b"1tHbgPOBntmqWxLNYJu53gVn61o2la5bLaarAs0SuJNp5BI6VN5tscZkOOgwaidrFACZD+JNCYmi3CYIo1jV1VUXaq9sCphcQ4+Z"
    b"ge1ZqXlgMhVLn1xT21K3OB9kY++00uo+gxrmO0uWhBPlzNuTP8qg1KOVXXUrONzcRfeUfxr3FSXc5vYxEtkRtOUcL900R6zOgEFx"
    b"YMjjgvjg+4obsCXUydU1BLqK31GAORG4JUjlT6GuiHkajaYlhV4pV5DDOawrq11EyPeaTHEzOP3kDDiT6ehqbw1rb6jFJbMBDNbv"
    b"se3PVKm40tDyv4nfAGDVHl1rwBLJ4f1yJGlae1X5bpFGfLdehzXi3gnxF8X/AIX6LLrjWsWq+Hr+6YXBUkS2MoODmP0NfaVw11G3"
    b"mZIyMEDiuG17QPslncXekaclxuO+7tCBiZf76j1FDBHl3h7wvefE7xevjDxFr9zcafaQI1jY248naxH8f96u/wDHfhTSfEPht9C1"
    b"WP8AsuykTy5ZvNJHl9warp4GN60Gr6Vq00DuAAI28vj0I9q0/EHw7uNZ8K3WlXeuyLG65lYyAsR3FS0xtngvw+8EfDfwh41u/Cfw"
    b"l16zuLyWAySPcp9phJU9AOx969X03xf4utN2m69pCQwI2xbO0g2ed/tKR0FZ3gX4H+HdF8cWHxB8K30cUUVkbSe3RCBMf72fWvbj"
    b"NcKQBYwuR0dk5z9aEtRGHP4h8N22jxyXOi3qIUHmQvFgrx0Jrzu28SaHeHVNd1LT7yyj0wE2sxZjFgDPWvZL+xj1Sza3uk4lXDEd"
    b"qwPEngC38Q+D7rwbJP5FjdRGJ2jADhT6H1ptXA4H4R+OdV8Yak3iDUtBvLC2lJitsDdDdoON4avYgGcAxWQHPBJ5rgvhn8JD8MLa"
    b"HTtL8S319p8S4WC8ff5fpsPYe1egkSMx3THB/SnCLQmIguP+eCD608i6PWWNDimBCvG8mjZnrWhI4RTY3NOo9wKTYScNdMAfSgRj"
    b"uTQI0IJGaEhvUbPYWNyE+0HzCjblOehqz5VnIpV1V1xgqT1qv5CDBKmpUReARweKGgWh8vWeixa3+21dTWZBi0bQznnIRmr6Z0uy"
    b"tNKtfIjXdkl2Yjkk181fs/Spr/7Tvxc12MZismisYyeq4HIr6dYkDHaoRQnn256oKQSWrH/Vk89RRgZ6UY46fpVkCMbYtny3NMPk"
    b"5+WKQfjUqjd36VIBgYoArDy8fKkgFOBfOYxL/wAC6VP7UuT60AV5BOe61HsuT91k/EVbpy0mhpni/wC01P4ls/h6stlF5unfaV/t"
    b"ExjlY8HaT7Z6mvgv4jeBYPEVtHqd1boZYn3bhgBlHI571+qGs6Zba5plzot5Cs1teRtDNE3RlI6fnivz3+Itouj6pe+H1i2fYZpI"
    b"fLI4GCQBXkZi3TtJHt5VFTbizxLw74a8P2KwaBc+GjLeXsU0/wDaP/PFRyEArzHxp4Nh1CGW7S0KPCCrnbhcDoa+iZ47nTtMsLi1"
    b"sjPcvM8DlE3eXCw+ZvYCvLo7+O91fV9IKebBK5jSPPGc4rxo4qakfVVMBTqUGranydreyzmkjwFU5XPr9KxfnZQ3kuq9ASCN1fTG"
    b"pfCgS3E1tp2mxSXjHMk0o3Jbqfu/j1/KuR8SfBAxhnku9Unfr+6gJVT7Y6V79HEpxtI+Rq4Oaeh4mZTHyo9qcl2isSfvGur1T4Y3"
    b"WnLulfUY1/haS3YD+RrBm8NzW7yN54ZtpAG0g/qK6I1VI4nh5J6nq37J3wo1D46/HDwt4Es5Xgja9F/dzhCRFBBhznHTJwK/fJoV"
    b"tbeC3G790ix9OuBivgz/AIJW/sseJ/hbp9/8cPGqGCfxNpiWel2kifOkPmF2lJPTd8o6dBX34xkZyxbJ+taw11MZ6aIqow5/eMP+"
    b"A0plKdLgj6rVgOR15pCwJ+7V2ITIftTAD9+PxWl+1E/8tV/KpOM5wKTav90flQJgLo9pF/Kg3Ug/5ax04Kv90UhCE52j8qRQ03k/"
    b"8MsX40LeT9SYz9DSlIz/AAD8RSbIQOYVNMB/26XqQBTWvpPSmeTF/CmPxzSG2iPUULRi3JPtz9lFN+3St0XnsKiNvCOQp496Ps8X"
    b"UD9abEicXz4/1J496UXjE/6o4qAW8YGMH86BAgXGW/OkVYn+3tgfuf1pBf5O3yWzVdrVBwGb86QQooxufH1oSuEmWWvm3cREYqFr"
    b"45+6fzqMQoeGd/bmg2yE/fajYNGPN9HtwQ2fpSLqEGPvN+VQm1IOBKxFRNbybvvsfyo3E9C22oQdtx/CmG+A+6jH9KgFs/UyEH2r"
    b"RsNMS4iZ3Z2IbGc+wqtkG5zIFvnIjWpEEAy21RVTvzE3I7CnARrgYJ79KuxnfUss1u3oPpRi3PRqgBXp5PNLgcDyqCrkuy1/iI/G"
    b"hUthwCPzqErGTgxA+9NCRZ/1VJjTJ3W2B6/rTcW3+TUeyPtGRS+UoGdh/OgTsK3kDoaYFiJJ8wU1kQnHl03y0zjyTx3xTE2SgQ5P"
    b"7wD8aRng/wCe+TTNiZz5GSaGCAZFsM/SkITfCRgTVEXjA/15qQlCM/Z/0oCof+WX6UwIzPH/AM9GI9qdHMp4Bbj2qRBIf9XEF+op"
    b"2QPlbaGNO+hLR8IftbeFPD/hj46WPiO1URT+IbBmmwMBZFOC31Nec6X4djv7+Z9RtlFuFJV35LGvfv26/DUP2jwn4suUBt43ltZ3"
    b"B5XPK9P88V8+WWt69tit7OSKS0I2rI4yQPrXz+YQfNofaZJUhKjyvckXVtMsJRZWtuqrGcEA1uQ654M1GNbfVdJgY92YDGa8z1jU"
    b"47S/mZ9pYk9OhNZ1vqKT5Mj9fWvOd0j1JVYwVmeyv458HeE3R3kKW6fMvkxZyfQe9fZ37P8A8Rm+Ivw9tdcjt5Ut4W8iB5FwZEHf"
    b"8K/Mi91nxUGSyt9Gt5LRiFjkkcAnPGa/VD4MeFU8F/DDw5ojw4m+wxzzLj+Nxk9PrXr5fF7s8DNqsZQ5Udh5jy42kn2qZWlVANp9"
    b"qf5j5/dxBPrxmmyS3OPmYV7Fro+bY3zLg/dBx9KPOuQfusfwpBNcdmoaW5Iz26daEhIVp7rqI2OfSk8y767D+VND3AB2uB9aQtdY"
    b"/wBaR+NMLkn+mN/CaVReHpxUX7/AzKc/WhVm4zKfzoFzFkLfscBwPrQUvQcidQfpVV946yt+dL8x/wCWjY+tTy3HzWLH/Ew/5+kI"
    b"9xTcaj2vIx+FQhB3kf8AOlMQU5MjY+tNRFzkhjvm634H0FKkN6o/5CHb04qCTyo2G6RiD3zXH+Jfi58NPB062/iHxZZ2ssjbRG0w"
    b"LZ+gNFrBe53pSVQN17kn1FRtjGDeHjkYrlND+IXgXxOAdF8RWFyT0CXCk/lXSokDqGVgw9Qc09BN2Awxsdxv5QPah7a2xua9mPc8"
    b"1MkEXXGakEEZIO0YNNLQad2Z3/EsB5vpQf8AepD/AGUw/wCPt3/M1oNY2hO54Iz3yRToltlfEUUQ+gFIGc+9pBKzRRQvGjceYRg1"
    b"h6xpEsMFzaaxqTyWE67YnEmxwecjNeiSRqWAlCgY6mvMfi3dJ4e0C81+/eXUI7KNns7OGPJeYj5V/PFZzRaPH7/TvCGq+Gdf8C+O"
    b"NEuoN4b7PcLbGZ2A5Egb8uK8n/Zw8ZJ4R8San4Wv7yO1SSY22nXN5hfMgycfKf4q+n/CfiPWrP4eadr/AI10pptQuot09vbw72RS"
    b"eFx14Fc/4++C3wn+MvhG8j0qyfSdbK+bZXYjMUsUw5Bx6ZrOwzkvgd4esvh98VPGHwe1yyS5tfEqHWtNmkT924f/AFiqOn5VV+B3"
    b"geHQ/wBpr4o6HpFvFGnkwTJAFwoyv8IHTNeUa58cLj4cfFv4a6H4wgvLTxN4enez1Ge4jxDcWbDaGVuhGRmvYPgV4yg8Uftk/EDU"
    b"dHlim0y40y2QSRtkFgo79zQld2JPNf24/wBn3UPGnhy8+IWmabZ6VL4Vgla8iI/eXifX0FfEfwh8MeOLa0/4Wr4fsS+neGblZ7qR"
    b"WwQqkEj34r9lf2jPA1n44+GWv6Z9olt53sZWWRH28hSefUcV8C/8E9/CHijxd4d8WeE9Ph0650GS7e21Nbg5dRkglQe1KVOzKizT"
    b"/az+Lngv9o/4IeHb/wAG2MM2q6Q/2i8AH7yBAg3hj3FfEt1458Ty+EV8FJq7/wBg7xKtkFwpPY5/pX0t+2X+zjqf7O2t/avAupXa"
    b"eFvEEZ85YSdqN3RvY818kDJIjP8ADwOe1S1Y1tcoyI0Mqknqa9C+D/w61X4lfEDRvDOjIGu7+4QKCMjaDzn8K4jUIUUxkZ5FfYH/"
    b"AATS8InXvjkmuTrmLRLYyA+jHvTXvCasj9H9R0d/g/8ABm7iWCe+h07SWiljhGWQ7OSAO2a+V/8AhPtD+NPwa8K/AP4Z600mta9d"
    b"41fyc/6Hbh8tu9Ca+5/F7s/hLWCwV91nOSOx+Q18U/8ABM74fadFF4t+IE9nGt0+q3NtC+0ZVRIelbcpi2fW3gH4daV4M0mw8NmV"
    b"LiPToFiXaMKdowTXafZrFCMWq8cAdqrQuGv5QFGFJAq1yWwQTTsFx6rCOREn5Uv7vORGg/CmZzj3oHJxRpe4EmVPAUflTgxXgHGa"
    b"YMDpQOTQxEnQdaVnMgw4DD3ppOKAueaBoVIIFP8AqxkmsS906C1vp7uyUQXO5T5v94ehrbU465qpqsLyws8WPMxjB6GpaSGmSwam"
    b"k0otbpVim27tpPD+4NMuNPkkUm2kUNnK7uq+30qqstreWS208OJ4RwcfMD7GpLS825SeQJtHG7ihJsG7HIS3lxoWrmHWbcLZyncs"
    b"6AnyT3B9q3L3QtG1W2jurdprgEgjy3OyQehrckjsryIxzRRSo4wQwBzWFdabeeGrKWfwuQ0Rfe9nKcqB3KntRa24nqFhpF/pV1E+"
    b"mW6Q2a/fg9Pepdd8VnR9MmuoES+uIvuwRNliT0GKtQX2qajZgukXzp8xBwVPpXLN4JSDWEvbSzdbnkyXInPzZ7FemKlptlLYzfBv"
    b"irxKb+TU/GtydOiuD+7tJFOFHbnpXptvqFtqUfn2koeP1HSqbWdvcWottQtYpk24IZQaXT7K00yE2tnGUjznFWlbcll85H8Wc0Z4"
    b"xUPmHdjIpS7c9KYiXPejeKg3kckgULIO7UAWAwNcj8S/Dvi7WNKS+8Ba2NP1eyPmQxyf6q4xyUf6+tdR5sYHEg/OnpKjDlx+dJlI"
    b"5X4b+NrvxXpRj1/SZdI1q0cwXdpL03r/ABIe6nqK6fUb1LW0llZsLEjOxHXgGqV9Y2t2xnUqtwo+WQHB+hNYHi7xBHZ+A9b1KV1D"
    b"2lhMW+oU015g32PCv2IQb7V/if4plkMjajr8iBiOoU4/pX1QXBAzXzT+wbaxwfBWTWZTiTVtVubkk9SC5719IC4tiOZVFKwrku4U"
    b"ZFQrPbnGJVwfenG4twdolXj3piJQ3oakQ5HJqo1zbLx5y5+tKl1bHrOBQBackDimb29f0qBru3A/4+AaZ9utugmBoAuKSTzUi1n/"
    b"ANo2w6Sg/pSjU4R0LH6UMaJtV1K30fTLnVLlgkdrE0pYnHQZ/pX52+L7iS78S6m13IJJGupHLZzuyc55+tfoXcw6br1jPpOp2iXF"
    b"ndoYZ45RwyNwR+RNfnd4s0aHU/inrPhz4baPfS2VtfGxgs/LZ3jkB6FuePQk4xivOx9OVSFkexlVWMJu5zPiLWdW07w7qUegxJJf"
    b"zIIYN2BsJPzEZ9R9PrXmPg7wdqejwG7v2YXckpMz/wCuaNjyTtTcxPsBX2xoX7NvgvwRokvjb4/+LbfS7NIVka3SVkWFSfm82THU"
    b"8DAHY813+n/FX4AeDtEsrzQ/D2uWuiFN9pqFh4TuXgmTs4mCNuHfNefRymdR3kexVzqEE4RPhWfwJ8e9dsPsfwk+Enia4Rm3Talf"
    b"ae0CzkjgjzQOOv50y1/Y/wD26b0/aRoWm2Rcbj9p1iKPg9iK+7dS/aR+FGp6Vcah8PvFel+LL2xR5p9I/txLK/ESAGQrDMoLMM/c"
    b"ABJ4Fd58NPEngb4seFLbxl4Tv4NSsLpOfLYF4ZP4o5BnKsD1Br2oZbTprU8OtmVSWiPzpi/ZC/bg0za7+D/C2vRSZ8yNNch3IB/v"
    b"YGT/AErV8P8A7K/xl1TxZoumfET4INpVib63a7vYrq3uYUhWQMxzHls4H619r678aPg/4P8AG1t8PPFd7qOgaxqEiQWQvtOkjt7l"
    b"mPDJP9wjpnnvXQ+N9Vn8DaRd64fDfijWYLJPMaPR7ZJpJFwTlFLDd+FdEcHThsc/1qUtz0WFbSC2htrFI47e3RYYY14CRqMKAPYU"
    b"q7scDNfPvwL/AGnvhr8cdRvvD+iSaroGuWErxyaZriJbXD7ccquee+R1GO9eoeNPGFx8O9Dm8S3+kaxqemWaNLdtptsJ5IY1GWfy"
    b"wQWAHpzVOk46I5mtbnYMNppN3tXlfw7/AGl/hL8UNMfWPCOuXF3BDIsc0RtWWeFm6b4uWUcdT6V6C/inw0ggaTW7WP7U4jhWRtjO"
    b"56KA2Ofak4tbkNGnknoKTBpHeXAMMe/IyOlKBcEZMfPpiocraCsx6qcZ4xTT160hkuIwR5Bb2pu+9xk2aj/gVCsx6oljXJ6ZpzIP"
    b"+ef61Gr3Q/5YqtKXvD91V/Kl1H0JFQf3cUhQ8HGc1Hm+PQJTZH1HOCyDI7UDRKydiCKQJgdDVb/iZHkzoO3SlK3xUf6UmR14osJs"
    b"mIB6Um0VXMV4Tn7X19qb5F4fvXn4AVQiyeKYdx6LmoTFdg83QIpht7jODduB6A0XsFiyFbP3SKRgwHSqzWbOMtey/gahaxGObub8"
    b"6L3DYuHJ6ijFUBZL/wA/c350rWMJ+9cSn8aBF3HuBXF+OvjJYfD3V4dEuGQtLbJdc+jMw/8AZa6dNOtCSN8p6/xV8Zftg+JNCsfj"
    b"A2mm8eOSy0u1hlUP0b5m/kwp2T3KR9ceVfggq4wfWkaC85+5mrXnoVxjpUTuAcirZmrEKwXpHMq4pNl4v3ZRxU4nA4IpocEkn1zS"
    b"BshMd5jPmgCgR3o480YqV5PfvQWHSgUWQlL0ciUUFL8nJlFTpIMYJoZxnrQVcr/6eBgFDQTqGfuoT9amDYOc0rODg0CsQY1AdQoo"
    b"xqAHy7D+NWRIoHH40K6g0AVgNS6qqZ9zSAal3EYP1q7hnbCDJPYVxnjX4x/DL4d3aWHjHxXbWN2+CLYZklA9Sq8gUEuSXU6cw38n"
    b"Esyx/wC7zXLfFjxtF8Lvh5qnjC6j817SMLCMcySscKPzryjxj+238NNMFxZ+B7S88QXaKNkkkTQW4bnOW6nHFfKPxS+MnxE+LmtT"
    b"22v6oGtrWLzltIP3drEoHBwPvN70WOetXUVocHr3jLxL4q1y+uNX8V6hePdTNPLA8xeGIsc4VTwMdK7jwz4k+Dml6DFZa7beJLDV"
    b"Np83UlYS2xc+kfZa4Sxt4dOshqM6K7XjeXEoAyx9fpzUbtLPMQkYLhwiA/dJH3mHsKxnSjU3OWjmtfDSvFmN40neS6mutKlS7tyx"
    b"IlXgOM8EDqK4v/hNorRxFNbS+Z3HI2131zqFhBenTokFzcLy7bRhfrTbmy0nUwY73SbWT1wgB/OuR4JPY9ePEc56TR1fwl0bxD8T"
    b"L6wt/Dnhu+1AmdNsojPkrtILbj0wK/Vu1ujbabZ2iwDzYLaKJlHQFVAOPavhz9l39pe18Bix+HWs6Pp1jokjiOK5togsiOT1c9Wz"
    b"3r7mzHLGlxbOrxyAOjA5DA8g100KSpKxVTG/WtiKS7vZuYowpHTdTPO1PHMUf1zU+Cx5oVOe9dSMW7FQzaopwwix6UG51IDBiix9"
    b"av8Akk9RxTQme1AknfRlD7Xf5wYE/OpPtOof88E/OrPlKpyVxTXMEal5GKgdfT86V0gsyubjUwcmKMfjTTcam33Y4x+Ncv4t+MXw"
    b"r8ERu/ijxtptiUGSjThn/wC+RzXgfjP9vz4eWMr2ngbRNR8QTK21JETbGxqZ1IopU5y2PqP7TqX3cR59MVS1LX20uJ59RvrK2RBl"
    b"mmkCAD15r4K8RftUftK+M5JF8O6dZeHLSTIUkbpQPXJrzrUvCXxE8bzi6+IXxE1TUXc7njSdkT6YHasJYqEXY3p4Sc1qfavj39sj"
    b"4X+BGeGTXLTUJ4jho7SQMc14trv/AAUR8R6u8lr8PvhpNKrHbHc3LnH1xXkuj/CbwfpbB00tZpjyzS/MSfxrtdN8LlVVNO0/YOwS"
    b"PpXLPHW2O2ngEleRz/iT4rftJfEqF/7S8WSaHaTAgw2Z2tt+tcjbfC24YyT6rrF1qNxL9+W6kMjH8+le7ab8ONdvvmeERIe78fpX"
    b"SWHwigOPtl9hj/dFck8ZOR1LC0Y7ny5B8LNd0ac3OgeKbuylU5XypWAFddofxa/aP8B7DZ+I7i+iXjbJ8+a90uvg+y7ms7wN6Bq5"
    b"7UPh3rViMtamQHrt7VlHFVExSwlKexV8Of8ABQT4haJ5cHjTwSl0i8NLGCrfWvW/Cn7fvw212VIdSsJdKycFp3wAa8Hv/DEfMV7p"
    b"hIHB3x1zOq/DfwpqCstzpirkfw8c11wxz6mUsDHofoR4b+MngPxfEq6T4w0iRpBlUEw3YrpxavqMSva30e09HicGvytb4TWunv52"
    b"haxeWbryuyQjBrW0vxx8fvARB8P+Kr24hi6JJIWBrphi4vc5amClE/TsaZqyMf8AThcovQMcE037Prcv7r+xrMqDn98wYH3xXwX4"
    b"a/b0+Mfh9RbeMPCEOponBdIyrH616t4M/b/8D63KsPiS0/sRycZfJxW8a8ZqxzulOB9VJFqMCHbbWETAHGFGBWVBpWu3CzGZNOYM"
    b"fl2rtYfjWB4W+Mfww8Yxq2l+ObG6dgG2GQIRn2Ndxa3FpKo+zTo68cqwI/StVYyb11Pkf9sT4A65468D6hq2pxwSXGkRG5sZ4h+8"
    b"iC8ldw5xXnP/AATCs0m0fxdq32gvqFrdiJg5ydvTOa/QHULK01exm029RZbe5jaGRG6FWGCK/OD9mrXoP2f/ANsvxf8ACHUW+yaR"
    b"rty32ZGO4DJyuDS5UncfNc+7/izdSQfDHxBqEkoUxaZcMSTgD5DX5lf8E7fF+uaF8XptGS9ltdK8TtIsrn7jyBzgA9M19/fteX+p"
    b"6D8BfFpsbN7qK606SIlGwYQR976V8kfsl/DSy1X9kq88eabbsdf8P3h1O2lj+/iJslQPpRLUEz7P/aK+Flv8Svg14i8LzMjSi1e4"
    b"t5ZBlkdBnj64r8OLu0ks72W3lX5opXib6qSDX78eD/Elj8QPhzpviWxnSaLVtNLPjnD7CGUj1z2r8LfiJp5sfHniS12gCDWLpNoG"
    b"APnNRO1iot3OSvR8iknIGK/Qz/glhpsAvvFcoB+0PFGEbHb61+f95CGhVduMYzX6h/8ABLfwZdaV8MdX8YXiYOpT+VCSP4FrKGux"
    b"tNaan1zr0N/ceGtStIictayqPf5TXzF/wTtup18H+L9G8so+n69chwfUua+vpEiaF42P31Knn1FfFv7Dl+dH+Jfxh8NysFVNeldE"
    b"+p610nOfXenJfzXV06so2P1rSEGpn5jcIM9cCqegtlLls53ScGtPzSBjihplaFcW+p5BE8f1p3k3ecG6UH2FSZDdxRuwevTpSS7i"
    b"IWgv8cXeR9KEt9S6/axj6VKXY8bjS7m/vGqsIalpe4x9sFBs7s9dSZf90VHPdtE8UfXzG21dBAGM9OtSBWSxkHJ1GRjTn0x3AH21"
    b"zUzlFIw2acJPlwPWi1x3sZUukSLPlNSkjcjhwKjfQJ7j/j61NpfRguDW2zKw4FNBAotYG7mZBoSxHLX0vTtVw2JK+WbmTbU28Dqa"
    b"PMB5zTJMPVdMvtPgN1o87SSE4eMnIx6irNhaJtVrjUJWmcAuPT2rRaZVNYmtazbaQftkkig9ACcE0rWHc1zYxkDNxN+dMFhGDnz5"
    b"iPrWRoPi+z12Y29sw3py3pW+x29aq9wIvscGMmSX/vqg2cHaWX/vqpCc9BmkUhuc80WAi+x24/ikPvuo+w2/XL89fmqcgnoDxSYI"
    b"7UmgGLYwY6N/31Sixtu6t/31UoJx900vzEcKaQDBaWw4CEfjXin7XGqweB/gt4k1q1WQLc2T277eztwP517WwfjBxXz1+3TqFvb/"
    b"AAJvNOmbcdRvoIAM9y1A7XOt/ZP8PxaN8APCMcsAWS4slndT6tzmvXBa2obJgWuc+Glgmm/Dnw5YxEL5GmwLj32CujXce9JO4NWA"
    b"21qOkCU7ybYDH2eOk5zjIpcjJyRTEIsVvnHkJ+VSBLf/AJ90J9cVH5qA/eX86cJYz/GvPvQA9ktz0tk/KlxEy48mMfRaZ5kfXev5"
    b"ikLqo5dfzoACkQ6Rp+VACZwI1/KnLGZx+7IPuDUw0+XYEabY+eWxigDOv7jTLR4YNT1S1sXuDtiWa4SJnP8AshiCetZFl4a0qw1+"
    b"51Pw3Fa2Us8qm9uo7JShC5JXeWHzHdncM9q8Q/aO/Yz0/wCL+s2fiTQfG2sWurtcqt5JfXjT20cBxlo4uMMvVQCK9l+GXwjbwB4U"
    b"0/wtrvjfW/F0enIEgl1NlAUYwAAvUAcDcTgUvU1i3DYvQ+I/CPxE1nxB8Or/AMOXGp2lhAsd/Nc2e6xn3/8ALNXPDN1PHTHXpXMf"
    b"Cz4K6/8AB/VtV0/wl44YeBrvMmneHru3adtOlJyximZgVjOT+72kD1r1uGKKGPyoIkiTsqKAKaHRQ8ssgVI+SzcAAdye1JStsLV7"
    b"nDeLfgL8HPH6+b44+GvhvVbksrm6fT40m3KSVYSKA+QScc96ofCv9nX4a/BG71Wf4bWF5pVtrBElzZi5eS38wDBcK3QkYFfOn7UP"
    b"/BQS38Banc+BfgxaWGratEjR3etTyb7azfsI0HErDnOTgcda+JrP9qb9oDRvEsHjD/hbeuzXYuBcSLPcF7eTnOx4hhdp6Y9K15Zq"
    b"N2xn6v8A7RHwmX43/CzW/hw0dotxqEQ+x3dwSv2K4UgrKrAEjGMHbzgmsf8AZd+EHxK+DHw9fwr8TPinc+MdQNx50EuHEVpFjAhj"
    b"Z/mdeM5OPwqx+zB8f9K/aM+FkHjOG3istUspTY6xYLLvW3uk6kHAJVgdy8d69cTJwcjA96nnduUSd2fPPxf/AGPfCvxp+LOifEjx"
    b"DqUejw6PtZo9IgMN3qMoYkGecMMKvGAASec17xJZaZpWjfYZriO1s0i8gtPKADHtx8zH26185/tq/tN638A/C9p4f8DLC/izXstD"
    b"PNF5kdlByDJjPLZHAIxX5k+MPiV8RfiFeNqXjnxrrOtTOdzma8cRqe5EakKo9gK0UJTV76FWP1g8M/Dr9lHwR4mk8Y+D7rwZomuT"
    b"szXd5Z67HG9wWPPmDftbp0I4/GvQtNvvAPjYzHQNd0DxBJZyhpWtbmC8aBge+1iUPv1r80v2L/2VPBP7RieJtW8Ya3d2tv4cureP"
    b"7JYbUkuRKrNuZzyg+XHAOc9RivaPFn7BHi74Pte/En9lD4oa3pniGzhMjaRcnJvolOTGJQcE8cKykH1pLtcmx9u6hJeWmnyT6bYG"
    b"8njH7uBX2bz6ZwQKw/B/jzSvF6SQQR3unaja5W60/UYDBPGw4OAeGXP8Skg18pfAD/gorp2v6iPAXx/0X/hFNdgkFo2pYKwyzAkM"
    b"s8RH7hunIJBz0GK+xJk0vWUs9Ut5ILuOLbNaXUUgfcDzw46r7dKiVPURfDlevNDS8iqsksuMoM4qmby9Jx5GPSkotCZqmdu1L5ze"
    b"grJ+06h/DAp+ppv2rUv+eEf50mhJmm875xnFNMrdzWYZtTc8RoKb5uqjP+rP4UkgNIybqaX54FZ4k1Vm6oPwoDaoWK+agJqumgGg"
    b"ZdvBU/lSebg9Dzz0rP26iQT9pAGfWho749bvH40rg0aDPuHAP5VCZT0IIqoLa6fg35UnikbTZz1vnPrTEXhIMU1pAR0qidNcfevX"
    b"/Co206IZzczt6fNipe5S1RcadVz0/Oo/tEeOZFH1NUWsbdRh3m/FqQabZvyN/wCdWietjStbi1a5iQzJ8zqD83vX5c/tQau/iD48"
    b"+Mb+O78xF1BoVIOQoQBcfpX6c2ml6elxEzgj94uefevys/aChg0z43+N7S2YxwrrExjB9Dg5ov1LSP1DaO86rt9aTyr4A5VeaRdW"
    b"tF/5ac/ypRq1rnDS4q7GHN0EMN8eqD8TSNFqAOcIakGq2r8iYU1tRtyf9bnPvRYOboMAvf8AnnnHpSZvv+eI/On/ANowLjD01tTt"
    b"x/y0osJMFF8cfIo+ppW/tAH/AFUZ59aQahbnA8yni8t2AxKOPekXzW0Glr8D/j2Rj9aQSX5/5cwP+BVMLmHH3waDdRcfNiiwcxCJ"
    b"L/p9kGfrTg94D81qOPQ0r38MY5frTL7WNP0vTbjWNQuVhs7SMyzSMcBVAoFOairs8z/aL+NmnfBz4b3msPcBNWvFa1sIgfm8xsDc"
    b"O/Ga+Gfgp4B8VfHfxVJNdtcX0bz79SvJJCzpFnLHJOfyrnP2svi7c/Ej4hXc0ExbS0nCWcYbIVPX6nFc/wCBPGvirwrZXcXh3W7r"
    b"TluV2ziGQrvGO+KOZI8mddOep9s6l8G/hXHrlloOleDludKtoPnuUndTJICBhiawX/ZD057y9Oma/JYz6nN5aWyjzBDbnuWPf2rw"
    b"zSP2uPij4T0ODS0GnX8Fuy+ULpeQQc5LdSa9b8KftwaPa6c99qvg25m1QkvKyygRYI521SqLYpzg2K37HNrrmpQR6J46eSOJ2tAj"
    b"xAFxHxIy+wNeS/tCeCvCPwhuLLQvCvi6bWdTuUMdyksHlm0YnGR/SvTNG/bF8CX+orqF58PtYt7bTQ5sFtrkBg7HLM/ruPb0r5W+"
    b"Pvxl1T4pfEeTxXcWiWjTkRxwLjEaDhV9zSlbczqxi1oPzpeh2zvJKDKg3SSsMkt3Pu1cy97r2vyBkc2On7sgp/rZB9adC0lwFF0N"
    b"6jllYdW9a0hdRbN0jBUHp0ArLmexxkllDPZtGILl1WMg72bJJ9a/Qn9kH4/xeN/D48AeIb1JNY0iMLbP0M8A/mwr88t/moJX+VW+"
    b"6D1ar3gP4kaz8LPiDpfifRptklvMsjhslWT+IEdxjNK7i7M7MLUcXY/ZE3RRcpau2PaomvyORaSH/dGa+SNe/wCChWlSRx6f4G8B"
    b"6jrd68a7pNpSISEcgfQ1w+ofFj9rb4oMwtHt/CljL0WFdzgH1NOVaMVue0qUp6n23rXj/Q/DVo93rtzFZwoMs00irXj/AIq/bm+B"
    b"HhqOSOHxD/aV2vAt7OMuSfSvm+1/Zu8R+Irn7b8RPiJq2qM5zJE052H8M16N4Z+A3w28MhTbeH7eeUYO+VATXLPGJbHTDDt6FLxD"
    b"+3R8R/EmYPhf8MZVVsiOe9Q856HFed66/wC1x8T2C+K/GtxpNlIcm308eUAp7Z619GWemadp6COzsLeEDgBUAqywO7cSMD8q4qmL"
    b"b0R0rDpbnzpoH7L/AIXiB1DxV9s1i75ZnuZC5/M1iP4f0XRtTnsdM0COBYW2oAOa+pJpwImPy9DXg16EfxXM8mOZ+cfWuaVeb0Om"
    b"lTiiDT/C2v6kFNvpcwU92XArptP+GupMQdRQwjqdozXrOnsPsNukSjCxgDAqyFdufxqbSk7lynZ6HD6X4O8PWGGm0u4unPeQcV0V"
    b"tPbWg8u00YJjphOlbKeYGxk5oO8E+1Vy2IdRsotqLt9+1kBPoM1H/aLqSfsc5x321otMyoeQOKbFdR3EbPG2VVtp+tPQhXe5TGpS"
    b"EfLYz49cUv8Aaj4IbT5/yq6j8k7up9aeZW5+9SsNNx2Maee0uQUudGeVT2ZKxr/w14cvlOfD80RP8SCuvLOCQoP5UF5QMHPNJxL5"
    b"2zyrVPhyjhm0yGceiutcprfhDXdHgN1cWjrCvU17/ukJ2gnJ965T4ksx8Mzo+T3xUSSRUareh5r8OrGy1XVSt5pQnUI2VZQwP1ro"
    b"fEPwf+H3iEl7vwkIZO7wx4zVb4RukWqYU4Z0I61675rLwGq4Sktgmo21PmHWP2WrOKZrrwhq+qWM5JZQHKgVDpPh39qz4fSb/D3i"
    b"u5ntozwJJC+R9DX1IJmxncDSFwT1A/Gto4mSOWVGnLVnhum/tkfHzwT+58Z+EkvIo+GkSFst+NfM/wC0d8av+E6+K+lfF/wtpL6J"
    b"qllGnm5UgtIhzk19+3VpZ3iGK6tYJkPZ1BrkPFnwU+Hvi+zlj1HQrRJJBjdGgGPeumGLu7Mh4ePQ57Qv21/CPxY/Zv8AEGjeNZoL"
    b"HxM2lzW3kdVuDtwGHvUH/BLzxNZ3fwg8QeEL51mZbiYeQSBuibIK/ka+J/jX8LdU+Eviy40JcGwuC0tpKv8AEvp+Fav7N+lfFOYa"
    b"pP8AD69mhMDbpkjl2En1rpjXTOaVGz0P0Y/Zs8Tan4F8TeNPgdq9oyRaTcSajpBznbayZIX35r8vviwzTfFHxa8mAX1qdiB0BLGv"
    b"WfFfxK+PHw58cQePL2W7sr9bf7I1zKNyyx+hPevCNf1K51vWr3W7lw0+oztczN6u3U1TqKS0GocrMzV1/d4RgMgAY7k1+0P7G+ha"
    b"h4S/Z48MaatmC0luJpDnqW5r8XJss8SyAsvmpuA7gMK/bT4EfGH4Y3nw08PaPYeK7KGWCxihaGRwrq4Uce9FJqI6l2j1SS7uQuGt"
    b"Gyen1r88vgZ8SbPwP+118QdA1CMAaxfvsDHG16/RKK+s7q2a6tbmOaNFLFkcEdK/Ov8AZm8F6X8Uv20PiF4o1SNZLPSL12VeNu8H"
    b"HX8K6XJWOaKZ9/aHc3YsfOW0b9424e4rQN3qJGBZfrWL4w8baf4PNhbvC7i+lEEKoOBW4LyAgEyqCQDgnpVJ6E6pjFutRB5sh+dO"
    b"+06gxAFh+tSpdQED9/H/AN9Uj3UCnJnXpxzSHdjRPqPGbDORkfN0pUn1Q/8ALpGMerU5byHH+vUD60n2y2By10mP96hArlK9udQ+"
    b"0whreMbmwOe9XfO1X7v2eLPSs3VLu2N3but2gCtnlq0vt9mFyLlD+NNoV9QD6pg5gjP49KXdqo+byYj7bqjOq2SffuVFMOs2HafP"
    b"4Uhsl3asPmEcX50qy6w33YoiR15qrP4gtIoySxK+1eUeMv2kdC8N6ymjogT5tsryNgVMpcq1DV7Hqur6hqem2sty8cHyKWA39T6V"
    b"S0LXdR1CzW9vBbwh+ETdyTXyN8Xf2nfEUZ1Cz8PJFd2E67BKD88ee4rm/gj8Y/GfiDx3pnhu51KSa1PzFJD0x6Vh9YjzWL5XY+94"
    b"3uJl3iaLHXnrmvE/2k557TQnum1N4pUx5awdQa9he4t1sVPlnzlQEle5rwL4u/GjwxpJl0PxR4Sun3KwWVk4b0xW0paXRKRL8A9e"
    b"v7rSY2muR53V3J5P1r3uzm1O6hEi3CKO2R1r4E+FvxU1aw8S3dpp9sWjuZf3FqDgBM8c19i+EviFDBbpZ+Ika1uZAGWM8n8KzjMt"
    b"xsd+bfVNv/IQQfRaQ2WqvjOpqfovNVbbXYbyISwxybPcdRVuLUlOCYZTz1C1tqRyq4qaZfA/PqbH8KmSwul6agR+FMbUip4tpmz/"
    b"ALNC37t0spvyp6oNCYWVyORqbf8AfNNaxuf+ghIT7Co/t8obizk/GpPtt0eVsmP41LTHoPWynyP9Nf8AEV8r/t5RSTaV4J0FJGca"
    b"lr0COmfvAMO1fUX2u/LfLZ7R7mvkX9snU9QuvjD8K9FSNXUakkwixnJBotbUF2PrHSdFSDSrK282RVit40ABxjCir406IY/fzH/g"
    b"VV4ptVESiS1EbBRwPpTvM1PGSgH1qY3YMm/s6DP+umz/AL1OOn2x+88x/wCBVXB1MnOU9s04jVB/HFWlwsWE060HQyD/AIFSNp2n"
    b"k/Osje+6q+dUHSSM0Y1Fh80qZ9BU2C5Y/s3Tgc7ZP++jSjTbAnhX/wC+qqP/AGgmPmFJPftY2r3VzIAEAzg+vSjlGmXLjUbPw/ZM"
    b"IYWZy2Qo5JP1rN0vUtT1PUEu5RLGnTazZFUdVkvpWhfeDbyjI4znp3rd01Y7eJGOBx+taqAM27dAPnYYbNP85ScbhmufvPESCVbW"
    b"2jd2PBbI2g/zq9aq8sqE4A2gke9S4Pdl30NG7vbeyspbu7nSGGFDJI7HAVByT9AK+JPiv8RPjp+1vrV98M/2erKbQfh7ZzNb6r4r"
    b"vQbeLUyOGWF/vNGP9nr619heIdd0qwsJFvI0ukfMXknBV8jBU9ePWuOj0TXNaiiS2ig02yiXZb28SBYoU9FUYAp04W1YJH5gfta/"
    b"syX/AOzFL4b3eKI9Y07XbWVpL4wiFI7qMjdGoycja2QTya+Z/wDhKfDtpIWuNYj2HlyDn8hX7HftL/srW3xv+Emq+GdX17/T7FXv"
    b"tFlkXiK5VD8uM9G6V+K7eG9G029k06fS7m8vraRo5VPyhHDFSCSOxFXN3VjVRuj6Q/ZH/bl039nrxtfwQaBcav4f8VzWsOoQmTyz"
    b"CyEj7UvGC2Dgg9a/W6y+M/gXULSLUdOMsiTRrIpKkcMoI/Q1+CV3oNnqFssUcENvIMMBxkEEHqOvSv2P/ZW1rwr8c/gtoXinS4I7"
    b"a60qBNG1K2B3bLmBQpYezDBH1rCNk9TJqz0NT4w+E/gR8fDZv8SfCF9fSaepS2ubW4aGVFOeMgjI5PWvzt/ac+CcvwP8QvqegRal"
    b"qHgq5bNpfNGZGhB/5Zz7ehHTd3r9X4fh/pq9LZWA/Cr48BeHZbaW2v8ARbO6guEKSw3EQkjcH1U8V1wlGK0GpI/HT9m79qTUPgR4"
    b"7j8VeGrtL7Sr2P7PqunKQBdQZBBXP8a8kfiK/Yr4a/E/wd8W/C1j418C6za6lp91Ekp8lwXhYjlJF6qwOQQfSvn/AOJH/BNn9lXx"
    b"/LdXq+C7rw/qF4dxutHvGhEb8/MseCnfpXiCf8E1vjb8HdeHif8AZw/aWms5In3pb6jC0DP/ALMmwlJB7kCsmlJj0Z13/BQv9lC1"
    b"8SaZdfHT4caag1Cwizr9nDHgXUA/5bgAcuuefUV8zfsmftmeKvgBrA8NeJL241jwFdOnnWLuZJLEE8y25J4GDkpnGAa+8PAXjL9r"
    b"HRrKbw18YvAPgXxLPJb/AGeK803XjYJdgqVZZopIZFyc9QQODnOePy0+L/g648E/EHXPDGpeEbnw1JDdNNb6ZPIsjQwOSRtZQAyk"
    b"k4IABHaq5WtGTY/bPTPEOn61pNh4g0XUIb7TtUt0urS6gcNHLE4yGBq3Hfh22sc4r4E/4Jx/HVLrw3qP7PniHUGN3pkjah4aeVxl"
    b"rdgfNtx3+UgED3r7Hg12QAyF+VO0g9jU6vQhnaNqTA4W2kb8KjOpTN0sJeKg0vUkuMKH+bFXZJCvVuD71m009REI1G6UfNYSUhv7"
    b"puV0+TmpTPIOhJpvnSHkk0hDPtOoNylht+ppPP1TIH2NPzqTLMeWIpQD3c07ARbtSH/PKP260yUajwVdPw4qyNmfmJp2Qo+WpaGj"
    b"PA1ZuFmiT3PNDW+qsBv1RBz0CVdLCm9TmnYT0KZsLl8eZqrkewxSro6Zy95OfXDVcYLgY6U3zD/exRYa0K7aYpG0Xkopg0yHBBvL"
    b"jP161ZMlFLlB6kdtY2iyR5aQ4dSct71+Uf7S9jJpfx68b2crs+3VZGUk5+UgEfzr9Y7ZSZkAySWH86/Kr9qC2CftBeO287zQ+rO4"
    b"I5xlF4/CmnYuOx+mQWEH/j3X8qD5R4NspB9qumJUG7H6U9FXHABrQ5rGf9mt3HNuB+FSCysjz5WM+lXQi8A0eUpOCKnmHaxS/s21"
    b"PO3jtntThp1t02KaubE+7SFBmgq1kVDpluxGIwPpSrplsvzeX+tWSMcilDsBigVtSJbC1xzD+tB0+0P/ACxH5mpQzY4p27t3NFx6"
    b"JFaS1sbeNpZVSNFGWZzwPrmvhz9rT9oyS/1G+8F+Er1P7Htd0VyynHnyAAEZ7qDmvoP9q/xL4/8ADPw0uv8AhEtIuGhulC3V9CNz"
    b"Qx9xgc8jvX5R+LfErXl3NNLcOC5PJ7nvmk3ZHmYyo72Rm+INdE98kjqvDA7a6YnWNZ0i20/w3G7X9442pGu5yo68V5PqdyZLuMh9"
    b"w3ZODXuv7O3xEg8AeOtG8RSaI+pzjNqkYxgF/lB59M1kk0zKNKLWpjeLvB/jPwXotneeJtC1C1guZAkct0hVXY+lXrUyLpLSbW2F"
    b"Mb9hK/nX1j+3Q8N9pfwytdSDsmo6tEZYj3QgZGPxr1/VvBvw50zQdP8AB9h4c0y3gvYUc2qorOwKjcx71ooplywytofnHpd8Y4Hd"
    b"n2qpIPPeuG8QzK+qwXsx+8+cH0Brvvi5oR8CfEDxP4XtmMcFneb4V7iNhkfhXluuXL6hEk4f5o3zk+gqJaOxiocr1PS9zTQRyAYL"
    b"KGzjqKkWCOYBpwPL/u9mNVtNvodR0Szvrc/K0YU9sEcGqz3pLCAEnacnFSrGFRO5rixuSxvZ7qOKHhfmI4Fc54pKw6lBNFIHUFdr"
    b"Doa6K1WymwLuIyocYznAqbxLodrqGmx3FjAF8kjIxjgUVG2tC6DtNH238Ovh/wCGIPBmiagLBBPc2cczsqgckV1y6HaquxJJUAHG"
    b"04rM+GMhm+HPh4s+4ixjUdugrpGPp2rxas5J2Ptaai4poz00kJwLqXH1qZdLK8m8kH41Z6HNOLVi22a2sVDp20/8fsuR3pDpoc5a"
    b"8mPtVpjSLntUgU5tLUQsftkh4PBrwy5s3/4SuaLz+k+cnoeele/zhjA+cYweteF3SeZ4nmZAMmfHPHemaQj1PbbDT1FrCftUq/u1"
    b"yB9KsGwGOL2ce2adZ8WkIJ5Ea/yqYeta30MmlexXGmk9L6f65pF0rP8Ay/z9O9Wg4AxTRIob0FJO5L10Rh+JJINE0i41C4v3CRIT"
    b"lj1NZnhPUdMudIso59Txc3paWOLdgsPpXmvx/wDHaXcsPhHSp87ZQ1w6nIH+zVXwrKf+Ez8Lysm4+VtwTxgVXLbU6nSahc95Gjwg"
    b"4+2S5+vSnnSIwOL2cjPZulW96cjvnNNeQE4LfnUnOtFYrDTFX5Re3H50fYIgpAvrgn371YZwQM0m4GmFyudMUrj7bN9a5P4jaaqe"
    b"H7h1upWwvQmu2DhVODXLfEWQf8I5cEnqMVEkOkm2cB8LtNSfWBiV8bMkA169/Y9uBn7RMcf7VeWfCoxjWj15TgEV66WO3GDWcXZm"
    b"s9ii2lWmeZp/++qadItT/wAvE+f96rjZPY0KfUGmYpdCk2lRKwIkmx/vU86XbEjZLPuznrwasuM/wmlO/GVXOBgCqVitj5g/bg8K"
    b"2/8AwhVpr8agzWNyrFiQWVT2HtXBfsK6pajxbrGjTybftihx6+2K9S/a38F+JdY+H97qlqsk5TbvijJIVAeuK+XP2bfEqeFvijpd"
    b"60oRHkWFsng54xXYtUY211Ps79p/wbZ6n8JNbkA3T2sZmjZuxHpX5zCIxqjbudoNfpl+0pfQ2nwa8Q3gb5ZLXKn/AHq/NDaPJVSP"
    b"4RV0m7amc0rlW6QyDCdPWvoD4PfDH4l+J/Bya74bKXMCvtWN3KuuO4NeC3UZC7I+CBz71+iX7H9nD/wpnTpkXDPId59aqpJxV0EI"
    b"p6HjM/jn43/DqynsL4a3YW8ylWdJmZCB7/jWX+y/8b7j4WeKde1pLaK5GpzlrgyybSx+vevoj9p7xHJ4X8AyrFZwyx3uYHkkH+rz"
    b"xke9eR/sn/B3wp4v8C6pqniXTku2mumSMk9B6g0QxDS1FKmr2PfdU/av8MeNLrQ5r3T1tYrC482fa4c8ele8+Hfjl8IvE6oun6xG"
    b"ZSBujn+UivkvWP2TfA86u+h317p82cptckLXD6r+zp8UvD5aXw34iW9VeQrcE1tDGJ6GUsOfpLYyaJqMYks2glU/885d1W3sbccL"
    b"Ag/Ovy/sPFf7QHw2m2/Y9ViRTy0LMynFej+Df24PiBZTLp+pzW0skYGY7xSrkfWt44mD3MXQl0PvkWUBIzEpHvQNIsnzugWvnHw5"
    b"+2loV0sQ8Q+HZISfvPbSbx9RXqfhv9oH4ZeJMfZteS3kOPkuBtNbRqQZk4SR2suj6cjoHt1PPerI0vT4zxZp0qtDqem6s0c9hf28"
    b"y8EGOUGtPfwVLDNaKSegmmVTaWf3UtV49qPssDDaYEx9Kg1/VY9C0m41eaN3jtl3MqDJxUNrr1ncaLb63I3kw3Kb139vY0MVzO8T"
    b"3cuhadPqFtZwzRwIXkVuuAOcV+eXx58bWHjXxg+r6di2hRSgjz0I719q/FDxVFeWLW9hJu+0RmPO7AXjqa+APiJ4d0nR7i+V9QV7"
    b"3zSdin5SCeua4sW2o6G1LfUy7fU0j0qaZpwdoOFJ5Jrov2fdbnsvHlvqdqEeaI5G84AGa8g1e/bT4o2G51c7cjtXU+GNG8QSiG60"
    b"wNbmTAVwcE5rxoOfOdErM/U3SfFNlruj77HUYft8ce54wwyrY9K+Svj38UoZr650XxFpUjzISkcuzC57MDXnVnrfxO8EWLTvZajG"
    b"0o2rdjOD/wDWrkfHHjHVfEmhiHWZ2muIZPMaQ/eI969F1WoWZhY1fAHihdA8VpfwwJPLwI0z3r66+H5/4TrVIbzXNWSyvVQMluTm"
    b"RVr4M8A3mg6r4kji1XUpLaOHEiSJ1JBr7Z+DVnpVnu8WLdtf3KDbBLJ1ZB/DVYefNLUJaH1HomnQafahYZ3lA7v3rREo3Y3DPpXz"
    b"rqv7Vnhrw/qQs9VAslVysoPJT6Cuo8FfF3/hM9Tjk067gFpOcxnPzOPXHau9VIrQyuewu+TSbm6gkVCZQwBBpRICOO1XuD0Jdzf3"
    b"j+dOErdCagLjvR5g96NhJ2LqMCMgZNfG/wAdwviP9tX4baFucpYRNcuvuOlfXyTYORXx1cTf2/8A8FAYC3zf2XphwM9OOtS1ctPQ"
    b"+z5JBkjdmo9yf3c1EZsnJpBIcdTVJC1ZNlSOFApD1BzUZkI703zMnGRS5NbhJ6EpJyfmz2pCzg5zUZmUcA00ze9FiE0FzOUTOOc1"
    b"Q8RyxraW9q8bbZskkDJJHSrF5JuiGXQZYAbjgGsfxJ4iOh6et5qGCGU7OBuCDnj61cVfQ0jq9C5pjzJYQwSPsbzXMIkAyy8dM1Zk"
    b"1GfaUkGAOnFfNnjLx78VPFt6LvRoDbWOngLAV+XOT19/rXpvwo8Z6h4w0W4h16MRappJKXjA/KV7N+XU1tytFnomiRRyyPeXAAjS"
    b"QZduFAHXNZ2q+Pxe3Y0PwpmSR3KzXBX5Y07sPXjNcLqviq98YakPCfhaUwaZGSt5cbiS5bGcY9gfbmuzsdDhsbWDRtPXaxXM8pXk"
    b"RA/1pqN9wJ9HsF1OdJHRjaWzFYS/PmMfvNXWXE8dlCI4wibRnc5wqj3rjZ/GEUMx0fwxDHeXUakF/wDllbD1PqSf5Va0vwrqOrMN"
    b"T8Wam8kaAyeUOFxUS03GjatpLDUJxfSz/aYoGDu+cRKB7d6/G39tvwvZaX+1H40sdO01bDTLqWC+tYo12ZEkY3sfTLZOPQ194/tG"
    b"/ts+CPhtZXPgr4SRDxV41lP2ez0zTY2nW2kYYEkoUHcR1C8c18m+GP2Jf2x/jrq9x458daVaeHTqknnS6j4mvf8AS3DAYJgQEqAM"
    b"ALxjHWiVt2NS1PlmLQ7VeRCQB/EXJr7V/wCCdv7RPwt+BcHjrwz8UvGVr4esNRe21GxnuCzJJIqFZEUKD82ADiuv8I/8EnNNnnP/"
    b"AAsT456rqcqFS1t4d00WkKjuDNIzZz644wa9B/4dP/sxxRbnl8XyydWeTWSSW9fu9a5+W4XO+X/go3+x9JceRH8WGkHmiJXXS7jY"
    b"xJxkNsxj3r6H0zxL4f1zTLTV9L1W3ntLyFJ4JC4XejDIOD7GvjuH/glx+zJaSBn03xJc4IbEuryMpI9QAM19AaZ8JbfS9NtdI0+8"
    b"ljtbOJYYFYcoijAHXsK29mjNo9Ka+d3It4451H/POUE/lUX9pW6RzyXcv2VLdd8jzMFVB6knoK4tPhm0S749fuoJF53KCf5GvK/j"
    b"r+yvZfGjR/sN98UNe0a6jUqlxa7ykgIxtki3gOPqapQjsWmrDfjT+2l+zX4I03VNHm8Z2PibxFaq3kaXpx84eeMhdzqMKAevPavy"
    b"A+IPxF8WeL/HV94w8XXdxdXeqTtIWlJPlRk/LGueiqOAK/Q/Sv8Agm58NvD9uR4y1bxH4miK/Jc6ZOlnJb+rBQWGevXPvnFcn4h/"
    b"4J1eD/Et8lp8PvjNLa2yNi4s/Ednm5jjAACo6jEr984HOaG7AeB/sSwPqf7S/gu8sYpJjH9skcoCdmyM8sf7pziv021q5ks9aEUO"
    b"Cl0u9sdA47CvGfgB+xJ4S/Zn8U/8LDsfHWp+KNTis5LKaC4tBaR2qyYy6Dnd3/SvZvF0AK215ZkMExcKfUd/0ogrO7Jtc6Twfqom"
    b"nhgE5d7yF1wBk7g2MD8K5Dxj+0Bo3w38QSeDPFYlXUgiTpuHVHJCnpjGVI4PasfRPFKeHNURFgubq/8AML2Fsi8kMckkn7o9zXg3"
    b"7ZOrSXXjHwZrN40SXFzZSxFTIGLeXICBkenmH881liPdjzBJWPtfw1rba3o9tqke0x3C7lAOTitX7Rx0PFfG3hj9pyfwxpVhpNx4"
    b"eurO5LpCZzloCpxz7V9b6NqMOqaVaajDKJEuIVkDY9RWNKXMjN2Rpi5OfunFL9pyQMEVCrdxinbznrWpKd9iQzpn71HngjAaozhu"
    b"wFA2iiw+Ye0voacsoAIbg1CVDZoC46tTSHdE5kC8MQKZuB71A/pmmEE9zSKepa3D1H50oP41T3Ed6VXznJoEaFuxWaEggZkUfTmv"
    b"yt/atuPsP7QXjO3MBixfk4IxnKjn8a/UVJSJIhno6/zr8v8A9sq4XVf2jfF8t6vkvDcpAAnAZVQYb8c0ctyo6rQ+14/2hvDUvhiG"
    b"8fU4EvJtp8rdlhntXpfhzxFp+saLa6lDLlZkDHnvX5NeGNTmutYjlubtlgjO45Y9Aa+i5/2g0i8Mt4e0i6kgZYlEbhjhSO5Nc1LE"
    b"prUTsfbuu+JLTRrM3jtu+YLjPTNLo+vJquHTAULliT+lfnvr37Q3ieK0h0u51z7SCqsSB3HTNekfC/8AaMZdHjtp5JJbq5kEe/PQ"
    b"E01Xi5EtH2uWyetNY4xXOeFp76/s4L64ZjHJGCMnk8V0BZR949TgVvdPUnyFLelKpNMLKP4hUZnQsy5wVGee9MZLLJgVla7rtr4f"
    b"szeX11GgPCBv4m7CtMMrAEMCDjkGvnT48+LNPuNdudLnuXjTSWwBkgFwAfXnrWVaagrm+HpOrOxFr37VF74T1y68M+MNMiu9Ek4c"
    b"om5ijcnHqOtfnD+1d4t+HevfFGbU/hxpN9YaPPFl1uFx5k+eWUY4FerfEPx0NX8QdXkjXhVAOAO4x9c14j8Sby31m+tLeeNY4FfZ"
    b"lFwQD3rhjieaVkbYvLVy8zPKba7D30cYzsc9fSveP2abGHXPiX4Z069dTCdRTO7jIHavLvFPwq8WeCdTs7u90ueXSdQUSWOoxpvh"
    b"nXGTyvQjuDivoH9iz4ZR+NvF815cXM1v/YirdoYvvGTdx+FdsKl9DyJ0eU9q/wCCiesyw614HTS5zG9m0kkeDym0AcVc/ZP0a48Y"
    b"zP8AEzWNbvdQ1e3U2qpPKWVYyO46DFdr8VPhDp/xT+IOnR+JYWlsbTSZTHKDgrKeMj1NY3w1/Zu8a/DDxVbaronjt5fD4lMs9iCV"
    b"yvofWt0mlcz2Z8p/tV3xj+PfieWS2aFZfJUK+QZAF+/9K8VlxPFIIxx6elfWP7f+hWv/AAlPhnXbdALi9WWGbAAyqjIzXynZxeTp"
    b"19dOuNh2jNYVd7mU43dzpfh9f+Zot3pbP+8tZsgZ7GttLIPIUwXY8ke1cL8MnuLnxVFYwB3e8bYsa9ZG7Cvvv4P/ALElxrNh/wAJ"
    b"N8StfGgaW6h2jdAsm3qQST8vtUxSerCOFlWdonyhEWXbDbMFYHBYkcfhXX2Ci5sfsEkgYyKRkrgk19u6Z4G/ZJ8AxpDpnhq48T3k"
    b"Py+YwLgnuSTxV7U/+FI+L7RdL1H4OrYW6blhuYZQjx5/i+XnsKcq1KOjZ2xyau1zRRznwn2H4daIkbFhHBsORyCDgiuq2npWf4b0"
    b"XTvC+kro9nqa3UEMj+VI3BCE/KD9B3rQa4tc/wCvj/76FeDVnGU9D3qNGcIJMTY56MRT1Qr1amm4tB0uI/8AvqhLyyzj7VF/31UM"
    b"r2chxU96NnGRTJdQsVxuu4vb5hTRqenDg3cf/fVASixbiIfZ5AzcFTXhqrjxNIWOT544PfmvbLnVdNSJibuL7p/irxRJY5PEzFRw"
    b"9xwfxqJPodNNaHvFvHmCL5sfIOv0qVEJO0N1psOFtYflPCClDHdWyfQ5amkhyxIG/eN0rzb4ufESDwrp7abpjltSuBiNQeVXuxro"
    b"fH/jWz8FaLNfykvORthiB5LH+lfKmsapqOu6nLquoStJPOxJJOcD0HtVxSvc7MPQU3dlV5p7u9+0XLmSR33MT1JzXrfhpGHjPwuP"
    b"LP8AqiSM8ivKLO1klvIozn74Nex6fCtl8RvDMDSgYtN556D3rWVrHXjeSFO0T3TYC55HXvSGMDnjmojdQMx/epkn+8KcJYf+e8f/"
    b"AH0K51ueTuS+XHxk9fSgKgJB6U1ZImbakyOfY0pyOtKTdwDaMdRXLfEfH/CLzjAJOO1dRya5n4jIT4ZmOOARmpk9B0/iON+Fi51n"
    b"HT5Onc16/tKcbSB7mvE/h/rFro+rtcX8yRxlMBicEGvST4+8Nk/PqAPHUGlBKxrVTZ0Lk9B3pBGT9K58+P8Awt0OpD8qcnxA8LqS"
    b"BqAOfSmZxp6G6wKng09FwcE1zVx8Q/DIODc4A71CnxJ8Mr832pyAP7tNtJoag9jqNQ0q31mwuNNvEV4biJo3DDqCK/Lr4n+FZvhT"
    b"8Wr/AEiFHjht7n7Vblv7pbOK/SOP4l+GmGFuWGfUV8c/tu2Wlajq+jeNNLDF5Abe44446GuihO7aM6lNpXPSPjx4/i1z9l+x1K1n"
    b"Ej33lWsgB5LYHFfF32aWKRoZk2soUbSPaukvviPrN/8AD2DwRJCj2kdys6yZ5Xb0GKwLvU2vb57tY+ZNuR6HGK6FHXQ5m9dSncxP"
    b"bq7sM4U9fpX6L/scQNF8C9NZ2JMkpIzX5636eZasxXgr/Svsz4Z/GLRvhl+zxpshkD3gUiNMcFscUqiurF0tDmP28vH51CHTvh1p"
    b"VyvmecJbjYfmBzwK9+/Zx8IN4L+EejadLHsnuEFxKD1+YV8JeF5tR+K3xlh1fxDK8yG4F1O3UBQcha/QKx+Jfhy0s4bW3jkCQoEC"
    b"hegArmqS5Y2NqcHLU7Uxlm4AxSrHj61xj/FfQVPMEx+gqNvi1oWMi2m/KsW0aezkzt5oI5UKSIjA9mANeC/Er4OeG9f1qW9+wIjv"
    b"/FGuMV6CPitobDcYrhT/ALtY118Q9Av7llZmQk9WWnz9hKDjozxS5+A81o2/SdYuoGA4Bc4FYGreH/iN4YlSGO+ivkc/KGX5x+Nf"
    b"RsWtaHckIt/EWboKyPFFvaXmpab5UkUoEgDBcZIqo4iSYnSR43pnxD+JnhJkeaw1K37h7aRtv5V6h4R/bO8baN5Vrd6os6KcGK9i"
    b"wf8AvquxuvD9vIfLES7QOAQCK5/U/hz4d1Esl3pltJnr8ozXTDFyiZvDKR3b/tk2HiLw7daTqOkRJPcIEEkUo29a9Q8HfG74XeIf"
    b"C1lpl7q0cc9vGFeGX5cn1r49174KeHLeGS5t/NtggLfIxxXASx3mkQMBePJGpKjJ5xW0swUFc554dI+w/i9Pp8+mTXPh/wAXabbu"
    b"33YQ4JfPQCvh7xjo2s3/AIrl0+bUkmupAX4fKgfWoNQ8R3DEWwM4ZjgMWJA/wrnL20ujd/axevC2PvFufzrlnmCrOzM3Sa2Ida0r"
    b"VLMww3zgxtJgc8cV9K/s1+DbHxxqaWeoatH5NkqsiFgMmvl3xFrlxqEMFhuLiA4VxzXs/wCzR4r8MeEdZS/8S6s1syn5ATw31reh"
    b"KLYpXSPuHxhpPiODwtfaLB4Zt7rTRbMILgYLowHcV8E6lpF9pj351BGb7QXVhIuNnPav0JX45+B5/DSjQ9atb+4kT5YlcYPsRXxV"
    b"+1J41ll1GOJvD8dpIwLq8OMMPwrtrRi4XRgr8x4popg0e83WoXzA3UjNeueEfi1PpujX0MurPFcRIxt0BIAbHavny2v7u7uy8G5W"
    b"b1reRxC6+cV3N97614TrTpT0NmtDU1DW9e8T339p6q7zzM+WbB9e9fX37Onh3UR9iCRT2xZFkjuSCUY919q8B+CC2N14pi0vUra3"
    b"ls5hucTEAce9fpJ8OLjwmvhe2s9OFqsVtxsUg4NehhnKr7zM5RSOts0nW2jEuN2Bn64qwAc8VX+3WmP3cyYHowNNXUbb732iPH+8"
    b"K9eKsjFstODxg4qMuQe1ZOueKdH0OybUNRvY44EOCxYcVxFz8f8A4aWt1Ha3OvwRGQ4DM3GavQi72PT45QGyxFfGnwfca3+3N481"
    b"gMZP7PsxEp7DNfStr8VfAV9ps+pWniazeCFTucOOtfLX7Jer6dfftF/EzxEs++3ujiKQDIIzR5GsU0tT7XW4buacLojscVjf27pb"
    b"OQtx+YNOGr2DHC3K/nihIybZr/aCw5o84+lZY1O0JAE6c/7QqUXsBHE6f99VY72LplPrTTOR1qqLpSflcH8ap6lrem6aEa9voYfM"
    b"IUF3AyalqxLiXryM3iRgMRtkDH3Fcfqth/wn3iKWzR2NraXC28gU8BV610/26FomkhnjcbcgqwOa5b4QXXmRa/eucNPqDkD0xx1p"
    b"xeptTdtDc1Lw5aJAbWG3SOBeFx3A6V55rcj+BPDPia4sQon1KMRb8dFx1r1i8Y3B3SDvXmPxc0/U73QbhNHSMytGYyjjKlT3+ord"
    b"O5oWPgnpMNp4UtroqA9yFkkc8ls962PEHibUPEGsP4T8M3DRo2EubkDBIHVQfSvP/Bni680zwr4b0BoXW9unlikUHnbHxu/XpXov"
    b"w2skt4b7UriMGV5n+Yjn8KmWhR0vhLwhYaAq2FopdpG8ydmOSx7Amuk1i7SC3lVnypXywB1LHjArN0i8BFxeSHncEjz696XS7eXW"
    b"ro6pOcWtsx8vdwGbux+lZ3uFzH+H3wi8BfDeW51rRfCelaff3kjXNxcRWqmZ3Ylid55zkmuvllkdfNvi7QhjhQSSw/z2psmpoFMk"
    b"Eqskf35W5UewHc0yxW8uZPtDxNEX/wCWs3Vh2wvap21YkW4muXBY4tYc4RF+8/4U+W4hhA+0PtA4A6lj9KcEa3DSyybAucyyHr9K"
    b"oxSXN6ztYIqg8G6kHI+gpDsPl1KzgdWvJFtI25UynaT+FVbvxj4Vs1IbVYZZP7kfzMajk0OxaXy76FtRkc8zSjC59vSiDwzpMMhk"
    b"g0+CJ1b+6DirUU9xXKv/AAlmnTosoF9bFm4bysjHuPSpDq91dj/RtcglzwEkgxn61rixn270liU9MGENVWWy1eQnyYLKYDt5e3NH"
    b"uiKDW9yUzNYJGT/y1tl3KfqKwNf8DWGs2ZdLGOK5U7lnWPadw9Vz/Wt+bU73TC0V7ZS2aEYDxHeo96xL3w5d6qHvrLxfM7kZWMtt"
    b"VT7gVcWBzVheXunTLpOszNPCQUUuOcYwRn09qzdS025sjJpz3Akh2tJbN3Ckfd/WtDVr97ZRpvjKFUkUgQXkXCj/AHv8aqzYktlt"
    b"pJ0ldMSRyI2QyjnrVDT1OF/s557/AM9yzCWIQyiM/vZGBwqj0HJzXzL+3hObDxB4LhWNY1tbO58nb2YvHv57/wANfUuqX9zoN2za"
    b"fpMt5czsfJ2f8swerfzr5G/b9uf+J54GjlQpPBpdw0ykk43OnX3+U1zYt2psJO53H7JHiDSdUgaP4h3dndxSwOqQ3EgYEZ4GD396"
    b"+z/DOvWOqafH/ZNt5NtGTHGoHAA44r8pf2cRH4i+JNhujuDpkDiC7jjbB2MMBh+Nfq74e0PT9B0q3s9MkZ7cIGiZjliPf3rkoNaH"
    b"PUNC6i1Y82lzGvsy1dtfP8pftBHmY+bHrVbziOpJNP8AtA967XEzT6F0Ee1DN7iqJuPQmjz/AFzS5dC72Vy8GwO1MZ+DVbzhx81I"
    b"0y9jT5dAuWA2e9IWGOtVvPIzikMzZ60lEvmJ3YZxQGGKqlznOTSbzngmnykczeha3DKe7D+dfmL+2jbq/wC0b4seMjmWPdj12DNf"
    b"pkrkFTnkEV+av7bEUNj+0T4jSxdnEohllyOkhQZH8qexrB2R4Fb6rGkQVJNuPWrdr4gypQT9DyM1x09uRD5gcknJA9KqCWeGPejY"
    b"PWvDjFFb7ndavrk99IjLjbGm0YFXfCXirVNP1K3WCf5oZNwBHANedW+rzPy7n8q2tI1JIJPtAPzH1FJ2i9APuPwP+0J8QJLaGyi1"
    b"KI4XBaRfkAHHWuruv2iPGlpc/YIdbsZZ84b91kKfavjLSPGuoWwV1lDBRwvY1u6B4m1W41F9Uu543Gf9XjHfjFbxre7oyoQV7s+t"
    b"YfjZ8Q5kWNNYtPNIxjy+PxJqld/En4kaz5luPF6xyJ/rGRAFVe+K8/8ACsd1qsKXkyNzhiSdsYHp71vpo1ybmS52xmI8BycIP8RW"
    b"sajaG4aux0ll468c2afZ7fxlJPbhfmeRcM59M14Z8dNR8b+Y/iE5vLCbJuZUyXVsfeYfgORXqCabdeSVWVdgbHmHhc+1OTRbhoJI"
    b"LvBhlUqTMcBgeCBn/Csqt56M0pTdJ3SPjjw7qy6pNNcXbqJeVRieorn9ct4DPdLKod5CcMe3uK+g/Gv7MBuoZdW8Fu9tNgsLec/J"
    b"J1JKt2+lfPXiHQfEHhy6ez1/S7i1mQ4O4ZBHqD0xXLGm4PQ7J13VjZntXwl+JdxF4Cv/AIdapbQX1q1nKbWSYgmFivTmvJfht448"
    b"U/DnWrt/DGtS2MkkpSTaPvBTxWX4d1d7CZo2kI3jGap3yvZ6w8x4Erbhj3rtpT1PHxcXBXR9AR/tj/FLw9qkGsXNtZah5KlXEyYE"
    b"i/TtXq+j/wDBQ34d32m/8Tzwpe2d75YJijYeWW7jNfF+oSvdW4TqBXPy2elzoftMIZvyrtVd2seSptnqHx++OD/GbxaurQWQtNL0"
    b"qB0tE3biWPc+9eTahNJF4VaR/vXE30zVkWCtarZ2SACSQJge9VfFpLXdp4ct1GLKPzJznjce1ZTm2WpXKvgbX5fCPiHTvFEMQkk0"
    b"64WdEPQlTnFfoF4Q/aA8RfHvR49Z1S/YQwYgGnx/LFFgddo+8T71+fT20VtpxlKjA4H1rr/gZ8XT8NfEkhvAx0u8G2dOTtP94D1r"
    b"jrqUotRPdyirClVTmtD9AbbW9LtsRyoyDodtbNp4lt1bFqw9i1fM0fxu0HUyX0+7WVM5B9u1bdn8T7V9ubg4/WvAnTq31Z939ZoO"
    b"Non0T59lrCGC7uZoS3QxtjmuX1nwZ4otC9xYXUt1bFvlKMcgZ71xOnfEi1jMbRv5vqDivQNE+JNoYUJlCHI+UjjnvUwlbRnLVpRn"
    b"qjCHh3xo5GyC8P4kVInhXxq4z9nugR1y1eoWmrR6jEsltd5LDPDYpZpdRQZE0hHsa6ElI86dOUHqjyxfCPjWbINtdfL6saX/AIQn"
    b"xr/z73H/AH1Xph1DUm48+Q/iaZ9t1TOPOfnpyatQOSU9TzZvA3jNky0EwA65esiwtprfXIbeRsyRygNjnnNetXl7qZgkVpmxtPU+"
    b"1eKpNPH4jYh2H77196hx96xrB3R9LxfNawhQflRc8VD5gS88lvvEZFYNhc6pJbRGKVuUA9q57VNd1fTvENtaGY5nVlAPc47V0Rjq"
    b"YNXmeO/H7xjqF/4sewsFWSCxwhXqN1cJpcuv6ko8u0hRezMepqz4re7Oval9rDCZrlywxjPNRaPLfSuLe3DF3O0ADkmtnGy0PbpY"
    b"aKp3Oh8JeEPFviPWk0238tCTzIpyFrorzwH4m0/x5Z6DLrTG9lTEc7dQvpXpfww8J3fh/TPt1wHS9nUEnHQYrl9fa7b4vaY4d2fb"
    b"nJJzmoZ5OKd3ZGofg941Y7JPG1wF7haYPgz4v3YXxrd7fUvzXpTHUwxH2lwPamt/ai9Z3xjrmk1c51otTD8CfD7WPC9/Jd6l4gub"
    b"5GXAjc8Z9a71ix42j2rnCNRf/l7lX8OtIU1IHH2yX88VFrC5jo1GTjHSuc+I4P8Awjc6sB0zxTlivxy15Jn2Fcz8Rlv/APhHpAkt"
    b"w4JByeKiVloa05JPU47w/wCG5/Elz9mtHjEmMnfXUL8ItXQZa9gU9OK5v4Z/apdUkAMq5X+EHNerG3vGX5bm8Xj+7SikazlocW3w"
    b"m1fdk30H5VKnwmvtuW1GLPpiuuFndk/6+6b68U4WUu8BnuOfUmhxIUjkP+FS3p638dL/AMKkuycNqyAeoxXZNp7kcNN+dQNp0hbc"
    b"PtOe+G61Thcr2ljlx8IpGPya1GG964r4zfAP+3/AV+rapFNcW8bSxgHowGQK9hXTXwQ0c5J45NLJocE8MkM1vKwkjKMCScgjvV0l"
    b"yO5lOTkflNaBo3ksp0w0LGN1PZgcGpNOQSyyQMu0huK9B+N3gGTwP8WtQ0u3iMdtdAXUKnsCeRXMw6YttK1zLgM3Su9SutDkerId"
    b"Ss5xphaBC3QE47V3vj2FdN+EPhuRbsN5xIMYP3eO9UdAENzoNzbylXkdgFyOlY3juW5XS4dHlkLIm3y09CTikxrQ+g/2SfhFYal4"
    b"HufFt7d/Zrq/mKgyDog6Yr3hfhlpcYJm8RoR0+UdKh+B3hQ6L8K9CtJLZd5gErDscgV2w0X5dwsIh755/nXFX1Z0052RyMnw40RS"
    b"N3iNTnpx2qP/AIV1oobJ14/lXbQ6K+craW//AALFSnSZlGPs1t9ayjBLcv20o7HBTfD/AMP9H16VfUqtczqvgSwjl/0TXDJ6Bkr2"
    b"L+y7oAMsdv8AkKxLywvBcNhbcDPZRz+lDSK9pfc8Zn8M6pbMfJiecDpsBqvoo1Cx8SWUt/aXEaCTGHB5+le3JaagoAVo0HoAK5jx"
    b"da3X9paWXkDEzYBPahRW5Snc2m1i3Kkpa3H0KVy2ieJnu/E2pRx2sskcAA29SPwrsp7W88lmefB28j8K858AeHr3/hLdW1F72Rdz"
    b"FQoOQR61SaREk3saHxA1y5g0GVotMmQt13L2r5z1TVXKOJCzbiTivoj4pQ6pFpE0dlPJM4GTkZAHpXyn4ltdajkbznZN7ZGB3rCa"
    b"ujmm31Ib7xLariKOxZm7t3Nct4j1y5unjiaOSMOQM+oq80d1GjJOCHxnJFcjNr80M8sUx8w9MkZAoo003qjCbZ0Nhq0VhHLG1qZg"
    b"BjOM4FOtbwXjNNbqwXHArO0m9jvra6VGEblSOat2F29rarbGD5l4Z8dRXY3yK5FtDf8ABfjbU9A8QRL58ltEzf64cgn3FXvHPjXW"
    b"9evprie4S7GcKXP8q562ltGkw8QJPem63HIslu01q6JIQFfswp/W2lZmbSuUrW7ngZpzEPMP8IqDU729M4kjbsO/Q1qSm2jeOUxj"
    b"cp6+1T282iGZ2vLMyvIQyHOAtZKrGo9h37E3hTVNVur1LGeR0kbHlbSVJP1r6F8AeKPiJpU0MUFlqsVrG4WfYzEyL6isD4W6b8PP"
    b"EuqWNvqdlLDKxUC5/hDDpkjpX09p3izR9G0ySDQ2t5brTJxHPEyBiyj+IV6mGhZaGcrs7X4c+Mfh2un/ANo6xdaxpEgUNL/abskb"
    b"n1BPaumk+NHwIQFpfG2iuFznF6vaszVPFfhvxx8LtQvbnRopYVgMckZjXIbHOK/PDxx8KNNudch1Pw9pZSMvukRgduM9K9FvlRio"
    b"3Z9yeIvir8NPGFpqNjo+o2eo2LjbG0Uu5VPbPvXyh8Vr3SV8RWosbEqEjMcw52n+6wrvvBniHwF4d8HXGm6tokNmDgKsCgEvjrxX"
    b"i/xA8YWuuatFHpG0W8cgBB4JWsKlZIpQsyzp/i3VNL0aaxWJkt03EjGfMHrXrn7BXjbQNN8U+KtO1CFVuNSKyRM38GO1eJabpesa"
    b"9fXi6Gz3VtaoN6jkqxFUPhxq134A8YXuqXD+RPbS/MrcZ5qKdVrVmzirH6U+JPjl8KPDguINU8Q6Tb3sCM32e4lVHOO2Ca8s0v8A"
    b"bB+Hus6raW1rYxyW08nlyPHzs5618jfEVNN+L2oXHirUfCYnunUIJQhIAHcVzPgO/tfB2sxWtlbJGrybAsgz5ZPGa1ddGXIj78+M"
    b"3xS0/wAK6FY+M/C8AvdPjnC3YU/w1pfCr47+APidG0dnFcQXSgf6OT8xHrXzl8RfGfh6XwPpvgi3vG+0zy+fcAchuOlZnwOvNN8F"
    b"+M7bX9QeaIIdgjWMncp7mtIT5tCZQPtbxB4i8J6Bp8moaxLqMUCqT+7zn8K+GP2gfjRba3rLaZ4Z1rUjao25S7MrLX6BSPYeJ/D4"
    b"aKK3uIZ4t8W5QRkjjivhL4qfDWb4d6vqWseNEtLi412R0s12hfJUngge1a1I3joZQfval79iX4u+K7/4523gfU/Et5e2OqadcoYb"
    b"mTcoZFynXtkngV9sfDyG3sp9b0+CNUEVy0uAem5jwfevgD4K2ngv4W/Gb4fazaeJF1HUZNTSO5ijI5WUMChboAB29zX3R4Ku5P8A"
    b"hL/EMSI8UMrPKiE8L8wOM9+ornpSadmdCtfQ7ueY5K8CsDV1SVGDjIxzWhLOd5ANZ9826Mg85rsp36lHjvigvpXizSr+3TMVtIfl"
    b"6AbjzXp3hLXY/wCyrgrICOXPNcN410sXsLRYKnPysOoNYPhHxFe2l22m3LAspEM5zjI6BgPetKi5hn0BBdPcadaWkB+a6baCD93d"
    b"1P4Ctu2jj1G3+1XEzRaTafuooI+DMV4yfxrzvR9ZeKVYHkG+JXjAHYkYFekaPayXVlY2ojby7dFLADgt71i42QbGppemG7K3l1Cs"
    b"MCf8e1r/AHR/eb1Na8sxUgLGHI4A9KR02R5dSwAztQjJrHuYvEGpFre2kXT4m/jI3SEH0rD4ndhcmvwzHzbiNrl8YWCM9D6msK/0"
    b"7xNqrlrq7GmWycKsZ6ip4PBF1ZOZbfXbzzGOWLuBmriabeo6w3upi4UniNmBNaq3QNbFGwtL/Tc+VrEt2mM4kO5c1s2J1C4Aa8tk"
    b"TP3TEc5oNtZWSsHKQxjrzxWTrN94gukNr4ctkSMjAuzICT7KBT32EdO8UuzagJI/Oq81leyrtF2YB+tee/8ACOeOZHJn16SFByxL"
    b"c5/Cpv8AhEdZkUyXXiK42Y5dpSFAo5Guo7HVzjTtOUm81tHZvlKyuuDWeLPTLmXNhPCHfsrcH8q5tNE8H2sb3Oo6i120OSzHLD8C"
    b"apt4tEpOneAND8osMNczjt3Iz0+tUk0I6vVfDltcWMkGrWaSqRk4Gf8A9VePaxHH4H1tRHPJNod4OUZstbsDyR3H071sP4jstCmm"
    b"km1jUNZ1YcGO0YmBG9G7Gs688SnXYpLfW9DgCy/KZbeHbIv58GqQ0h928aSR6jbPHLAYt6MPl3g9B9favhv9vKYXvxA0O1dl8xdF"
    b"V2wfuszk4r7RjtTphgiW4FxZQMZYJMZwSRkFfXjpXwt+3VcvN8XtPtUAVk02DzD0O1ixBx261zYz+ED2PE/h9qGreFtVzpWoPBPM"
    b"oTMbYJO7j+dfqr8EPFGqXHgmxt/EImNykSsruCdwIr8mbHTrgagHS72mJdySg8FgQa+7/wBjr416z4mtrvwh4h1I+dE221Zk/wCW"
    b"Y9T2rhw9lJNnPUPrhvEWng/Mzj/gBpP+Ej03/no//fBqrHb3zDK3SMo7lBQYrzPFwn/fAr1FZrQxuW/+Ei0zu8n4IaT/AISPS+QW"
    b"mGPVOMVVEd8D/rUP0UCniG6IIco3uQKaQXuyX/hJNM6CZ/xQ0h8Rab3lb/vk0JBdnjfCPqgNIbS6PSaHPulBTuI3iTTh0eQ/RSaT"
    b"/hJdP/6a/wDfs077LejpPCM/3VA/pThb32OZl/IUrC5mMXxLp/fzf++DS/8ACS2IIHlyfXBpRDfkcSp+Kjj9KUQX/eeP/vgf4UdA"
    b"uDeIbBlyhk/FSK/O/wDbLnik+P8Ar9zao5S4SCU+ZwclAD/Kv0TMFyuzdKjZYZwor88P2v7ae3+PXiBNTdST5TQ4GP3Wz5f60jek"
    b"7o+X5lSSLfGeMVz1zNMshARtoPT1rSsr2EhEkYKe4NS3Mlrc5VcKAcbq+eV4mjsyC1kt5QE+UN3FbEdnAmxlYHdyK5ptMBufOjkI"
    b"B4HNX3VrOAPHIcgYOT1pfEVax06SXEQDwYIArQ8N388msQRTzMiFxxniuS0vVpcqsjk7iK9O8LeGXuo01aG7tYSnzATDO6r5UKL1"
    b"PpLwTBssRcRXHmxKgwZmxGh9QO5rqD86+fGTJjrNP8sS/wC6veuA+G13qzxIuqRxFU/1bv8A6pfoO9eg+WZS9xKTNs/5aTtsjX6L"
    b"XVCxvrYcgUr5ok8wjG6ab5UX/dWjzoF3XDyglRn7TdDCj/dFVXvpTIZLRBcuPlWWVcQx/QU2PTrrVHE08wmwfmmlOIl+gptDOX1T"
    b"xvdNqq28CPdW6kB5pSVUewA64rotV8O6H4r00Jqmnw3duyfPJdxhQoPoeuKXUfDunpexw2apezcOZf8Almn+NamUkZIm33s0Yx6R"
    b"p/SpcbjTseF+L/2XNB1rEvgq8mspiDteSM+Szdvwr598ZeGrzwtq/wDYOrSRveWcirIUOVY+o9q+957y7llFqt0ZXbpHFjaBg8Zr"
    b"5J/aa0X7L8QoL1WT/SoVbCDoV459TTjGzucmMfuHlN3GBbkk4xWFPbCTDq2FJ5HtXUSxtFfPFMv7uVAwJ7ZFZF3YvYqyBd6E5DVu"
    b"1ZHg8yuXrC4sdH02TVXUM9uCUB7t2rgLGaS+uLm+m3bp5CTn610epr9o0p7LkeYyk/QVZt9BsYLKOG3lDSsoyCcYoavqjRS10Ofv"
    b"4RcNFar90Lkr7+tYN5bxxuUjX8a7S+05NKgeWV1a5dSsYU5471hRwKWkaZD8o71DjodEaji9DJsmvLR/9HnePcRyvFdv4f8AH80c"
    b"ixamSQMAyg4x9RXLyRAQfaAO+FqKKBR2+961hKipHfDGyhazPf8ATNdjmgja2vF+YAj5vXp+NdBYeLb+3X91cbwpwecgVwXwMjju"
    b"PElha3iI0Rl5DpuUDjqO9fXknwd+HfiQLcpaLbTMMyPbYQsT7dK8etQtOx9DhswlKKsebaF8ULq0RFeZ0x6civR/DHx3CsLe9cPG"
    b"OASOayb/APZilZ9/h3xUIUPRLmMSfqMVlTfs1/EaKT9xqWnXEf8AeDGMn8DmoVNp6HbHFxn8SPobwr4l0TxXCLjT7mHzAPmRiFI/"
    b"A/SuoGlSnkKpzXyjb+Afij8Obgan9lluYowGle2besfpn179BXpXhb45pPbCHWL+KB0AyWIUj2IraLdrMznQozfMmeuXGkF4ybm3"
    b"+XpkjrXimpeFNYs/Es5Gk3W0z5B2jGM9q9L0D4xaBLiG61KBw5+RmwR+efpWza+I7LW5Xks9QhlAHAVxx+FQ1qVCgo7DNNiSO1iQ"
    b"x4O0Aj8K8j+L2svovjXw9dL9xHOc9D7GvW5NSUvISwOwgHFfP37QGpLLrmmInOMtj3raDuZQp3q2K/xe8Kt9qj8WWUfmWl/GrMyj"
    b"IVu9dP8ABr4WoYYvEmpKCpAMK9c+9VPhn420zWdHbwZ4mkRYpFKxPJ0B7c9q7zQNa/4Qx10rUlZ9OBxBLGNwGfcVp71jrrVZxXIe"
    b"g+URGEAUbRxxXkWvRxt8YtKLAAiI5wK9ZguYruJJoJAyMMgqc5ryPxE2PjLpK56xkUku5487812euk4GMD8qccdhTC27vnFJvxxS"
    b"5kgauhxIycjmm4T/AJ5qfqKcCCOaQkdqV0x20DBGAvArmPiQWHhuQsxzmulPWub+IcYk8Mz5OfSsprUUPiON+E4/4m7MoP3DXrQk"
    b"/vEkema8m+FCMNWZQf4DgV60YSQDjn0pU02jaorII3RSc7hnpilfBGTR5QHTrTSpI61clbYxi7oY3XpxQMCnbPagqe/ekm0MFfDZ"
    b"PNPjZixA4yOaiVST0p6rhsNnFF9RHx/+274QltPEGj+OrdSYnT7NNjoPQ18zapqD+UAOdvSvu39sLSZL74P3k8cQeSzlWXjsM818"
    b"GmM3doXTqVH5Yrtpu6OaejINO8TnSGKSRNIrsMqp79q6W0t5vFPijQbKZMtd3keQf7mea5jTtJmvbyJoo9zRtkj6V6l8ANGTxZ8b"
    b"9IsmkUQ6cTOxLAZx2HrWr2Jim3qfofYWcNhpFjYxAIlvAkYwOvAqypTgNjP0pZCuNhzgdhQiKBnBrz5/EdSsiRQgHAHPpTeGwCOB"
    b"SgEDIHBpGLAEinJKxSuEhCg+lc7cf69uO/Ga3pA5GTj6GsOfi4Ykjkmpa90SXvXIXaJFDTPt5wCTXMeLnD3ujxkgkXGTim/EtdRO"
    b"hRPpu/zFnUnYCTiuavJroeJ9IjuS+zy1OD61TjoWm27Hp14B5L9D8p/lXOeFoEj1W5RCNpBJIroJ2DQyY6mM4/KuF+Gt9Jd6nqKT"
    b"sd8EjLUJFamz40kS30i4YAMWjK8181+J9W8NW+nhbx1eZSdqZ6H3r1v40XGrTrJYWLyRxbCWccDFeR6B8Db3xZZvrGq6n5cCgsqg"
    b"8tSd9jCerPE9bvr+6unktZxDCH6EdvSsPUVg8to4ljcP98gc19O+IfgHo0/hWO7trqJXg4J3jJ/3q45vCXgbwhpxm1B4JF4DMxBP"
    b"viuiiYSjY8G0zV9K0++XcpMgOCB3robfVVudVMY02Vgy7lVBnmrHiOLwfYeM9N1Xw+kc1pLL5ckTgfeJ44r13RvDNvoXjfT7q7gg"
    b"Q3duZnXAwq44redNNXElc8Vmv57W6adYth6eXIMHFbZ8SnUrSC2nhUx2yfICO9XPiRJpE/iS7KMhVifLK4wTmqXw50fSfFWvQ+G5"
    b"tTjs5JT8srnCgVzqPtHyoznGzM5LqG7ZlZwhXpkda1dAOj22rQnxFau1mR8zKp6V7r4l/ZhvJNOj1PQbi2u7WEBXaM/eb14pfCnw"
    b"8n0XRruLxd4VNzYxbv8AS1T7vpW0MBODuYJroY2jXHhLRLSXUPCV6t1byHDwOcGM9iPevUPCvhK88SabHrmga0keo+STcW7tzIo/"
    b"rXzzrOhSWc93f+GIHew80FmUY2/UVteD/G134b1iDUkv5IhANxQOQHPoa7KcnDRjaurn1NoXxRtPDfg640W6sARvb7QO/vXFan44"
    b"8K+JwtppWnvbyf3D1esu6+M/hrxlpd1K2l2mlXMEZLAH/j4bHX8a81034taRaaPdbtIjj1dJd1vcgcIuegrrc1bUyNX4mahFptk3"
    b"2W2w4B3p6e9fPc2pTGV5ix3O2Tg16d8Sfi5b+KLAWUVjGshQb5lGGJ968nCNNAZo1LhTyRXBVfM9DVbHt/7NuqXf/CQ30e9hFKgL"
    b"+5rB8e203iD4o6xb2ZWNEIZhnAIHWuI8J/ETxB4GlmuNCiiZ5RhhKM1St/Feta34gn1WdtlxdH97t4yO9aRklGw3F7nucHxZjsvD"
    b"dj4f8PaXG1zYkrM4HMg9DXlGr3V3PrUmo3qG3S4cyHsEpPDniaDQdfe5WLzY3Xy8N0Bq9c6VrHjC9XT7O2YSTEug9qdubVEXtuT6"
    b"DrshvY9U1K582KBgYw5++o7V9NfD74keHvFltbabJo0VldXJ8iOVQCGHQD2NfPWk/DvxBaRxC9s1MMEmyVXHJHqKi0/xHeeBfGJu"
    b"bR/tNhZSrIsTjG0iqheLuwlqfp78LfCk3hPSvsuo6k8rSneEY52D0rwb42/AzV/H3jP/AISbx/42trPQLdsQW0jhW2Z6VyVj+0F4"
    b"x8ba3pOv+D5mjgsowl9E2drewHf617Z460TwprvgxPHHxCgd/Li3x24chS2OBjvXpppx1OaUbM+avE3hT4P6R4gtbn4f2pY6dLFK"
    b"k4U7d6HJbd6f4V9reFb2LVdLsPE1mVMWpWyzKynghsd/qK/PT4n/ABkXxLF/Y3hvRYdFsoR5X7lAHlAPBJ7f/Xr6l/Yi+IK+NvhD"
    b"e+FLu6Muo+EJvIZP4hA+SjZ7jO4e2K4faL2lkdEUfQ8StIdxNRzW7PnGT2FFs7PaBd2CByaviBbGwa5um2ZTavG4knpx3r0Is0OJ"
    b"1zS5JoJWOPkya8L+Jd1f+F3j8R2W5pLJhI0Y48+Pd8yH1r1/4kfFv4WfCvQJNU+I/jjTNKZwzC0aQNdSkf3YxknP9a+Gviz+3r8O"
    b"Ndiax8I+FdZ1BGYhp5lWBdvYjknPtiq5rbj5T7o8K+ItM1BLHxnYxreWN7ZC8SPOCAFG5fqDxXoPhWTxP8RgNR1G7n0vTIyVht7Z"
    b"tjP0+8RXyD+xt8dfDPxg8B3HhGKCLSdf8MzTM1iXz9psZip8xCehUg5+or7X8N3mqDw9A+k21vBFGdg875SPfFT8WwjZh8HaPaOq"
    b"2015DN1DiZmb8c8VFf6/pGhQtYSa0XnckNI5LFK5Xxb45vPDtmZdV8c6HpCYwN7h5G9dqA5Y+wrhh4y+IGuKH0K1stRsWyY7m/0/"
    b"yC3/AAE84pKm+pFzuV+2fajfaV4xi1LJJFtJPtwPQCtCHxjZs8lreeHbm3vkQ7Sz/I30NcRpNr4o1BXbWrHw2FC7ybaB1cMP4cg9"
    b"a6KJI5LKKxluADJ82XPKD0yabiUnYltvHeiQboorPUjcOcG2Y+YjN/hWnZJcFRPHYQ2+o3LboreNztRf7zehqjBcaZoZgj8mN2Ay"
    b"rnGevXNE+uWlgLi5S6jxL/rG6lfTFPlJcma11rVh4TRW1TVJtQvHPEKDIyen4Vg3l3qeuRnUvFDyRWhYiDTYPlMhzwGqhPqcUeqj"
    b"EhZ5IFaJPLJBP97NXrXxMtwwS7g/er/fGD+BNPltqNMbFoOoag+7WY002wH3LWPkgDpk1LPBDeM+naeTa6TEB5rrxLO3dM9hSnXL"
    b"WV3ZpSMnnzHFZmo+L9Cs5Vju9YsoWPRWnQE/QZ5oSA0nGlaRbCG30VNoHypDGM4+vc1zWseLRYRulrpkMsw+6LpRHCvpukPAqtcf"
    b"FPwnG5EetCTacZiglkH5qpFUb/4j+ErhRY6lqUfk3PRLiymRW9zvQCmgMcfEdrZxa+LfBtpp0F3Jth1HTbrzrcOf7/8AdzXw/wDt"
    b"ztCfjNHPB8wutItWRh6AEV9seJfDtvqGlXr+GdQgvNLdMTWsDq6xsR1UD04NfBv7Zs94/jLw3MFZCNKSEOTksEbGa5sZFyp6DseI"
    b"pJcqnkhm5bH4mvYPgN8TtT+HPi+3mis2aK5QQXEmzOBmvF7q+m0zT7a/Yq7SzMvl9WUgdTX19+xxqPwl1m3ay8VNbnXZHxFFNjBB"
    b"9M9a8ulBtmFRaWZ9u+APEMHiPw5balaXBkR1GGzXQZNc/wCE/Cek+FFmTRPMjtbk7xCX3Kh/2a6HFetSi0jksxUPHNP3Y70wDFFb"
    b"FrREiyYNO805z79KiXrTqkdx/mkHrSeYT3qM9aAcUmBMj46mkMhz1qLdijdSsA9pCMYPSvgL9uCC+uPj3fPb7Qg0+0Xp1O0199oN"
    b"7gepxXwL+2FeNqvxx1R7aNwLa3gt2yOrKDk/rVJKxtS1R8P6qTaXrW1zhJwAxVT0z60+O/8AMgAcgY9Ky9XUyyyXBkaSZzl2J5NY"
    b"5vJogybiCRxXiOMWbeZ1z37YG3jjFWYLzz4tj/wj865K21ORVG8k1eh1MsQixkt7GpcLAjo4lckFCQe2O1egfDWXztSFjqd0EVsb"
    b"XkfCivOLC+G5RKNpregmYESo27sprPYE7O59k+B2vdMQzWNvHfwn5VuZT+7X3A9a7aCI6jmY77tozl5JTshj/DvXxdZ/FDxjpdil"
    b"jBqchhj5WHoufWlv/wBof4jSQpaSX0fkRn/Vr8oOPXFaxlFHSm5I+2kMBl228TXUox8+3bAP/rUyWNrg/ZbiR7u4UkC3teIk+pFf"
    b"Fv8Aw0v8SprP+zUuYVg4+Vfl4HbNSD9pj4kQWD6bbXEFtC46Rrz/AN9da051YrlZ9fWumwxSlJpp7mVv+XW36KfQmrzStG0dpOzD"
    b"bwLO3GXP+8a+MLH9pj4iabaGzspYYVYEMwGXOepLdaNO/aW+IulKxspIFdxh5XXc5/E0uZBys+zpCtunkXcQtVbkQQtmQn3Ir5+/"
    b"aC0uO+8UabNHHtWO3YeWTkpyuMn3yfyry/SP2hviEb8Il3CZpi372VGY81212+o6zsu9QuWuJ2wxcse/Ye1JVEmYYmg5U3Y4TxJo"
    b"jz6ajQnbPBkkeo9K5u2nntubi0NxGOCAM4r1W6tbea1kKOGwSrZOTnvXMQ6eLV5HVfkkxiute8rnytRSgzm3stO1SPNtGVRuSp4K"
    b"msvUtLYyF2jkde+0447Yrt20eOQ+fEoV/UcVkXsM0LGEgE4wDQkONTQ4V9PkjJmt1nLHqJOePSqN2b+aQQPbKC5xhf612FzpD3G4"
    b"zzNGqjJKmsC4Plu9tYI67uDKev4GnY3p1LmPdopkW0hX5UADcd6UWfzAY6Gte30lY1DMpOeSTzmnW8CyXDqADs5PsKSib6tHdfDu"
    b"SLSLhLhcrIiZUjrmvcPDXxFuopgJZ9qZ7HBNeE6bLDCqzoeqY49asLrFwk3yysMeleRiUnO57OCn7OnZn2ZonxP0hbZBNdxqw+8z"
    b"sK62y+I3hmWIGfW4lJ/DFfEun390+2RpGI6810Vr4x0pIvKu9QjQrwcmsUrvQ9SM01qfYy+PvCCj59btnB7k9a5rV7X4Ja7c/bNT"
    b"s9LeYnLOg2lz6nHU1876TqdjqnzWNwkoHUqc4q2rg89vrQ01uaqF1dHt82i/BaOBl0/7FAw54G79DXEJe6BYaoz6Ze/ZiH4khOzP"
    b"1rhRPtl2tnbjrRG6POTJyD0rKS6m8ZSjpc9/sfEN/e+THolxZ61Jgmb9wIvLHGOhO7v6dK4j466dqUllouoXlhFAUldSYxj06/57"
    b"1ofBGQx67IYCQvl8ivQPib4Yk8U+GbizhOZ1BePPrWtNK46VXlqq7PldgyNujdlKngqcGug0n4h6/psQsmuWubXpsl5x+dYlzZXW"
    b"nTPa3cbJJGcMpHNUgVJLEcfTpXU4po92MKdVXZ798JfiWt5qUWj3J8uOUEKpOQp9qn8VZT406RjHBx+GK8R8L38mn67Z3UMpXEgG"
    b"favXtRuzf/FTw9dhtxkhy31x1rKUWjxMdQVN3R7a5wxpvemMSW4PSlG4kZrDl1PPveOo8HFLu9qbjNGBTSsNbCTSrCjSP0UZNeZ+"
    b"Ovif4ZudNn0WKWQXIYArtr0XUeLSUg4+Q18pa3KJfEV8zEHbKwFTJFw3PSfAfjjw/oGpNPfTNhhgZFehP8Y/BasFN4565+XpXzYs"
    b"kjOWG0kdDSTXlxHyQpPuBU09NTZx5lqfSE3xj8GRZMk0gAPB/vCmD42eBwvEsuCf7vNfLmueLbPQoBPqrLHExwGI4zWGfix4M3Kq"
    b"anlicFdnIrZU3LVGTUYn17N8a/BCZKTyOeoAHT2qJfjZ4NkfarygY5OO9fPFnd2eoWMd9akNHKMg460kLMkxKqBj2rNqxoopn0c3"
    b"xk8IqmS0ox3xVV/jp4OhIBjnZvUCvBLiTfCfTqaz0mOMNyB0rPmsU6aZ618ZPi/4O8TfDnV9DhjnaS4gZVyv8WK+J9I08PaDa2Dn"
    b"Degr3HUXgu7K4RuQ0bcEe1eM2JNjHdswIVJT+VdlCd0ctamo6iXFtFogmvUmO0ofmVe5qv8ABLxqPCXxNsdduWby3k2MR1AzS69r"
    b"EN9ozIEBRuc5xiuO0BSNZtpk6iVcfnXU/hOVPU/S1vj34XlRX8qY5Uc460sfx/8AC65X7LcHHtXzzaTzG2hJ5+Rc8e1MuZZWGAe/"
    b"avOm9T0KdPS59Dt+0R4SDYNpc59hxTh+0J4XbpYXG31xXzvGCRlqYbgKSuelSpXZsqaPf7n9orQVfbHpc+09CRWc3xv0qWXzZNMm"
    b"Uv2PavDC7ySjDcZ9a1JiGjULyacpWIcFex7ppnxg8MzkR3ELorj5iwyB9ap+IfFPhzWLrT7mwmjLRyjcO4XNeMwzmOMqeT0qW3nH"
    b"moN20lhnmkp6D9nbU+nUeOSJZomV0ZcgjuMVzHhbR/7J8Sao8ajy7n94PY1p6FqVk2kWsYuo8iIcZGa0oJLTc0wZMuME5FVExaae"
    b"h5/480O41JLqe5u2jtwhAUDmvEfE/i7VvDdjHZaNJKIhkN9PWvpXxjtOg3c6KCYomIPvjrXyrrsnm2DtPNmSbPXtQ7dSHG6OTvfi"
    b"L40ayeCIStbPxu5xXA3tjq2s3K/aLmRg7jCMTtBNej3evx6XokOnW8MbktmUkcg1zMWq2y+YBENzsW5HQ+1Wmo7HJKLuR+MvAFj4"
    b"Z0Cxv3mBvBOkmA2ccgmrFx4sk1HVDINXeYw24VHJxjI+7XM+IvEs2oqYbmUssZwo9KzNEuoJ9QNvGQcrkg10S1gJt7C6+LnUCBEr"
    b"F9x5HUVVtNIvrJjOl2YpeCDu+augk860vTPbgbAp7ZzXLy6o91eSRpIU56dDXHSnOL0Jkr7n1T8Dv2h/EfhfRf7AfSV1OFU5Ej/4"
    b"17BbftBjxR4du/DV14PitEuAQd0gAPuK+GPD+pS2UyNLPIkQOW2nBr6K+HNh4X8VQpcw6m7TIoxG0nOfpXb9bnFalUsPBs2dK8MT"
    b"tZanp9oU8i/zlRzg1zL/AAFkjlFxf6rJtYcBexr1600qLTG8qPAV8bueTTr5ZfPV5JAY1OFFcf1ycpHesLDlPlTxmU0TVH0SWTeL"
    b"c5DgYJFcjd6pJJmJAPLznPc12XxiQR+NLto14dQD7VxQhR0AHHvXfGo5LU8qrBRlZEi6Nc3unzX6zACLgqT1qPSxNbW7okxTzRgg"
    b"jtTVuJIbtY/MYwkYK54+tSTXMQlSOMbUBwT71LmCSZCq+XvyoOAcE96o2lw8U2+PKtngir90MWk0sZzjIzWVYzKJvnGVx1xTi9Te"
    b"dlGyOlsYoVuI55GBGQzZrvU8fSaDqdhq+k2MciW6gOrdG9hXlxvlT5FfA7VbGsSPbLAj/KOenerjU5TP2cWtT27W/ipF45hFzpEZ"
    b"0m+hXMiE5Qj2ry3UtTmZJQxSWSYkux6g5rHt7sQZm3EE9gcVDczRTR/aWk2DpVyrcy0J9kj1j4TfFP8A4RrVbJruMPbQyKZIkH3g"
    b"D3r2b47/ALSyeM9FtdI0XSTaWEHzbt3DnHSvkXR7yzglDGUbhWpqevtNajTy+Ec5VicYpSxEoqxnKnZjdQ1KW5meQKU3Enk5xXr3"
    b"7GfxKh+HXxnh0+8uSmneLozpt0wfCrL1iY/jkH8K8Cv7i4ij8qLLcfeByDVOyv5tMlhv4rpobiGRZYmBwQ6nIP5gVzxnLn5gR+11"
    b"xqWmaTYXd3rOo29pYWMbzXNxNJsREQZJJ/Divz3/AGmf+ChPi7xdqd54V+Et22j6DZs1supQgNcXQHG9D2B7V754p8WWnx3/AGHP"
    b"FXi9JzaXR0CW3vWhk2lLqIqrDP8AFuK+2cj0r81PDPhfWfFmrwaLpFmJbqXa82FwkKkDJPpj0r1ZYlU4czNqVOVWXLE57V9T1XXr"
    b"uXVNZvLq+uZSWee7laSRiTznNUU8PaveRmW20+4kiYffjjJx+VfYngn9nPw7oltFfa6DqF8v3/m/dg+wxWt4u0ax07SZLLT7GGFS"
    b"dihFC9fevO/tOM5WR6qyqcYc8jyf/gnn4H8ba3+1T4Xv/D1tKLPQlnu9akk+WI2iqN0b+oORgetfqB8RPEniX4ieIptA8EajDJFa"
    b"5WWQZWO3GTkqP427Y/Gvlz9lzVdN+Cn7OnxH+KGo2vlXPizWYdKsXb5C8cCsGCd9uWbJ96oWX/BR/wACaRFB4R1H4Ta4s5/1l9p0"
    b"kEnmkf8ALQbiNh9OTXtYSdoqcjya8OWTSPqbw18N/COg38WqanJJqGpxLte4vCWCOeThW+7W9qnjjTrcNZ2MkmozykAJYxNO3/jg"
    b"NfF/in9vjS5o9+hfBx9ZuBxHc+KdYDqnpmC3A3495K8n8Xfto/tE+ILZ9P0/xyPCWmyHK2Xhe1TTVj9hKmZj+Lmt51l0MYwbep+k"
    b"c/8Awsq908tpXgjUYopcE3F3LFZRonXJ81t4/wC+a43xB46stGdI/E3xd+FPhxkGTHd+JkuJ8jqNiYJ/nX5UeIvFHiPxZdC+8W+K"
    b"da126PJm1LUZrh/zZiawriGzVkEdrDlSMHYCR+PWsZVbmnIfqXd/Hn4W3d063f7UXw8eWFNqw2ljOqew8ySQ7vwFcJr37XPwY8Hx"
    b"Xcd1+0Ze6xNImGs/DfhEXIHsJZj1981+eSmKRSjRjGfu44qvYiS3t5oguAZMgA9ql1WtgcLbn2PYft3/AA/s7yO3udK+K+qabdXS"
    b"ma7v9ShhMEXcxwoPlGOQua6Dxp/wUC/Z2t/D1xb/AA2+GvivXfEFrIotH8RzNHazrnLbnRtw9BxXxDcRIkKFSSzHABNVYNOS2uGC"
    b"kDPJo9s2HIfVOp/8FC/GVyA+jfs8/DO0f+9qEt3fAD2USJ/Osi6/bz/aAmDvoCeBvC7Oo2jSfDUTBD3I88yH8ya+ecKUxgUjRjhh"
    b"waj2jQ3G6Pbbr9s79qW+Qrc/G7WV3AAi2tbS3QYz91Y4QB1rNsP2tf2m7C7W6X46+J7kqc+XeNFdRsPQpIpUj2xXkD5B4b8KhZyg"
    b"JzR7RiUWmfV/gT9uPxbZ3sV38QtA0zUZ3+R9T0u2SynCd/NhjAifP+yBVD9prWPDPiuy8K+P9AuU1S0uoJoDHEcSJiTJVl/hI3dO"
    b"9fMEdy3Un2roPCviGLTdSWC9AktmJ+WQ/IrEYzj34/SlOo5Q5Qa6jLG48N614n0mGwJsrh7grMs43Rk9hj8x+NfeFz+x5ok6+HPH"
    b"/gK9+zTyxw3E9tG2EY8ZKY6d+K+CvF+j6dFqSX2gBjLnzJIxxtOflH8/yr3z4GftHfETSp7fSDqNwEsY9oilf5GGO+a44VIwfvHP"
    b"ON9D9M9LtXs7C3t2dmMcaqS3U4FWsgHFfDNn+1b8TpNdgke5hmtmkCNAeF/OvXPhp+0bf+LPFCaJrVpFbyOxCrE2Rj1rvp4im9mY"
    b"Sg4n0SW9KA3rWNP4itfMltLZhLcxwNOEBzlQM1T8HeL7bxbo/wDaduvlsrmOSPOdjDsa6FJPYhnTF8dKQSVWE/HrQJufana4XLJc"
    b"Ub6gMo9ab53NPlFzFjf7UAjvVH7dF53k78v1wPSnG4I6E0uULl5W2sCOxzXwh+2Gltpfxw1MNMxN1a29yQD93cpGP0r7he6KRb81"
    b"8P8A7Ythcaj8bb66iigkjNjahG384Cnr+OaTVjoos+FZlhedk+UOcjmsTUtOaOYHKN34rRFsk9y1wSwOT396jn2zXoUnpXgxloax"
    b"2M+W18qEPTrVZQQyoee+K3oreAoFkUHjpileGFGARME8dKOfowvqV7WF0YSOSWIxz2rZsNQIdomXG0ZBqKJIlUBunrV6ytIWcMAf"
    b"n65rKbvsC952NG1kWYhJUBB961LbQ7SYMwRWPYEcCqlppri7VHBCtwv1rtNN054Ygs0Xbg9iKwk7HoYem2cu/he1LFvKQeny0w+H"
    b"EUk+UGVvau4a1XHyxc5yM0v9nBk2vHtI5z2qOdndyK2pwy+HY87jEMfSnf8ACNRkeYFXjtiu2SxTcVCDjnNSi1RVKlaHNlKmjh7H"
    b"w+i30bCPHPUCu81nWX0Lw7cajGjM9tFuUDqTwB/Oq8dqI33qgBql42kC+E71JflDrj9a0hK7Ma0NGeLJ8Q/F9ldyatDdAGVt7RsM"
    b"qc+3auv8J/E7RtYm+xanmwuZmyGdsoT6Z7V5pc7FHkjoOKhayhbAAPP6V7NKNonz1fDxq9D33Vdf8PaKm+51+15GdquCT+AriNV+"
    b"K/heNilmlzduvICpgZ+tecPpVnCRLsLP6s2eKdJHCFCogDHqRVvQ5oYCKepu3/xU1STcltpEKK553NnisObx7r8gwy2yH1RO1Up4"
    b"ty43bR3qsLeMnkGlc3WFijqvBer6t4w8T6T4WmvBBHf3SQtMoAI3HH9a9m+IH7Pt/wCBYL3xBZ3FxNBZTm3uSGywx/EfbkV4b8P/"
    b"AC4PHehOWCYvoecZx84r9JviLYRX48d6WYFZViSQqAMMr24O7HuRS5XJG8aUErWPiaFxBax2yZBKgZJ6571r6FpUd1GzTt8wOM1Q"
    b"0e0ivTa+aSm2MJtP8OAMV1VpYTQErAQVJ5rxqsb3PQpUouSbRah0pre1kInyoU4HoMV55byW9412HjX9y5AJ716cfNjtJfNU4CH+"
    b"VeN/2raWqXX70B3lIA79a0wsPeLxEVBe6er/AAxMdv8AaEiyq4zmuytpyZirNnmuC+Er/aILiRjuyuPwrt2iWNt8I71GKkoysdOG"
    b"u4amlIisCvBzVTcI2yX/AABqITStxSbNzccnvXFds6meyfAiYTancy5+6oHSvcshwR/e614d8BosXdz/ALQyK9tRz3JrdO0Tjqvl"
    b"ldHE+OvhVpPipjPE32e5A4kTv9a8a174M+K9J82aG3N1EvO6PqR9K+ner5x2oYZPA5q4VGjeljJwZ8ZG3uNMu0iuIXjdWB2sCCOa"
    b"9U8Pzmfxj4cdmyVh6mvRfiH8P9M8QaRLPBbpHeRjergdcc4rzjw7D5PjXw5DKvKKVP1FaOfMjfEYj2sD6DYDJIpASKQkgkH1oBzW"
    b"TZ5jF3e1G72pKMiplsaJWK98c2so/wBk18oawiPrN+23LCdhn8a+r74E2kxA/gPP4V8m6r+61q/DZBM7ZxUS2NIIrSllQ7FxUUzO"
    b"Uyy78elSmVcnIJoM6sMbcCo5tLHTGN0eb/G6UP4bhhVAWDDAx0rwVYLgXiF4yCSMk19A/Gma2i0CByAP3i5+leG6hqEEl/GoPA+U"
    b"CvVwyTgeXim1U0PpTwHK48K2CZ6Jnn61uPJKrZ55rC8GCNfDOnlOnkitks7tjtXBWtzM76XwotLKrR7XY89qiBji+YLx6ZqxHAvl"
    b"9M+9QSfu5NoAweea5WzaKuZ84ilR8Rsuc15Nri+VbXtlFgb5GbPevawqOCuFz1J7V5D4xjDanci3VSu7B2811YdnNiPhsedXkXk2"
    b"JV3O1TT/AA9aAyRkIdxcFcnpV+9sZJLURx4yDznvUvhyAvewxBcnzADiu1vQ4Y7pHv1jdyxWduq87Y1B4z2FPeVpcsykH6YptvG0"
    b"VvENuPlH8qm3eYuMV5U3aTuexBe6U3kYdSQB61VupAq7oyT6Z71qeSjgjHPvWZdxqX2+9JWHHzFR2YKTgZ61pySJFChDc1mIuOav"
    b"nb5Kg9c8VcnfYhov6dHJeTrFFG0jN/CBk1Y1OzksrlI5rYwsGHBrU+Ga58WWikZzxjtWn8WCo8UhYl24VcD8a1jSXKZyqWdmS+IN"
    b"L1Rjp0unLc7ZIxuKEgVavrXWLDSYxDd3CuWw2SSRXo1hfWOneH7C61OREQQDLsO+KhfxL4Su0+a9tsDruIxzSUbbEvXU82i8QahZ"
    b"aNqUF/eT3CyQsFVh3xXguuX8sqCRn2x5PXtX1l4sTQT4Yvby1jgcCNl3L05FfLmororwC3muY0kIYYz1olJW1MXpucBqV7N5ZlX5"
    b"1B61zU0t3cK0xVggJHHau01eLTzam3ikT5en4VkWn2S6iaEkDywSc8DNEKkUc0tTFsPDlzqEMyW8O+QqWDMegrJsIbrSbqVoLQzz"
    b"plc+9dCviBtDmaOLcygEfKOxqmPGNiZOLfyy5/u9TXRzOa0J0uXtHluk0ya+1GL96CRg12vwo+EVn8TBeXc9xHbeSMJztJauOsde"
    b"0uRWt77o4PPpWjovje88M3Ih8OXpWGRsknqDSjGy1Fpc2vEHwk17w1qC2U9o7RtLsV1549a7rSfhZ4l8JCy8QaXI8mSGaJOoHvWz"
    b"4R8ZT+KZo4NS1KK5lCglcDIrvftF/AnyTt5a9BWU1fQ7aUIvUtafe3l5awtdRskvGd/BqS+ukJ8qOQM2egPese+vNRMP7iTMnX5h"
    b"XP2svijULpyGt4nT07isVS5Xc6G9LI8k+LGk6rc+LLqeK1kdCOwzzXHW+h+ImBxpU35V9E3mg69eTeZLNBvPBIHWsnXLe90COJrg"
    b"L+8ICsBwTXfRatY8+pSblc+b9WTUtOLtPZvGy9iKxk1CS5UFyetfUk3hx/EUXk6hoUU4ccMFwfrXFa38AmIaeyjNuCCQjHABrV8t"
    b"7GDoSWp5V5oGhM5bGT1qhZSF3EeBxzmtXW9In0+GTSkjaSWElWC85IrnNMaa3nPnq6sOMMKe+wqj5Yl25nMTlcjGce9XNLkWUOAK"
    b"zpYw8m4gnJrUWS2t7FPKwHA+b1quTQyhLuTt533liJXPeo7m+VQI2iyCarDXHjTajdeuR/KotQuwwgmWMlD1bHeue/Ky230NHR7G"
    b"bUJfPhj+UHBzVzxHpZjiE89wscScKFPJrN07W0sFkj3Ohk+79agLTXjO13cF1YnA7Cm7vUz1e5NM01zZJBp7hlTgt/OoLS3UXESX"
    b"KbsHjPY1qabaQR2jMrqkag9TjNYVzfs90nkcIGxk1O7Fax6Yvxk8ZeFfhL4n+EWl6kLfQfEc8dxeIv38Iv3FPZWIBbHXFenfArSN"
    b"IsfA2l3drGrTXiCWR8fOTk8Fupr5d8QTy3cDxGUZdcZX0r3L9njxO7+C4dFuJP8ASNIcwgbCv7vJI+v1qMUnKjZHp5VUjGsuY+l3"
    b"XZaeYXAGMkE+1eb+KZ5NTf7PZykOziNdp6ljtH86zfE3xCurSE24bb/tYzXBah47bS7SfV5Jji2AlGGwd2flx75rysPTbZ9biJxU"
    b"D139rbV/DHg/wPovwMtrgzW/hnTkS7Q8Fr2XDyP6jB4z15r4wsL+0ug3mxfvVGyHk4UCo/GXxO8QeONZu9b8RSvdXlyTlpG3HHAG"
    b"QepAA5rEtDLGySkkepr62nVtSUT4vENOq2dNFeyA7Gk3HOeT2qVrtZvk5BHrWFPvWMT2jGRx6c5pF1FnQGUbG6Gne6Muazsa5kLP"
    b"knpSHg5qlb3iuOWFStMAev601sF9SeEnDNnvQZGRMgd6Zb5kXj1p9yPLQqPrQmxvUdJdGSRXYABOfxp4mLIs79W5qlgSyrFuwDya"
    b"czsC0o+6/CgdMCm3YLFi5uRbzISOGFJ5xdfMVuKzpZRdTqmT1xU95MIpY9Pi5yMk9xRcSZKZs1E7jPJp/lhR16epqrIyliAw496Q"
    b"i3EVOBmhmB4NUIrlQ459qf54DNk8MMULVAdv8Nmt9TvGsrw4eBWZizZDL2Nd88MFqfOtkG7aFMijGQPpXieg6udI1u2vDny9wSVR"
    b"xvXI4r26S5huo1mt0xBNGkyBTkANnj8MVx1KHPIya1G2esGB5MuTuOSAOhrrPA19rNh4gg123vAv2YAAhsEj0+tcaYEB3bcE1Mlz"
    b"cQKFjZhtOeveqp4dRYpWZ9o6/wCL9U8PWnh/x/KjQC7ia2aI9ZARjH516B8BdRh1Dw3e3cUHlpNdksp4JPrivhnUfin431nRbTQd"
    b"Q1VpbOyfzIBsAKn61b8O/Gj4keFIng0bXzEsrb23qG5r0YPl2OeVO+x+lGU5+YdajeSNeslfnkf2kfjBIQX8TA4GOEApsn7Q/wAV"
    b"peviR/8Avmt4zVtTJ0WfoZJd28EEk7P8saF2+gGa5zQ/HNn4n8PHxBo8Rkh82SLn1U4NfB837QvxVaB7ZvEcm2QFWIHYjms3QPjL"
    b"4+8OaQdE0vXHhtN7yeXjOWbqabqpFqjZH3f4b8QHXtaa6RCEXIYg8DHFdwn70ZU8V+a+l/Gb4haNK8un+IZISxyflyCavyftAfFi"
    b"Y728XzAnqFTFL2qJdFtn35rWqnSoj5zYTcDuzx1r4W+Ovia/1b4m6vdBH2BlSMkdVA4/nXMal8WviLqwCaj4svHUDGAcfpWFd+Jb"
    b"+9l829uxcSgbS7/ex6GolUR0U4OKPII/AvieaIyLpMgbsoHJqOD4eeL1cyyaNMfaqtt4x8YRxlhrtycDqDipIvHPix2UNrdwQf8A"
    b"aryvZxNY32L48D+LEfB0mUcdDU7eB/FciDGjPkV6LoVhf6l4dg1IancedJwQW6n1qvcarqWn4t31BwwOOTmsrRuaui0rnn8Pg7xU"
    b"8pibSpM57muh0zwL4hZebTa47Zq1Jca3dyE2uvSqCexqa0utetpQZdfdse+PzocYdQVOxsaH4Q1YLImp2xHlkYYnrXTQ6HcMojjj"
    b"IPbJ4FYdtrOpGyctfNLnnOemKpHxJqyAAXbhc+tZujFs6adT2asdVJoc6qS+eOw61i3ln4jSVksrZyn17VlyeJNW5U3bjPvWz4bu"
    b"tQ1K21CR7t8wRlwdx61UcLEUsU9ivDb+JWYGSxbjjritiPStTKgtbMD3DcVyP/CSaqH3teSHB9auN4y1Bgq/apMgY60OhFFrEysd"
    b"IdIvxybcYHbNecfGrU5tJ0OCxeIo90+Rz2HWuutPE+qSYC3BPfnmvLPjxqd5cnS47lwfvsDjnvRCEVKyM6lSUk7nmBvtxJb8OafF"
    b"eNK2xecd6x5X7g8U60uCrnb6dq7djiN2S5G/Zu3YqFrgZ6nNUVlAyxPNNSbexGfequBd80HOT+dU5JwJCB1xQSh/jH50+K18xt5I"
    b"20XuBoeD5PK8UaVMx+7eRdf94V+p3ii3jXxH4jlJ3C/8LabdBcdTjYa/LKzjSyvLa4XH7qaOT8jX6lLf22uaX4Q8Q2vMOueC3tjj"
    b"tJAQcflWlPRMdtT5DfwtFFbYkjZZAXBKd/mOP0xUenw3FpKQIpivuDk12du7yB5WwWMjn9TVhCoIJRT+FePUavqehTi2jJWOaayd"
    b"mt3ChDzj2r5j1GPUV1i6WTSroAXDlTsPIzX1jc6jcRWsojdQAhwNvtXhF/8AEPWVv5447a0PlyFQSg4xW1BpJ2Mq90rM6/4HR3bW"
    b"9ys0UsYxwGUjNesizQRjdnHrXBfCfxRqesQz/bRAdox8iYxXoK3zDlyp/CubERTlqdmHbUCMacn3oycn2pgttjfMhx3wKsyak6qW"
    b"UgdqZHezN0KjPtWKhE3bbPU/gm4F/OqIduw8+le0gqqqSR065rw74RRzXU826Zh2O3ivVTprEKBdy47/ADdK0lFWsjjqX5tTcWVc"
    b"0pZSeDWCukNncb6YewanDT5gcLdyj/gVTZE2Ned0aIxOVwRg5Ncva+C9Li12DWiCZLbOwdua53x3ca7p9zaw6dcOxkYbiT+dW9Lt"
    b"PFV2hdNRCjr83rWjpXVzKdbk0Z6L5gJx3pd3bBz6CuLOneOQoH9oR7euaUWvj1Rhb2M+hxjNT7N7EqvHc7Pdk8ZzTlBPbNcOY/iA"
    b"nzG5gfHY96hl1Hx7F8gihGf4hR7IbxUUd1f7vsUoJwNp/lXyhrcTPrGovtz+/YYPB617fdXnxAeB1YQnKnOK80ufCXiKe4klnhje"
    b"R2JLAcnPrQ6aRcMbGJxyKR1SlbbggqPpXUyeDdaiwTaBwfzFQjwlqjsQ1ntPQ89azVJXNvr8Dw/45qkfh6KRSpHmDivnua8iMySG"
    b"FclgN2elfbPir4VDxNbJbX9qSkbbgoHU+9cVcfs06K7LJ9gKYbJHWu2k+RNHDXxUZPmL3gSEDwnpxZST5K8dq218s/IRyOK0tJ8H"
    b"Xuk6ZBpsFtI6W67FOOop97oktqvnS2Mu7PG2uWdNTlc66WNpuJXiiMcQBUnP51QuctLyvC+lbcVjqVwg2WshB6DbUZ8P3xZibCVD"
    b"g53Cs/YpuxqsdBHOtfWUEuyW8jU4+6X5rg/Eqr/aErwKm2TP3e/vXj/jLUNR/wCE91GBrmZfJuSijcRtFepWccpsLPzSWZo+cnk1"
    b"206CgrmNSv7XY5u7QhZI0O3PQ1W8Owyw6lEC+D5gJJ6AVo39tNbzurxtkHPSqlqrNP5qIQ46CqfvOyMYvldz3OC7ia2jBlToBnNW"
    b"InjKkmVR2HNeGHUNSGV+1yAdMBsUf2xrEZHl30uB231EsGp6nSsdyo91UAuQgBAHXOKy72ICQsWA+hrx5vEOukYOoz89RvPSopfE"
    b"etFs/a5P++qSy8axqtdnsaAFRl1HPc1eVQgQF8npzXzLr3ifX/7TFtDqc6qF3EB+9KPiL4vitY0OpMzRkAbu/wBap4Ll2G8Yj6V1"
    b"DWtT8O2Umr6RMI7qAbo2IyAas6J4i1fxPb2up65MJbqQ5Zse/QVn+E9BTX/h7Bfa5qM0Elwm55DGWVif7vPH41a0a88NaOsOnpqs"
    b"cxXO09Ccevp1qXRkkSsTGbPdvEun3WseBrK2skJfCfLntXn194L1poto09xkdV5HFeh+HfGFrLoEUywu6QrtwBmmN8R9Ef8AdBmD"
    b"kHjtWDpPqae2PP8AxxqMGj+EINKuJXjlUfNEvXPqfavlHxVdXrXrvaZK7jgg19meN9O0jW9Enuvs+15U3eYe3HpXhd38PdFe1dlv"
    b"l3PyCRis/q3M9zGcnLY8YefU5bdU8kuxXBwal0u01K58xWQoCCuSMEGvY7b4daSlorxXEQZjnHrUOseB4nWNNO1COFQMsMdDVTo2"
    b"jZExikeLavImkEwTxbyeNxPWs6Oys790Mcm0E5ORXo/ib4WSXkInfxBbq0fJBHT86x9H+GF5LMGGv2jIP7pFddGm4xMpavQxdVsN"
    b"PsrDfbRl5OPmHasGyvGSUhuOe1eot8P78Qy2n9qWkhJyCzYwPrXPw/DG8kmyNTs2wezjge9OUW0RK99Dp/gytpc+IDJJcMsykbee"
    b"vtX1Dbwobdctnjoa8A+F/hW08P6n9qvLyGR88bXGK9xtdWgl+SKZTnoARXJKm0ztoTSWpPMY1I3Jx9K5Nb9odRk2qFBbFdRNPbkY"
    b"e4jBHOCea5G5hlF7K0boVY5XJqVTk9TpdSKOnjlBQOFOSMg1i+O4vt+k28XlgEv8p7g1bsLiXYElkBYDHXpXNfF6fXv7G09fDwjM"
    b"28ghn28U6cJKQnVikQeFPEN7p2opY6hdPsf5EY9PYV6LeQC4sp4rti67N3B6ivA9AsvF9xqVtc61BD5MbhvkbJOK9u0+8kurWVZT"
    b"yUIA9sVt7NqRjKsmtDhtR8BaFbz2HjLT4jJ5jMkqvyCfWq+reAfB+vAyvaJDKTn5RgE12hEA8DfZGYCRLhin0zmucZfs8STNIhDc"
    b"8NXZGLSucTkm7M8x8QfBC9i8yfSLtZVHKxkc1xY+G/id9Q+yT2rxDgsT0xX0JFq8SN8xY+mDU0mrabKw3MpcDmr5OZakSUeh4ZqP"
    b"gKPT7ZLQxlnPLEDkUtr4XtpLeKye3zGpB+b1r2G4gsbyRmWAuWzyBWVH4YF3BLMkZDocjPQiuKrhqjd4gnGJ5xrHhywSATJZx5Db"
    b"No6VgzaO8fMUePbHIr16bwDey2wniidlPzMvcVV/4R3Q4yPtHnlwct8v50oQrQ3Q1OM9Dxxo5pM2KwO7E52hc5qnJ4e1K9nW0s7R"
    b"xL3UL92voC2fwhYx+YsGxhxvaLmmWmqeD7K4luYc7pfmLGOuiNJ7sVo7nlnhb4V6ldT+ZqVuU8sj7w+99P0r0uy0Sx8GTJ5RRTdB"
    b"UIHqc4zV688deHreMlLhi3+6a8c8aeOL2/uZCJJo4lfep2nIwcinUguVxKpzVOSZ6R4pha5jcs2CDkV5R8TWuIPCgWCQ/NOoYZ7f"
    b"4V3HhfxjF4v0VkYM1zCoDtjhuoz9awdesE1bTp9PeNS+fk3diPrXlUV7Opys+j9r7eg5RPN9I8MG5gjvLtljG35ixG39a057/wAE"
    b"6Yvl3OoxSyDjbEdw/SuM1q219LiXTr+/WGKE7VRZO34VnR6Rp1u4mur5ZCeoU17sLSR83M6ybXdEmymmSxorfdycHNUJbZmyzS5r"
    b"FlSwOVhgx6NnmnWl7cwloZ28xGGAT2FWnYSXMXxvjcNG+QKl+2Sr71TIaFhsYlTzTxKR1ouPQ0YtTliHCnmnSarM/BGKzzOMDpmo"
    b"2uh0PbvVXJuaUWotHnfn5hipvtqGP5m6DAFYj3w4wmaRruR/mVeBQ2rFJm5bXsMT/aGHy26ksT3rNXU7i6vJLpWCmQ5z7dqzru9n"
    b"ukFqqBFzuYjvR/qLYTO4DMdqLnljSuK9kaz3DMcvc4PeoDdxqMF8mqMiPDFGLhsSOM7R2qNmB68E0m7kXNSG7QNwe9TyXXGFUmsZ"
    b"Hwc5rTspIy6l2ouWtTTuLZns/NjUhsBua9a+HN7Pf/D7S55mBkTfB7lVY4P6143cay1sZJTJlGBULnjmvUPgYmpah4MkjW0mkis7"
    b"qRUdUJXaTnGR9aL2ZEjtycgZppI61N9hvVOfsk/Of+WZ/wAKabK9IP8Aos3PT923+FWpoixGCDyKY/X8Ksx6ffY/485+v/PM/wCF"
    b"K2n3pOPsU5J/6Zn/AAqudBYpjg5FLuJ71YOn3oPNpOP+2Zo/s68P/LrP/wB+zQpILEAXcMgc0gUZ5IFWfsF0BhrWb/vg0z7Hcc/u"
    b"JP8Avg0XG0RhASM9KaoG49wKnFnckYS3lJP+waemm3rSJELOfe7ADCGh1UCg3sVZtqg7fmJq5Y6jYQwBDbws2TuZlBJNPv8ASLyw"
    b"uTayW0jsOmwFs/lTbfRNL2FtTSZJ2YkryMDtUuogdOUTwKA/6K3HJBqK3ySgPB71Yt49tk5Y9jyPpUNllpAPpXPshrRn0d4OQL4T"
    b"tQo4C/0rkvEKK1zknnJ4rsPCIEfhG3J7r/SuQ13bJOCvUk1yJ+8d85e6inaxRLGWDbTzTp4Y2QES5PuaFRVgIJ7VXFvlSTnitDG5"
    b"s6TIn2KSMNuwCCPSq8jDyDgdMdafpMYhtXGOWzUE7Ex4A4pR3CT0Id7PLk9K7HwdldI1Rj3gauLQ/NjNdv4SGdB1U4wFhPNbwepk"
    b"7Pc4kA9abKuAGyAAak2nGWBwelMuCBEpAzkilIqOxp2beURn61wXx4spzp+m6ov+riYxtx69P613UUgkCkAgDjmpfG3h2HxN4Mu9"
    b"NkQtIIzNHt67l/ya5rqMzbSUD5XMuR9aak3lg880TRvCWRlwyHaR0xUZQYPHavQVpK5xNWZMbrOeSf61Lb75l2CTYMZptlps1yCy"
    b"jAHc1YFisI2kl/6UmhC/YpFUFJFYH3pyWl3JwN4/HrTBFMmdgYZ96ejX+4BHYU1oBKsd/EOXOB61+mHwH1aXWvgf8PxdkGe1j1C3"
    b"QnqY/Kya/NOT7SXitW3SzTsERFGSxPGK/Q34TQXmgJ4a8JPlX0Tw5NqF6uchHmACD647VrH4QW555pmXhfaf+WkgH4Nj/GppBt47"
    b"0yALFJLFjaBK/A92J/rU3y5ya8KvbmPXo7FW7B+zScgAqf5V85Xi5v7tiP8Al4bnHFfS88MUlnKSMnaa+drzS9SF/MsNs7Dz2P3f"
    b"etKOtzHFK56Z8GYwlrdEcE8mvRdu5R1yf0rz74Tw3FlBcRXETKWJ6jFehRbpASD92s661Oih8FhjKYxjqPrSBpUBOM/0qSWJ2OSe"
    b"PbvT8hV6daw1NrM9X+CDZuJ9x+Yqa9hUGvGvgrcRpc3JdlDYIGfSvZo7mHHLr+YrRarU5qsXe4fMOtJnNK9xG3O9PzFN+0R4yJo/"
    b"zFKa6ImK0OZ8YQrNdWodcNvHPrXUaTbGKFCIweBnFc7rbw3WsWcYdWy4LYORgV2ljEsSAjoa66cW0efUV5l2G1MoBIH0xUs1iiRF"
    b"jED6VPY4kOPyxU91gDb3IrXkKUIpanPmPehITheCMVmi1+3362oZsk468V0k6RR2TAA5ByaxIVa1vEuVGSDkVnKGpzTinMNU8P3F"
    b"tE/kjdgcHvXH2+lXF1ctGiMHBr0201WO+ZrYo3mAEkEdqo29jDb6lIyBR5g6UnSNfYxZzSeC7lv9bcDDDJGelZ1/4Ta3uoreJi5l"
    b"7kdK78pKtwVX7pqBrcNdxvtyU70vZjdCCORl8CI0W4XOHx0I71x2taLPp0vkyDcSflPrXrN7cmO9jth0kFYnjDTE8iKd1zIDjPpT"
    b"9m7GNehGx5/BbMiEsSuB69au3fhvdog1PzdoJAGRnNW5NOcx7AvzNxzXRa7arYeEbe0Iz8ylj9TShSs9TCjC+hwLaRPpk8VrKNiy"
    b"4K/jXZyfD+A6a9w11I77C3t0p/ivSg8enzwrnYig+gFdTpf2qLQLt75cYhYx/TbTVO0rm6pWPyX8fKD8VNfSI5Cag69fQivUrVP+"
    b"JfazyudwQflXk3iNxefEfXphn59Vm7f7VezWcKnRrcccIBkjpXXKNkdVHTQzbyCOe54YAEZzWJLtt52ZE+7wfetq8kCMQuM+1Ykm"
    b"PMZic56c1zp6mjWpXciRjgYphUmpiMHPrTSdnQda7Vscr3K0oP4CodgPz4yKtSqrrz1/rVfLKoX0NWroVkcdrb51v5QPlTp7VVk5"
    b"QDaPmdQPzqTVHLa7LkdFxUcYYz28a87rhB+opSYN6H3lofhuRfhDpCyWp8tYVaQ46ZHH9a4LVvAOp2s/26Xw5IlpKR5Vwxx+QxX0"
    b"Tb28o+D+i2xCoqW8RkwPvccVy3xW+JsN74d0mw0+JPLtEInQDoRjac/UNUcqUR4aLnNop+ALoP4fudNSExmJlBZzgt14A/CoG8G3"
    b"DXYl86IbX356/hXNeHvG11c3CobKVlkOXkQ889T0r0mxa0e2aR1lYOpI5zj0rgqx5Wd8X0ZQ8UNbjw9PF8vyRY4+leIXMtulsEQq"
    b"WkXHXpXo2pamn2HULJ2YsUcgGvA9U1TF9bxRseSQcdOtZpaasfOkzs4vFfhjSoI7a71FEnjO0qx6Gtqxjs9WRLi0AlilOcgda+a/"
    b"GsZm8QzlULZxyRX0L8Mf3Xh/TI2IzsBxVTUVFaijXSZmfFbw3a2fhd5CcOzdjXm3w38PnU7uaB8xxRkMG5wa9R+Neu2lx5WiRECR"
    b"QdxzxXlvh3XpvDs7qXKpJwM9apzaVjNyinc9N1PwvbDw/fTZBaFfvfhXm9ho6O6qDzjnnrW0/ivUbuGSKGQPE3VfUVWsrmEgmOIR"
    b"uvQA1mqtnqHtYncfDvQ7Oe9limjIKLkY716ZaWdlZPg7C49OteP+DvFJ0zUWkvf3S7SDz1rqIfGWmXF8Zlu9iqp4Y9TWU53NYTi9"
    b"TudThtdjXLkB8YB6Vx0skC3gEeWZjhgTxT/EviCO88HPqcBLGOXBAPXFcvpPjG1ncSzWMocgZyOldKi3G5HtEnqdqs0lu6sqn61h"
    b"fFhDPoVlOkzo5fjacZ+tWIvEdjcttE6oSQBuNZ/xKuo20HTwJARvJODkYrBNxe5cqkZI5vw+8kbxrPM/r9/v2NeoWOrW2k6Jcaje"
    b"EskacnPIr59n8cSWEqQwWRlx/FjpXb6d4mHiHwLq3m5iZBgA+v1q1LmZCkmrI6zxR4l06T4bNbidopdSl3Wzg4OCe1edeKPDmsaR"
    b"DZxR6lc+VcRK+fMPBr0jw58M7j4m/DDR7q2njjuNPkO1nOASD3rZ1P4PeL9XtIYLu6sh9nGFIcZ/OuvntE5qkbPU+cbjxJqti/kt"
    b"qU+V44arA1jXbmGOWHUJ1Yn7396vaLH9lnUNRkmk1TU7eJhloyDnI9DWVr3w4XSbaa3kg8kWMZcNjhyOmK5nVmnczs2cZ4f8WX+h"
    b"RGXU76eUE9G4H41q2HjW51G98yG5khjbgR5+XPrVHwjp1vq/iTT7TU7dri3mkCyIFzmvb/G/wP8AAGieHLrV9M8y3nUYRN+NrEV0"
    b"0a8paC5bnnWl/Ec6ZemG8mN3gnIzxVnUfiPpl5cGd7GOJFGMDHIrxy90DxLFqn9n200M1w4Lgh+opmnaD4s1GWeH7Izi2/1wB+77"
    b"1186aLjCx67qt9qs3hpNa0u6gUXExVQ8QOB7Vzsd34kkIZ7q2OOo8kc1furmSw+ElhKxPmLcstYuk619piHmEbjXFiJSj8J6WDpU"
    b"56SNWPUdfQfIlgx77oAahuL7xJcMEuLDSZIx03QAEVYgu4w4PUZ5Gat381sZP9GP7sgEe3tXF7aoej9RoN6lKD7REhX7FZQBvv8A"
    b"kx4J/wA5rnNT02SC9MjHAb58V1KSp1pLyC31JFt2BaVztTArnm5SdzpjCnSjyx2PBviboJbUodT0wBleEfaFJ/jz2/CuLF3bWx23"
    b"WlYYdSBXUfEax1bQPFVzZXM8gBCyKh42g54/SuRmvHmPl5LMTXr4e/s1c+dxVnVdh8t7aTHK2uz9KYkgAPy8UqabeT8pbSH3xUhs"
    b"JYUxKVQ9xnOK2W5z2sxUnLDHpTDJ71XZzGc5zTBJu4q7hLUtmQEAE9KbuB71BuJ6ims4FMkshlU9RS+bxgVTMhNIXbuaQ3J2LibQ"
    b"/mSthFGTSxSxtJ9vnUCOP5YkPY+tUVYyHazcZ9adczecwVeEj4UCp2JvckkuHuJTM/Un9Ka7sRncB7VD5hwFHSkZgTjNNMOpZRt1"
    b"PJbGQ1VUfJ47U/eexouU2Pa5ZCA/zgGvor9nX486h4A8PyeDbOysnspZjcjzlHmLI3U56Ff5Yr5uYE85rU8NRLqGs2uly34s0uJA"
    b"rTMMhAT1IyP50paiPvuP4wa/M6hbPR2jfkSCDKkHofxq3dfEnxPFIYBpOixsgDEyR4BB6HPapvhV8Dv+Ex0G2uf7Zt4fspSHzEXO"
    b"/YBl+uBuyB7etega/wDst+NtfvGuNO1/TookU4im27WPq3vXNrLY1dNpHmc/xG8fGNRY6N4fkMhwqJgvn6VXn8Y/Gay+a78G6auP"
    b"78O3P6V6X4Q/Zj+IegeLdF1DxHrWm3dlZXMdxLGqje6A5wcV0vxq8E/F7xb4yn1HwRd2X9jlt0NuWUImOAMYyMda3jTdtWYyai7M"
    b"8Fi+KXxPafyD4L07dnn92OP0rO1n4y/FrTLyOx/4QjSPMkG5D5PEn045r0ObwR+0LZbzqNlpLhcmQmP5nH1HrXLXV9rnia903w5q"
    b"WhjT7uCSXy71Xyu5u3IyPxrRUZWuTzx7mKnxh+KYUG98A6W3HOIhxSH4z/EIKSfh1pbZ4xsUZFdzD+zR49F1u1XX4rKyIDm4luC3"
    b"y9SSMDHt1p+rweBvhyHsPDGk3/ivXnIW4uJGJt04wCB2496fsaj2QOpFdTjo/iX8SLnTxeWXw+0eOdn2rCyg5H1/+tWzo+u/H++l"
    b"inufhzoMVtuG8qys23vjj0rhNa0f4g69YQavJqCab5jMy2sa8oAQB834+nasS4Hi7QLVZ7nxZfTSlvmjWdhhfWiNFszjiEtLn1Rp"
    b"/hs20DXFtptoLyVPNyyggEjODXz74u0zVNW8RXt7rGp2drO0hAii5VVHAxXG/wDCTa64VZPEGp7WOMpcHNOstI8QXwluYFu7xGlO"
    b"JGbJ6DjP+etTKk4uxv8AWubRGZD8G7CGEwtds6n1NS2nwZ0dDu+07SOnNeyQ/D68zlpCfxqVvAN0MDIPqc18261dmv1WocbbaLNp"
    b"+mpZW06OqLgA9+K5W68I69d3B8u0TAbjmvYG8DagqZTFRyeDtaBG2QqR3A61Ua9SL1NlRm9Dytfh34iA+aGMDrktUz/DXXljH7y3"
    b"+bn72MV6nF4M1aT5biZiDzgE8Va/4Qm4EYBlb8W7VbrVHqbLDO2p5LD4G1aMhWeIjGODSz+AtWYbFjXHrXq6+DL8HMIJP1pqeENW"
    b"DFQX59amNeotBPDytY8gfwDqUThii/TNdDpug3Vh4dvoGIDzrsAHavQG8KahjLM2fcVDJ4cuUbyW53nmtqeInfUynhpHjzeFb18I"
    b"CPTpR/whN4RlsflXr7eEJxhvILH2FA8L3Xa0f8qxniqt9BLCysePT+E9XVQIlBwa2LTQ7+GEeYozj5h7V6Yvhi+6LbN+VD+GLtPv"
    b"W7kn2rF1qjldi9jUSsfB/wAVfDp0Lx5qFgE8uOQrPGuOMMMnH41yjQmMfN1r7E+Ln7PWr/ELVtP1qDVbDRrayjdL67u3VAkfVTz9"
    b"7vkdvevLPFn7JnxitYP7Y8HaL/wluhvEJItSsGUqwJwBgHrwa+gwk/awTZz1E09TzHSQZLMptHHtTWtnJICqCK+vPhh/wTr8f6r4"
    b"UtPE/jr4jeHfAtneKGA1KZRMM9tpI5ro5/8Agn/8ORvWP9sTwsJYziQPEgUH65rs5LmVz4eS1lZgHCkHjinSj7GSUiDd/wAa+v8A"
    b"WP8AgnVr9wom8DftBeDdfXG4j7WkJx249K8z8W/sSftHeHgxh8OafrMIBxJYXqyFsegzQ49APP8A9nXwbceP/jR4c0a4i3xG8WaX"
    b"0CLyTX3fpsUC/wDCXeIbXKtrOvQ6NZOf4ra3Hzkew9a+PvhS3j39njxTP4s8UfDDxIs0VtNb7hZkrCWGA+R979K9u8B/tEeA/FGk"
    b"6X4ZtrqW01LT7W5KW91GRJLfyn74Hdf5VV+WDY7czsijKWaee5TmN55CpHTG800ynaX8tj7Cujbw7PbW0SshGEUv6bsc/rmon0Vl"
    b"6ZHc4FfKV60+fRHcnVhokY0FxlQrwv8AMDxVBtMthIzR2q/N3I6V6loXgSC/0W51O4lZBAvyg9z7VzEmkOJG2jjPHFJYipBESqzb"
    b"1RhWyRWq4WMD6CrMdxyRFEQK0xpMnZCcdKfHo8xBd1/CspYmpJ7GkalRbIzZLlwuNnJqJpZnjAWMjnrWwdMyMMgBFKumk9eg7ULE"
    b"TH9YqrSxV03VdU007rKYxHuVPNXYPGnitdytqkmCc8nmpINPU/KB14pr6WkbEvxT9vPsP2tR9CO58c+JQm19WcA8ZzzUP/CU+I2j"
    b"JTV5CCOxPSpX0e2kGFwT9RSrp6xqVRBgDB5FH1mT6EqpOPQ634X6nqt9qqi8unl2kEbj096+irDebUMZOeOCK+e/hlCU1iNWKruP"
    b"H0r6KsQnkIpIHbFexh5uUE2cU5vn94uWzPF8xkJHoKnZzJyeAPU0xVQLkODjjiknKCMlDzjv0rpUiuZkE0rPEwBOBWJDNPLqUasP"
    b"3e7Faio4jdCclzmq1tEYboSEZC80tzCUkpGymlpb3pvVJyyYOOKzbmF59WiigfIj+Y461pT6gWj2xg59Kp2M3kO88i5diecdqo0c"
    b"9C9tPm7NuDQyqlwiAdQTmq0d3tuVkGeBTby7MkySgHK9gOaN9A9oyS40pri7jugOE9ar6zpp1DZE4ICnrV1NbhjTMwwoGScVzd14"
    b"mvb/AFTy9Pg/0ReWYjHNNabkOcZbkF7pc1vdQRW0BZS43v2Ap3jpf+JVFGgwDIi/hmrdz4isbBPOv5VX69c1wfj7xxNqdrHb2ULR"
    b"RrIuHPc9qHJBGUInpc1hDLaxLKPlRF/lVfxXqCW3hHUp4DwlrIAf+AmuHsPFOu/ZfLu5A5wOT1HHSsLx94t1Sw8Aa1uO5RbSEH0y"
    b"DWcZXloV7SL0R+biSvJ4mvZydxkv5XPP+0a9wsJDcaFGMgHbgD19q8J0Bxc6mZ3GfMkdz9cmvatNlH9jJ/fUDrW9b4TWjqyo32fL"
    b"JdSiM5/Gs65iQRl0yAOnuK01VGk8+dAyk9SM1U1G5jmJjhTCoOwrl16HRZMz1JbgUHrg9aIkBIIPJ704qR1rvp/Cck1Z2Im6dKhc"
    b"Djd0qwV61BIhYYB96rUk8/1Eka5Op5xnPtU2nKsmoWSkZP2mMj/voVWvyZNZuXBH38GtbwrDHP4q0W2bA8y9j3ZHGN1JoR+md3LE"
    b"PhdYID8q2sSNjsdtefXvhrwBdaDdXN5qarciPMSRvncfetz4r+ILHTPDGk6FY3AEjxIXCdGwOM18pavqnj668QXdpYoskAfqD0z7"
    b"elZSnGmrsuldP3Tu/DfiN9N1xrNETyUcqD3I7V6pH4/0zTNO8uQKSUxivEvDHhrU5rlZ9buFhYDORxz6V2E2jafcNtluwfxOK8zE"
    b"YynNnTTv9o5bxZ4+eWa5W1+Qvlc57GuASSNpBK4HPUnsa9J1X4b6LqsgnfVPJI7A8VJafCnws4T7ZrTFR94CuGri1ayInTlJ3TPO"
    b"LrT7CfFxPsfd8vTrXTeHvEiaSUgKFY05A7AelenWPwt+EP2YJd6pdscfdBwM0J8LPhPBch0vZmhHUF6454x6WHHDSetzwTxlfHUf"
    b"GBn3EpIu/wBq5zVAVkMhkOCO9fQHxO8I/DTTtGW98PO63afL87Zryzw14VXxdqD2LkRbeN2civWpYiLjqN0TgItSmtfnSY/L2zU8"
    b"XimZjiNAGr2EfAHTyf3uoMRnnHSmSfArQUOEvGyDSdaHcn2J5DLr93JkOxGfSpYNaYnLMxwM8mvTrj4IaevMV+wGKgX4IwscPfNt"
    b"PQisnODd7k+ya6mhoOrrc/DG7ndHxFKSa89uvFUwm/cOyg9+lev6N8PoNK8E33hv7U7i5fO8muPn+DMUvIvyDjHSumVaKirMSptn"
    b"AzeIbp5Q3nsffNW08S31zEsF3dvLCnIRjkAV0/8AwpWcEhNQTPbdTH+DV+ACuoJkHIA7/WuZ1IbtlcjiUE0qxe3juIHz5gycj9K2"
    b"LbT7vQvB+oPPaGO3u23JIR8pPtXRaP8ADv7NAkM90CAB+dSfGrWBF4AtPD8KhIoyNmF5z3yauhVjKW44pxdzqvhLqmpRfDq0t7K1"
    b"muVLvuWPtz0resG8T299NJdWl95LEeWnPyCofgLrlv4Z+H1jM8ZcTDD4H617Tofivwrr7GLftlXqrDArrnVitByp8555p1zqtkbu"
    b"6azu9hgbZuJOH9q5/wAdp4o8YWdm+naPLHsh8qcbeXPrX0EltozKU3xFDx94VJFHpUShIjCF9iKylVXQuGF7s+TvCXws8Y6Pq8Wr"
    b"xQsjRvvAbotdD8TI/FniPQLrQBcp9ok5LpkfN7V9LxQacylv3eOnUVUk0HQZWIa3hIbk9KwTqJ3izR0IxPhLR/g34it4mlurm4ku"
    b"z92RWOV+laifBf4m2tpPPoD3K3Ey43k/KwPXNfbcPhnw0DuNvGuOlXl0XR/lCOUQ/wAINaQnUT96QRpRR8ir8GfF+u+BrDwrJIkd"
    b"9bN51wxPBNSaZ+yv4phgWX+2LbeeGUnkV9L6Lpulv4l1ZC+Y4cDAOOTW9/Zuj5Pygf8AAq6Kk2+o6clB6HzJB+y/4q2gjWbXketW"
    b"Yv2ZPFm0q2qWoUj726voxtO0rnDuPTD1F/ZGnumFmmA68SGuKV9bM7o1lI+dD+zX4niY51SFkA5NZl18ObTw8vnalqihrWTzZHAy"
    b"Aq5J6fSvpeXQbXtqFxtPVS/FVV8FeHrh3N5AjW3lu9wzdNgU5zmsbybtcU6jZ+bfx+8W+B/GHxBl1mxvDFaJbxQ7IlJYsowx6dzX"
    b"mp8S6VYp5eiaO5LHLS3BBY/T0Fa3xAl0R/FusT6XBG1q99P5TJ0KhyBg+mK5V5rcvkRY5xXv0mlBI8ao37Rtk1x4g1m6BUuIkPPy"
    b"jms8vKTveZySecmrEsg4RRyTwKZJBJEpMwwT2PWtCSIyE8E5pAcHimk89RSbuaA8iQN/nNNJHXFM3GgkmncB273pjMcUHio3YAdQ"
    b"aQmI7kc05GyMmoCcnNSqQB0oJtqSbueKRetIDmlBwaC0iUEAU4fMeBUOaesrIcjtQBIQR1FJLHhdw61PHKsw6YNIy7gUBGfrTsmC"
    b"V2fcX7Gv7RtrD4Mm8N60hutS03CYK8zQj7pPbPB/T0rtvGf7QnxG1rVZdL8JXH9mxIrhVz87lcccfwndk+m2vh74B37aD8YfDt1w"
    b"kM9yttOT0aNuo/QCvvy58NeH5tTGoopjYBgyiDnBGDz+tc8pKm7GyTejNr4BftCeKPFhu/DHjm7iN7YmP995mRhlO3kjn7pr3Gz1"
    b"r5C0EyeXu3Erj86+UPGb6R4M01dZ0CMPN5yJKWgw7Z6E56gYPr1rFT416kljKba9uEjiQl1Y9OPrXpYGmsRfmOHGLkd2fTHjb4ra"
    b"fpEc0bbZppIyFbdgHjFeM6p42tb6KGCCWJZ44fMYhQGLZP8An8K+er7x34s8c69G9rMBbRMwd3bjnp/KqUGtavZ+K9sxZjECoA6E"
    b"Y6V6E3h4e6cUPatXsfQ/ivx7feIdCGl3WvXEZSMKhj4YH3557Vw/hTU9X0y2cazqjXEm47XJ7ds15qfEV0b24LXBzvztz0zVeXxB"
    b"qrsQkkpHYAHFe1hJYd07OJ5OJhiOdtM9wm8R2E1oY7tzMd2cDisSS78MX8jRvpkhkUgAk8GvKhrGtMu3EwHrtOaEu9c3HCXB3dTg"
    b"10rD4Z6pHIp1qe7PWS/h60RFGkw7d4BGRXL63qV7b6nMNJimjtnO9VjJA5/rxXHvLrTH96s+B6g10Og+KtW0yyNopg+WQ/65ct0H"
    b"rXFjY0IJWWp2YF1W2mz6p8iAZOwGlMMB/gHFcQmq6gOfPYdqlTVdQUZeVyG6Zr8s+vUmffqrodkscBYYQcelOaOEc7ORXEPqepx8"
    b"xzYp6azqjLkzdOtOONo9RKs76Haxi34LcU9o7Q8qw9K4ptW1F1+WT8aWHUNQ37WnI560pY6iivbtnZIsXVjgY9KeXt+BgNXHtrmp"
    b"JcCNpBtA646059WvmwIyNx9BUrG0g9vY6zdbk5MYrC1WVDrVrGqjbncayTreoglJH4HbFVZL24lmEpbDL0wKr69RIlW7Hdr5GckD"
    b"BNKxgJ+Va5CPWLopt8zLe4pj6tqanIlH4Cp+t0milXdjs0EAPzdT2p5W2PYCuEOtao7hI5fmPoKUavqqOY5JDuXrVLEU30F7VnNf"
    b"tN+FpfF/wzv9K01JGvISJ4BHIUw49fUGvkmy8R/tDfAzQ7W3h13WPD2nXpCW8aT7o3IBOQvQAZ/UV9rTandSt+/fPr3rA8ceGtE+"
    b"IennS/E9obyMjap3bWQf7JwcdK6KOYxovyOWtGNRnxbqHjLxX49Xz/GXiDUNWlViVae5c4z6DOB+FZUtnbR5HluoH952619ZfDr9"
    b"nDwFF4oltA8s0Qj3KsvzluTwTxj8q9Su/gr4Igt9q6JaHGQAYR0rtlmUehtTy+U1c/Phbu8tyWs9QuoCeMxTsuR+Bq/YfFP4laA6"
    b"HSfH+uWu3gBbpmHt1NfWfiT4BeC7gkx6VFEec7Plri5f2ZPCNwWaX7SCScbJMYprHp7kzy+UdDg9B/bI+PmiPH9t8VprECcNFe2y"
    b"yK69MHNe2eAPip8L/wBoC7tm1f4UWWj+LdMPnjVLFRHG4Ujqo7nNeF/Er4G6b4R02W/027upipAWOQ4/XvXafsmeE7y2sdY8SyJJ"
    b"EJ9lvEHQg5B5ODVTx8eS5lGg6UtT68t7CzuAHlhSQE55FSHRNOkkwbVfXgdK5ux1i5sUCBi2DwCKut4iuouy7j0C968upXoy1O6N"
    b"ZJHYHSrW00LZHGFEzjjFZf8Awi9k2GFoGHfisweMbhrVY7m3YIDnPvT08VypGJBDIUY8Gp9tSkrGUJJyuy8fCljkEWwHtTZPDVoc"
    b"gWigVRHi65eQLHER9e9Q3Hi+eMmNsliegH86FOijd1YrQ0IvCWmsCzWmfrS/8IbpxYn7IcE9BVW38V3LxhmhKj1Aqb/hLAM5Y5Hr"
    b"3NNOgylUiWY/CmmRNuWy596juPCWnXBxLaHb7Uz/AITCLBBl59hTP+ExRZMo5PsRxin+5D2kRY/BOjIcrYyfnUEvgrTCCTZSbc8n"
    b"pVg+NNgBLYz0OKf/AMJhEyfPORkc5p2og5p7GVZxWnhzX7QWVu7B1JIPOMV6TpvizSECrLFcI4OWJHFeXS6m9zrMWohgUiBXIrVb"
    b"xPAmGBJB/wBnrW6r04RsmefOgqjuz1JPF/h18hbl0+qkUDxVoZkKC+IA74yK8v8A+Ett87WjB57pSr4n0/dukIH0WtPrVO25P1VR"
    b"PXI9f0EAbr4jv0qNvFXhpXwJ3cnqAteTf8Jnp4OAnsPlqJvHdqrY8tB6/LVLEwD6tFI9dbxR4bYbo7mQY4IIpieKNA+4Lpto5yRX"
    b"l8fjS0kGWjiYDp8tPHjSxGV+zQ4znkU/rNPuS6ET00+MPDCkx/anz13bajfxh4bJLG6ck9OO1eU3HxB02JmjFnE5zwAlTxeNdLdA"
    b"5ijAPYr0pvFQXUf1aJ3Wp+NPDiZVruV1PVUQkn2rDk8ci4Vrews2tozwDt+bFZaeLLR03RRRAeyjNN/4SS0J3/IMdttS8RB9SXhI"
    b"t3JGv7JpPOuYLmduvz5I/KsrxJqlvcLbxwWMkahwRuGMmtFfGNhvMfmxcdgKxNd8S2t9e2cEcYKq4ZyvQfWs1Vjfcp4ODRuxX8uN"
    b"x02U4xmuP+NutXUPw21grpzRr9nf5s9sV3Q8TWAVQpRRgZANcX8afEmmj4Z62Ww263KgEDkmrjUipaMbwdOCPgTwZYXdxdRt9lm2"
    b"YLA+WcHn1r2TTxssxFJC2cAEEYr6H+EGm+EoPh1pAudIsjI0CuzNGN2T715x4vtNMufFGofY4lit0fKqvA/CumVZSWgRpKOxxT2U"
    b"YssjG70rnDI6vcAKPkGGB9K9Aa3svLKpGQQODXHyQQPczx4wzcGskx8piRRErvU5Bp4ikJxj8a9f+FHw40DxTpV0uryvHLDJ8pX0"
    b"rth+z14Yk3NFrLJ9T0rpjiIxVmQ6DnqfM7wSdlPNM8h1G5hxivpCb9njTOUg1xGz7Vn3X7OOYG261GDtOOO9V9Zg+onh2tz4xvc/"
    b"2xcbAMFyMV0HgyIP4v0bcv8Ay8J+HNdl4L+Aer/EHxLr8VlrEdsNKuzAzP8Axkelei+Gv2WfEuj+KtP1SbVobi3tJQ7rjrg+tEq8"
    b"WtzF0W3oeveI/D95qk1rfFyYbeBVOfWoNI+EzRyyagJcvcYbr0rv/E72FpoqQW4CklFxnmtq1nt1tYAoGfLU4P0rza/7zqd1ClGP"
    b"xHni/Da5ABe4DfjSn4a3GMiUH23V6Ol5YStt6NTTqWlpMYfMG5eo71wvCxe7Oj2cDzZvhldt0mUc+tN/4VlegAC4BNelf2ppytkS"
    b"fjQNV08c7zg96awke4ezpnmT/DTUogS0qnPT5qqn4c6yTkPx7GvUzqNgz/PLgfSni50qTlboYpPCR7lKlT7nkF58KZ735L0bl9Ov"
    b"NSWXwjTT33W0GwnuGxXrn2jRQMvcAn60nnaO33ZwSPfij6t5icYHlUvw51XcfKmc89N1Sr8O9TWPcJSX9C2a9SE+l4KmYZHoc03z"
    b"tOU8zCmsKurFyQPLV+H2ssQZJDjp9KdL8PdTHEcjHHqetepebp2OLjP1ppfT883Kg/nUrC+Zfs6fU8qbwfe2wFkAQ0hzw3U1LB4B"
    b"1NfkaM9PWuy1W5s49csws6le5961vtFscnzl9uaueGutzLlhc8wbwRrAcr5BPPpUE/gjXVbKwZGfSvVhLbNgm4UfjUqG3bgT5Geo"
    b"rH6o3uy/Z02eSp4J8Q4JFofTk1z/AIx+D+r+J4Ybe6RkjQ9F5/Gve5RAqljcqo6ZLYpi+X1S7Vh6g044Vwd0w9jTPIdG8EajoXhu"
    b"30SCCRjATtGOgNLD4d8RwsWjt5VbsV4r1GKZm1PyhOOUJP0q8IT1WdcdfrWk6Mp9SFQg9meUf2f4zjHAuenQE4pUi8YqhHl3YI6k"
    b"5r1qJJc/JMvPqeBTG8wZ3umTwOaj6vUXUpUorqeVrdeMoVwj3h9RSm/8dHhZLta9YS2WcgedGnXrUDxlHKlgQDSlQqrqJUot7nlp"
    b"v/Hi8tPdHninjXfHkWDuuWxx0PFeqbUIx8p+tNeBSvIU+wpQoVG9WOVKKW55ZNq/jCP57VpvNk5kIHJPvVJ/EHxB3NlroYPoa9C0"
    b"GJZ77UMNzHIAcnp6Vsf2bIX3qyHB56V0TpVLbkRoRfU8hbxR4/AEZ+1HHHSlHibx/Gck3e1uh5r102wUYZUb8BTDax5BGzA7Vh9X"
    b"qPqX7FR0TPIX8X+Ph8vm3fHcKa5n4j/EHx1o/gTWL2e+u4onh+zOSxXPmZGPxwa+hTZQngxIT9BXz5+2nObX4d6Vo9vlDf6krEJg"
    b"BvLUkZ45+9WtGhJVFcipT5Y3ufE08m6IAjaOvNLBos9zAt7NLFaWmcedKcZHqB1NT3l1Yae2/ZFqF4DnyVI8pfqe/wBOKzb271HV"
    b"plkv5flQYWNeEQegFe+lY82TuTS32n2AKaREZZc83Ewyx+g7VnSSTTFpJpGZ25yTSw2slxJsgTPPXFSyxQ2o8t2y49DTEVmUjk5p"
    b"pIFKzFiTim4oAUtSE+ppDwM02gBxbjPWq0m8Yc9G6e9TnpW5ZeCvEGpeCLrxutuo0XS7pbRpGOMu/wDd9ccZ+ooE2c4DxmpUORUb"
    b"Lg8YIqRPu0CTHUUDk07AzQMFzTsetJQM9zQO4uWU5U0gmbcCCc5p4UHioWUpICehoEzW03VJdM1Cy1WJiJLG4iuFwcZKMDg+3Ffo"
    b"7bfGLxDqWm2tyul2KrNCjjanGCor80G3spjXGWGBn1r9HPgjZ6Z4p+EnhfXpYWE1xYIkqjoHT5T/ACH51w41ySTidOHXM7GV8QfF"
    b"Gv8AiTT4lawhcQ7vkjQDdn/9VeE+JrzVBbXNpDps1riM7m2HknsPWvsOLwlpMQ+ZGPtmkn8CeG7qFo7jSI3zk5xzmlhcwq4eLjbc"
    b"1rYKNV3Z8k/DJreGyRU+R2f96H4JI+tdLrr6dp15HcSp+9uHKptGTx/KvZNZ+GHg3R4mvl0thMT/AH9o+tUZvAHh+exvdV+zNI9m"
    b"qmMM24At3rZYxy1aMfqrjomfNVhYSTa1cTmN8vJkEg446V29roOtzKGs7iONfQp0r33QvA3h9tMgna3jd3Q7vkHBOP5Y/WtGy8Da"
    b"RGWjZdgfndjhatZtVp6RRDy1T1kfPDaD4njADarGPpHmlbw74iJ3DxAEHvFwK+h28F6OH7tjvgc1LB4T0CNy8tuze20EUpZ5iWR/"
    b"Y9NnzRdaTrMSnHidZGXkgQ1oaDBoP9nr/bmmyXd1uOZUfAI7cV9HR+EvC88hE2loc8YKivHfF2j+EE8T6lBZ6g1osE3ltD2VgBnH"
    b"tzRDMqtf40H9nRo7Hfkqw2qBmo3L7BySD2qXZHHJwMj61JE8I+WQZAPFfFRppM9X2dyCNA7ASYP406QRriNSBk84qdmhJ+THpTTA"
    b"hO4yKPqabhFA6SG3L20a4iyTjrUVvPz85Yn2p9wY2XYpHFR2a24BaSTkHualJXI5dRZCRIG2kfWmyTyxuGg6qeMdqmZ4nGM5qUfZ"
    b"40IC8HrWihEXsrlWO4HnB5iATyfelhMMtyweUJGe9NeCLzFcD5e1JtXzG2gAGl7iY+S2hPdQCNfMs33YFV/Pm4jZOcZJp6FgMb8A"
    b"dqVAC2WPWndPYFC+wQQ3CyfaVkC7eQMZxU8ly91uYAec3GQOtSieCCJl2qd386rxbhJ5iDOPSqb0sU6WhA2n35J84j5CBgVJHaCM"
    b"MrtlucVPJNdEbpUAJ96hjYsc7uevNTbUlUddSTwPBLb+OAzhsPAQMmvRNTt3WAjHJzXJ+CYnuPFtq2MhQQT9a9U1fSW+zljHgetd"
    b"kX7p7OF0jY8f1KOQuSVOOaxLkrEpwB0rvrnSyUkaVcLzXnmuSJCzpVJ3NakUtTmL/TI9fv4rKePejNk5GRxXbaTpVnpFslpZwoiJ"
    b"1woGT71n+G7YiI3jKNxyFPfB6/yrVM/lnPOTWVWXRHmVmpMsRpBIxM5wuDUOmoskkjT4SMd/ao5rjeuw4pGknZQAuATXI2kzmUNS"
    b"1PdwJIUjkLRDgFvWrNlrSiHyTZCREGA+OM1iSoznBFXtPkaOB48fIxArRWNFBJlkyGNjcmHK+gqAS2tzMzm3Zf8AGnz3DIpjUrj6"
    b"c1TVZFcF3AUn86GosJRijTnkjt7RZIQxkzyOwqG1urdYSZ4SzHnIFEbwxMMSq2ffiiSaMBlBUZ96a0FyxK63UN07NFCUAzjcMVPb"
    b"yOLcMsCEMccjmqgjjViWfgnsak2zmP8AcTBRzyad30ZPs0yK4mJvggjyQMn0FTRJFcxy+eozjgf0qmUKOXaUk+571OGRY/v/AD98"
    b"Gp1vuJRSJYIE8gOoIHpnmpyhkWLywB6AjpS219apb+S8W6Q9D2BqDz5kkLLIMY6VWr6j9mnsX7i3nsIUvLlbeSFhwFPP41kvOl3K"
    b"fJTaM8LUs8iTDAJwvYtkVUE6QPu2g85xU6oXs02X9gWHLWas4P3jwAKtgRwRLINMWbI4+XNVl1WEgPKpPoO1XLbWIzDJtmCFhtUe"
    b"lN1HtclUlfVlOKNZ42uFgREzjA6g0lva28twqXKnYThiOtV5HmtpzJ5q7Cfuk9RTRqESMXMgBx0zUuc7leyijUOlWFndtIbNxCp+"
    b"UuOtJNYWsmZpIgsbngAdqoT6pLdIpnvN6AcAn7tQPqyPH5bz5HQYPShOT3Y2oo2Gghto9tvEMf3u9RXVnCUiIzufrzwBWauuWoiC"
    b"tOCQMdRRH4jsp5RALlN4OFGRzVXlexNos2bXQtGVGmcuGAz7ZqpaxWqzO8EbcgqwxUMeoobhMzAKp5Gau3Gs6ZDLHHb/ADbzhiB0"
    b"ppTfUcYxK0llGk4aJTMMZxXC/Gp7M/Dy8RyySyYjjUdzmu+uNTcy/Z4ExnBDY4rnfEC+H7oC312ISFHDqhHBNbU1O+rL9kpaon8C"
    b"2EUPg7TreXJlS0X5Ccfw155qsDxXt48iFSHPGe1eiyeIdFgSCDTrlDI6hVjHQH0rh9d0+4u9Ukiur6GJ5DlQp4z716OFvfVkzgoq"
    b"xR0+282FvMwFI71zN7oUkN95i5ILda7nQNBliv47a/1BFikIXcD9z3rstd+F2iQQ+daeK4rqYDd5arweOma651FAysn1Oc+FaMJr"
    b"yyaQoCu/ivQ7W3jjJM07MD0O6uF0m3udBuTcWxUmQbCcZrqdRm1mysft+paK01oF3GS2ccfUV5tdSqO8WUmoG7PbWalTayurY5ye"
    b"tULm4u4bSc/aCRtbHPQgVmaTrR1GJLyOORLfGE3jkVZ1KG6lsJ2tYXcmNsADrxXNB1Iys2W/eVzyn9nGRpLnxZqBkbMupuDjvz1r"
    b"261trku7m53bjwhNeNfBnw3rvg6y1ePWLNoWvLx54/oTmvUYbq4kUSwsSR3B6U6s6j2Y4qKNrUbKOaFIrtXEynKEdKzZ7gRP5Bup"
    b"FfOMA1UfV1tJVNzJISTzu5NQW+p2d1eSPI4+f7gPrWaq1IrcUknsbUbtbJvjutz9smoIriK3ne9nQmSThmFZU97b20h8yfOemDSQ"
    b"+IrBVMU53c8Ue0m+pFrGo9/I5LRDjt7003k+4Nu+UclaopqdqXDJOqJ6ZrQVNJkgaddQXeeiZ4pOtNaXJSu7EN5rZQFoumMEGoxf"
    b"yyQCQD5SOOaa1rZSNxcLk9i3FSXkVpa26YuI8egNT7Sfct02uo1JxgGVwM+ppJ9Sjjl8uN2aIDIPvWfNc2TYDzDHUA0LLaPj98pB"
    b"6GhVZ9zFxbeho22pLNvzKUZeetJDqTvH9odySrEYzVT7PYAb/tSsxOcA4xT2ih24WVPpuFT7Wp3GoyRJfW11q80NxHfyW0asGZVP"
    b"3sdq0CxnineN2PkYVuev0qpCpMQEbDHTrT47doGOMkSdaftqi2ZXs5Mppp8U04u2vTuXorHIqd9wUuZjjHAzVu90u1jhR4Q7FsZA"
    b"7Gqf2SZRhlI7YPYUKpWm9yJQcdR1tLbMPmuWVgP71V31hkfZFK5PTO6q89iFlBMcirnnikmgtwA0Mbgg96TnVj1MXz9CTUory8g2"
    b"yzykdcBsU7Smmt9qi5kGB3Peolkk34kkIFKQqoxBPP8AFmkqtTuUo1GrliTWbwXO6N28zGwN6ilu9dvrPy99y7s38KnOPaqJjiYq"
    b"yTZ7E+lRxx2yF2kkLyfwE9D9av2011ItUNKTxPqOwsHepIPEE8xCrcuZD2PasCVnlJQ3HlL6AcZqR7aWLY1vKS/XPvSWJqR6kt1E"
    b"b8uuXyHZ9pyR6VFH4mvEfcbh39utYKf2nFcmV3jJYcqT1p6vfIcOkW3k8daf1mowvUfQ6OXxPfBB84Ck4psuvarbyKTL8rrxiueW"
    b"WfeglA2hgamvLuSS4OxQUA+THehYqrETdSxJp+raraS3Lwz4kuJdxJrVg1fxHkF7lSDz15xWNbSJ5mLoFR14qGS+xI3ksdueKcsf"
    b"VZUZyS1Oqi8RaqMK6I2PU0f2/qiSb2tYip6AGucW8DFRuyTVj7TIfkJ4pPG1UPnnc6SLxJetLHuVI0DDcBzkdxXyF+2F4p8ReIvi"
    b"cvhpboRaXo9nDJCnTMkqhmY/yr6YaVUJZ5CAOTjrXwz8UfFGpfEz4g6tqyboLWKc2kYk+XMcXyqzfgM4r1MrryrzfPshyqu1mcYj"
    b"WtkGS3hEkrH749e9SyWckkf2nU5VtoCcBSfnf6CnvcWWjyMlk8d5OODIUOwfTP8AOsqeSe6lM9zIzsfU9q+hOct3GpFYxb2S+TEv"
    b"THU+5NZ5Y5ySSTTgPakPHFGwmwBPelJBGaSkzikAH3oOMdqTBpDxQAhPbNfVXwRg0fxr+zB4p8CXNqUaynmncr/G4G+OTPXOePwr"
    b"5bsrC81W/t9L02EzXV3IIoowRlmPA619q/Cv4fS/D7wM/hdTHPeagp+2yKDtLsMYB9B0zWNWvCktWXGN9WfDzHHygfd4P4VLuCgD"
    b"Bya3fHfhDUvA/irUfDeoxqsttKShU5DRk5Uj2rBUZOG6jtW0JKUbolq7JQvFB+XjrQCemaUr3oDcVRxzS4FA5HNGKAHoKWaPK7qa"
    b"lT/fT3FAFLD54OK++/2RfEX234GaVbISH027uLRhnJYbsg+3Wvgh8hua+nv2NPE5s9D8SaIYyBFdLdLJu/vAAqR07dawr2Ubs1pO"
    b"0j7CTUJhg5B9qe2qTKm4dfWuDHiuRPmEwP15pV8WO2f3wwfUVwqtDudbrtG14uv5bzTwkpAwcKfXNUYHa28OayqncNyqc/QVia1r"
    b"9xPGqFVZQQQR61FLrmoLod/CYspO43HHINaLEQWhjz3dzufDd2qaRAoTsDWk1456AelcFofiKeGxjiaFTgYznrV1/E8+4FYkx3G6"
    b"pdaDehoq6itTrlvOoK8/WmG/KgjaM1ya+I55AdqKp9zkU4a5MmCVRj1Jpe0gUsRc6kX80oChQOc8V4t46+HWqat4q1DU9N1G2MVz"
    b"JvId9rK2ACCPwr0yHXxIm9kQKp+bnkV5L8QLjVm8UXUunyyiGQK42cg8V04ecHczrVVJI9QaNgvGTUQgeQEc5PWtPyCFBfhGOASa"
    b"lFnFM4CsvHP3q+Tsu528jXUyGtmhH+szSCCWQ5Vt3vWxNY9C23H1qJWhhYKFLHOMDtScOwODbMprScfKSTTVsmRsetbM23BY8H0q"
    b"DMRYZPNJU2yfZ2e5TW3aNgTIBj1qVhGx27gcdastFG/AbFRjTlLbhcKfajlaB05LZlV4AeVmBz+lM2bOSavG2hjbazg/Sm+XbZZD"
    b"zngH0qeWzE6M3qUzGrr9/GaI7ds4SbP41YFvaxLu3kj3NOhjt423hgB9abQRhJMpT20hG1nP0pYoZokwkn6VeeS1YEButQf6P2mI"
    b"qlZastxtrcGS5kQIfnYdMVGbS7iP75CvGcYqYPtGY5gw9c10ngTwxfeNtZ+xwSYjgw07sfur7deaXtE3YFFyZpfCXw5qV7q39qGF"
    b"hawjJcjgn0Fena3eybTFAuB6da6eHT7LRdKj03T41jSNQD0yT61xPiK/itEcFsNya6XGyR6+GXKtTjvFNyljprSMQGcmvGr+Q3c7"
    b"FjyzYFdp4u1wXcjQPKSi8j2rhbOaG71WOCMnajhj9Aaa9xXYYiooo34nt7aJIjlSop0jhuvHHSp5ILWUkOfxzTZLW3U5LkcdzxXJ"
    b"KpdniurqVgmTncKmjlKQHcysoPrUwsoTjMnykdRzUBtoFBVTnHaolUQe0uRGYkbwTtJ4OKhFzNuG3d9BWkPJEHlhQcVXaJecduTj"
    b"tT9orETqPZEJlnY5BGfSmlpyNrLnHcVK0kSKAQQe9KZ40Tdz+VCmiedsiUSEYyAahuTIjqiPubqauLeW2QQF465FDz2jtvxlunAp"
    b"84SlZaFGOa5DAMM1P9qlT5MYBpzMuMqKjO1mz3IpKpqZ+0kNlaQfPuBHtQPOZMqApp37teQRn0p/3hxx6+9DqN7E+1lcrGS7jblS"
    b"CeaU3FyOWyM1MycfM2TnNCohByeSPWkqrQ/asqK0vPlggY5qPMx6HBrTFuqRmQHA75qnIv8AHGQwHPWn7ZhzskhjmukCBhlexNQS"
    b"RuxbKN8nWpLeWTd1Cj61biuIPuySDB44NRzPcl1JGW1xPcH94pBHGc1WuUKDJYn8K3p47YkPAoI9TUZjSQAeWCw4FCqW3JbqM5qe"
    b"9MG2Nt7BxwQOB9as2tiZfnBJHcA1uvp6xY822wD0JFKYo4jhEC7vQVoqumo0pLVnM3mgwSksRIpPocVXTw5bqwkg3I68ht2SK68x"
    b"JxuIpBbQAHkYPemqqQ+Rt3ucwul3hkBe8fFPez1FJAqXRwOc4/Suj8hO0qcdKHhi3bmcGn7YpLzOcK+IlIK3oI/UU2S21C4lH22R"
    b"JPciuiMMGNyuMUzyIGbDOB6U1iLaju1pc5e50RGyw2ox5BXg1FH4ZRh5kxkfPOWPNdh9ht5PmZ1yvrU/2RCqqpUgjFaRxTHbm6nF"
    b"rpUkZItpX46AnNWktdWc4inKkDGT6V0v2GKJiNg3HvTzboPu9u9Q8RKT3CUF1Zzy2moWyjdOSc5we9W49Q1vy2hN3J5Z4KdVI9xW"
    b"t9mVxhhk54pTahUOVAI64qlXaJ5Gupgy3msgeTDcKqbeABwDVcX3iuBf3GssN3bHFdCLDdJlSMEciom01GbB69s1LrtC957GCbnx"
    b"O4/0nUN4PUCprG/1i1jNvBclU755zWwdOjHDHFLDaW6HJx7Ue3YnzJ6szXl1Fzue+3j0Zc1ny2eqSl5HvwMnIAXHFdQ9rAzhVYAE"
    b"UgsoIwUBBDUOtceu5zUNreMhEl3kgZXPr6U1bXUHYMy8DuK6ZLOOI4Azn17VZitsgqQOfesnVihp9zlZIblyAqlfrVNDq0Uu2Mnb"
    b"0xXYiCFZPmUAjio2jhRiUjGTR7WJLunuc35mruwHlYHtVk3epMoSWDkDGa3PL3ZOzt2FIJY0YiRCfwq1WiP2jWjOfY32MC2znuRw"
    b"KtW0N068xYzwcdq2SyOBtiI9iKkZWwAiYI9B3o9rF7DjMxDaurbACDnjFWEs1C7pCQy+9XigPBXmmMxUYxnFS66RXtEMSdxt8piA"
    b"o7VZXWbiHCxRl/T3qvudLhSFypHFKQwOR0Y/lUe3T1F9YsXYfEuoW42vCD3wa5TWbPWtTvZbyDW7i1Ln5VQ/KBW+0jAZcAk0CVGJ"
    b"KoeBk8VpHEJIUqrmjL0y78UWDI0upi82LjEg+9WlJ4g8QtA5awtcNxkDmlt7i3mXf5bcnBBGKlwPuxxkKPWonWuNTUVYr2uqTtbY"
    b"u7JS6+hpbjUrp1G2yCxgcYqRt33SMZ60/adu0YqVVSJdeS0RlQ3Ewnfz7VhEx5C8GrpW3dvljcDtk1YjQmTnpn0qw1mzg+SMmn7R"
    b"MXtG9SjNaqi5jycc5NQPJIyBACP51fe0uFyG60tvpwnmB3cqeRmjnuy4ybMsWzkbtzgeuaWe0iO3y5pAW+8pPSta402ZJ+h2Djg8"
    b"Uyay+YZHT0q+ZGqk7GTLaTxxhvtBx0PNNjTbkNK/PQk1sGyaaPGQB7017SKNAGwSOQfWl7RGcppGRdRvJKD5zIAoGPWnrE7N8jnk"
    b"AdK0TaRzOPU+9Oa2WI7B/D70OomQpN6mfHZ3CPu3fpUpivHjyFIODg1eUBeTT2yBjmj2kepopq2pkGG7SCSaUn90jPx7DP8ASvg3"
    b"xNPLc6nejcVjeVj8vAJya/QdSrgxn7rDB+neviv42eAr3wX4qvI5IG+wX0pmtJgcqQx5BPYg9q9bKKsVUaM5R9otDy/yY4+FFMb0"
    b"qaW3aM4b+dQkV9Ne5yWs7MYcUmBSknpSdRQLcacdqMetK3HNN5NAxT7DNIIJriWO3tYmlmmcRxovVmPQCkIK85r6J/ZS+FcWt30v"
    b"xF12KJ7GzYx6fG6ZLzA8yKc8bSMVhiKyoQcmCTbsjoPhL+zRdaRpkWveItSjt9TudsqQpF5pgXqFJJGHB6kZ69sV71Y2Q0+yjtSu"
    b"4oAufpWvPcRhsg/N3z61XJSQbgQD0Ir5HEYmdWd2z0VCPLqfKf7YnhcWHiPQ/F8CyPHqds1rIcYVWj6D68/jXzsuCD1Ar7l/af06"
    b"x1H4ManeXcYM2nSRXFu2cFZN4XPvwelfDgxnd2PSvpctqOdFHFJcshQpznNPBx15qMtgdKcM969Ah6j6Q5zQD2paBDlqaE88/Sq3"
    b"U/SpYyScetOwW0uJODuwK+gP2M7hJfEPiTSpYQ0b2kUxJ7Nux/KvA5FwfpXtn7It1MnxEvbKNT/pOmupIOOFYNz61yYz+Cy6e9j6"
    b"4/si1xhYUPpxUY0m1kO2W3j49RQRLuV1kII9DTXtZzLuEjdMcNXyE6kk9ztUExs+n2MGUwFA560iW9oluygblfkj1qf+zmmb94Sc"
    b"+pq0unRxrsY4/GpVSV9y40kZMVhamLCBlUHpmkGlWYXeFc892rWNpDGfvqAajnsY76ExLeCIH+IdapVJ9x+yhLQzjo9qyk7H59Gp"
    b"r6RahQCjj33Vq22nNhYzfg44yT0qb+yn8s+ddKc9MNT5qjW5Dw93oY0ek2a4cltyngbq821nXdX8Pa1qGnwWxeH7Q0kZdd3ykDp7"
    b"da9UOkyJ8sTlnLeueK4nX9f0+w1a4s9Ut0kmibaCVyduOK9HL5TbdzCrR5T064sUfaFDMAOBuxQtj5Xy5YE/pXPw69exSCNyWP6V"
    b"bbxS8bhXAx+tfON1Dt5y9JFKH2h2b8adHYTKQyzYbqBVCwubzVJC9qvy8nJpJL64tLlpNwIU45oVaexLmaEthcyPvlvdo9OKhOn3"
    b"JO4TjHqaoreXMk5uGPDCpDqblQqAs2efYVTnURSlfVFh7O+JwZfl9qlisGcYFxtwOTVT+2ggLSyADtmlTU5pM7dpjYdcdaaqVe5V"
    b"5MtJYSls/aTx0461M+mxIP8Aj6JY89KyF1qSZmhVs+VxwKdFd37BtrfJyaTlN6tkvn7l2a0dY8fad34VAlo5+USkkD0qITz+bu3n"
    b"kUq3FxDJuyCT+VF59yOWXUkhsQZPLaQ8dc9qmvdKigjXc4bfzkdqqm6nZjs4GOcUv2qeZNkzc1d5WE0+4lvpErTJB5g+c9R0qHWP"
    b"F13oKHStCupoE6yvG+CzdOtaukXKAlJZVX5Sqlz3xXE+IzGLhwkisASPl5relQqP3mjai7bmjYfHTxt4Xm41SS6tWI3xTfMT9Cel"
    b"dk/xPtPF2nG9tZgkqqPOiPVQfT1r571iRQzDdmqvhvWbnSNaiRnKwzMFPXkGu9JtWO9T7HpviXVZUjeZCWZ22qKk8FWDsJru5UrM"
    b"SV2n2rLmzqmoKiY2Icc/3q6zRFKGbeQpLc5qa11SbZnW1RZayui+9CR7ZyKUadNLli7A989MVeaedXAQbh6imyyyRlEwAzHkZry+"
    b"ZM8/kRWeGWEbFbIHoOajSN8n5eetX1RmcSeYcg8KKAhSVhIB06eufWiSvsZWKnlEj5m20RRQs+TdBMjByOtWMRM+zqM9qmaxgMDO"
    b"WQYHU8UcrKS1M4xQ+cBuUj1zU13Nb2yqLZ1kOOc8YoitbaDLbs9yRT47Oxu8qX+fpmlrcIoqyNBcQho7ZFkP8VU2nvIPljt4mIHH"
    b"rW6NHt4Fzlj268UxtPhEm7Bx6GrTYShc58Pqk5L+SoGfpULDUFbiNfzrqjp8fll9uB1xmoxp8TLv2cDpRewlCxzOy+yu+LGe9X4r"
    b"Sbyd8soU9lzWo9mHYRqCD3p8ml5HyLzjuaakUo9zm3e7WQopJANRyQXcoLNIR710Y0a5I+Up+dNk02dVCttJPpTbuTKBgxxX5+Vn"
    b"kKY7GpIraYDaiuewrTNhJFkc8e9QublE2AE7epHampJCM4affSSnAOPWmDSrxcor7cc81sWyyqQZI5GT2qVpZmYL5DCMeop3TC1z"
    b"Dhtr2B+JGYHtVzF7CNwDHB4Naskka4KwEd81XF3dTK6Sx4YnjA60m0MZ/amoTIEnUkDrmqySTSz5YkKBgLTz9rXKyRYA56VJCsMj"
    b"Zk4z3FS5ahza2ZXe2Z5f9eQvrnpTpLV1+X7UCMYHqasnTY5DncwAORzUfl2ySiR9xK8UnJC5UQw6NJO20T7doznNJNpE4Bxc7ia1"
    b"Yvs0VuwM5Bc5wBzTTcWsSfKTx371nKoug3GPQxhot6es4QepNTxaQ0UgL3ZY9j2q2srTE/McVXe58ttoBx9Knm0M3SbJRpTyj/Wl"
    b"vf0p0VlJbqQ0mQT1zTba/lBxtYE9OOtMur11IQKcnnpQqiRXs3FFpbWRzxyPWnvDkiMjGOtZqajfKwGw7f8Ad61YGpb1BZCDmnzR"
    b"7jUbq7LgiiTkS89cUksyqADIoY9jWTNqcLAqkMm/PXsKgmvC642tkcjIqfaWV2yWrbG2koZtnmKc8cDvRPNBEAsrcnt71hR3kwBc"
    b"KcnnOaa73Ez7zIc+h5o9srAlobJuIJGyduPSoj9mdtocAe9ZbPIr7CffrSPkfMTxR7S5Ljc1/wDRSuRIpI6io2ubUMC2dvaskywR"
    b"oZPMzjqAeadAIrg7pQ5U8AAc1Sk2T7xrNcwK3EnWkF5bsCvm8gVQudDu0gMqoUz0JNQjT7n5EK/MepFDV2K1Q1FuITnfKMfrTWvr"
    b"MMoaXnpkdqzJNMu1bhflxTDp825V2nmqUR8knubJ1GKNeHyvvUX26Nn3Meai+zR+WFYDIHSq3lwlyiAZHWrdO6B02aYvkyGMuceg"
    b"qdL+1I3GUDHr1rMitoUXJU5NRLa28koEpKqTgt6VHs3EXs5GtFqVoGOB16GojcwZwABk9fWnarYeG7a1iTR7uea4AHmO33c+1Zhg"
    b"lRSzNnHXNZyVivZvqXnv4IflwCT0NRyahBsLAHnpxxWWrnz0faDtOQD3p15ePdPmSJVwei8CnFpIVkuhpDUYWTKKMrzk0k2oRQxg"
    b"QOCe59KxWITJI4pqNvYDtj1qJSvsQ5tbI1DrBjII28dsVImujYysoJbv6VjesYBye2KmSNeWC8ikm76maUm7ms1+kzhs8Y5NTRTx"
    b"yMAG/OskQqw5GKbFKY5CDn0rTmKtI0G1JVcxpxjIyTVu0unlQyI5+Uc89KxWgd1LCPr7U1FvY1xAxQnimppGsU0jpk1GJZAJmOPp"
    b"1qwjWjMZAuwjkVz0MU4jVJG3MOMnrVpZ52P3gDj9Kv2iRrfqzWeZWJJuSEHrQTauoxcZJHNZB3udswyD6UAmNyOmKh1Vcvnjy2Ng"
    b"FACkZyOufeo1I3tHIOozVGO5ZPmPWq000iNlWJ3Z703VWxDlCxoyQxxp5gk+Y8bfSoY2VWfqRgYqh9pkPJbkcc0Kzc7ial1E9hKp"
    b"FuyLzS/PgD3xmpTflQMR5IHJqoJCBkDJ7ZqKYuxKkj8Km4NJalg3bMf9XgVyfj7SNG8RaXLY6tZR3EZHAbqp9R71vqJWGOcCsDxB"
    b"LtLpsxk7QM9a6sNVlTldHVgY88+U+ZPGnwhl00TXnh2WS6iUgrbyHMgHfB74rzC4s57eUxXMMkUikhlddpz9K+ttZh+zDzjgZ5ri"
    b"vEWgaJ4kXGpWqyOPuyqdsg/GvpMPmLWkjoxGWxesT50dRkgVH0ODXoniL4XTWh8zR7prheux1wR+Oa4+48La/FJsk0uYfQDmvVp4"
    b"qnNbnkzwk4PYy9wPFMZyp2gda6S28EapKFknEcQIzgv8w/CvRPhr+ztN8QGmuJtRuLOzhBUzqitl+2AcZ/OipiqVNXbE8NUS2PFx"
    b"IyAsyZAHSvu74Baanhv4RaBYbjI08b3TfKBy7FsfrXhM37HXxC/ttLCPWdJfTZHIa9LEGOP1MZ6tjsD2619ReHfDQ8L+HNM0C1m8"
    b"6PTrVbZZSMb8fxY7ZryMzxdKtS5YO5VGny35kWpGkkO0KRk9akiSR0bdIEKDPPeoJUuACOlVJhePkI3bjmvl3VcdDdWM/wAe+FNO"
    b"+IvhK88I6neyQRXQDCSM8q6nKk+oz2r4w8dfB/xt4DuXXVNNeeyiYrHfWyF4nHYkj7px2Nfai+cx2yHpx1qx5kawGObY0bDDKwBB"
    b"z6g16OCzGeG06Gc4KR+dxBx/9bFHbpX0t8cvhV4fiSLX9D06G388mOfysIqN2OBxz/SvA9V8JatpitcCJZoVGSUOWA+lfUYbHU8R"
    b"FWMnQlbmRi5xTww71CHXPzKR9eKlRR6/nXdddzDlfYNw3HFTQqzHK9uah6cgitLR9H1bV7qO0sLWR2kOM4woHqTUyqRitWUoSloM"
    b"srS71S4W1sraSeaQ4VI1yzH0Ar6W/Zx+DHjDwhr58a+Ix/Z2+1eCKzbmR1f+Jv7pHHFQ/CzwHY+HrzT5njT7UjgyOBnNfRNxfK7g"
    b"qwxgDLHJrwcfmDcXGJ3Rwns1eQ0rJHyrg46Zp8TTKMZ69agku4RndIuR70kWowE/NMv5187JtvU0WmxqLGWXexznvQxkJERbPHBr"
    b"P/tePd5Yl+Ue9TR3sMh3JKpI75oSBqTJJ7aZwPm7Y4qm9q2cFz781a/tEKpKkHnFSeW7EOR1FN3BQfcoOkoziY9OKDLORG3mk7Bg"
    b"D61Zm3RHeFGO9RLcRyORjGeMU7ytuJXT3LFuZmlBhfBJwfYV5jrn/CPa7rV9cakdlxBObducbtuOf1r0iKXLDceVOBXmXifwzBqe"
    b"vXl5ZzFd8n70Zxh8c/pivVytt3M612ehXEunxAYALH0qpcnTnXcSpccjJ6VkQzq7bWOIx3p9/Np0pQW7HeeDk8Zrx1JMhp9DTh18"
    b"QL5KsY0xglDipvOsJYGZrnII4ya56O2JfMn3TSbbOBtqxEsO/ap91MfMkrM2JNT8gfv3xH0FZ99rMRRIrWZl5AOe9RGZXX97btIu"
    b"f7ucUNHbSSBTbk8jAq1OKRMZ2ehsajJpLWiq16zSFRlV5wap2+qadBCbW6nlRW+6R61We0R5OBs9Qav2+mWc8Rf7NuC9z1qJVIo2"
    b"jNlS2vLWOdilwzKeAcfzrXj1AupWG4+UfeAqsllbwg7I8ZqlLbG3fzAm2spV4oJVtDX+3xDgyY/Wr9jcWtwWt3lYSMvyHHBPoTXM"
    b"7fMAcxMRn0q1LcEIiLC2OmRSVWLWhk6z2Nwzzx2nlRQqXyOfU/X0qrJeQadbyXl7gRwqZJCegHc0y1lun27mIU8AVb1fw5PrWj3u"
    b"nRsqvc2zxqfQkV00Zq92UnzHm+v/ABN0GcNc2M810pO0CBTwa4bUfihbIHWWwv43J6lOK9GHgvTPBGhWGi/ZIWkihBlf7xLHvnFc"
    b"hqlnYys2LdDyccda+hpY+Cjy2OhYSTV7nHw+PtOvpliWYmR2xscYaumjaG9SJEwWyGVvSuI8YeDrG4sp9Ttk8q4gXepTjJFZmj+J"
    b"LyDQVhuZSJ2BUN3xWjUKyvFakQqSpT5ZHutt4v0LTCsd3fRIw5JPHNdl4f1q11uB7mylWRFOC6HODXyKt/NK+ZHL8dTzXv8A8Ab6"
    b"F9KvraeTZtUMACBlh9a87FQlyNG9WopRPVI7idOBIRjsaPtBEy3EzNuB+tQy3CrgRqXY9hyanW7QFY7iykVsdPavEcNTnU7j31GO"
    b"2JkZiDJwuBzmoYZ7mQkyfKD0I61JPJauPlsnGOhxU9tZQND54dxkfKtXFOxLswEVl5e2GR1kPqeDViG3tIozHd3hY8cnp9Ky51GA"
    b"q5HPWqc5nllZY33EY+bsaJRYrm8slizlI7tSVONrdDU6iONg/APXNcgwvI7hUSPe5H04rXjt5vLVpHGB1w386i0rlRbN9tQiACMv"
    b"f72aHuY9pG4c+tZCqVcCI7m7YOatTWc0RBu5oxuGfkOauzNVsWIrmIt+8mBA4pTcxs/7qUbewzVCNLW3OwIznr65qWGwt54xexI4"
    b"Kt8w9Kj3mTZsuteQxgeZGQexqSeRDFuaUKp9KqxxnUI5CN4Re465FY9ybgKPnbgkH6VWoSdjRmFiBzqMoz6VVtxa2sryf2rIFxxn"
    b"vTZ7OJ7YPGGMnGfapbmweKKN5o42En3cHJFPlkQk2LNqqJFuM249B8v61nLqP2Jt7XTMszchl4FWpZ5XhEC2ajB+9jmpmhga3DSR"
    b"Z2DkAc1MlJis27GpbajYxIsq3KnjPIq5JqOnX8XlpLArDk4NcjF5U8vlR2UyHqNw6irkFlZiRAIGV1+8ehJrOzRXIzQuIApUg59M"
    b"UwWE7uZlnQk9FHUVGsVzcXDxpuVf4Se9M2XKS7fmyOPrRqhKDb2Ce01NWJfaY/XNVzZX0n+qRCMZBq5dRapGgVkwpweR2pyjUJLf"
    b"NpESFHzGqUmP2OuplpaakJP30u8jjaowK0re0vNhKwow5BVsVDNdSxR7zC+4d6js9Y+RvNLDngAVS13EqdmNlhki/wBf8oHrT0QN"
    b"gMA2Ow7VFNe2s84MiuwPByOKklu4IYt8A3duKjqKULF4aXakeYsTEsMEA1TeCztpRE8EnXvzim2uvy4O6FinYilk1y3c7pIiSOmF"
    b"zRoHPbQshLZ1ygb2OKgnVYFEmMkjoeajfxDGY2MVtgj1XBqvb6vJczZeAEdsjpUO2xfPdGnb/Yp1DtcAEdvSoblIQMKyso9BTCyv"
    b"ny7cBj0x3NBe3ddhGD35oUSZPsRRQWiNueT7x4AFSXMFrGS7yCTPA4piIDkRtGPZmqK5SQjEMgPqRzmrtDlsQ/h03Hx2tnclsHaB"
    b"jbVg6PbiB2SZdzDgZrPsrO4YkO2ST24qxN50QA3DcTjFJcqGr21Kv9liJwnGSfrU02jzwLjZ5igc4p7B49rSnkEdKvm8nxxjPXnu"
    b"KG1fQLGIumHZ5lvAVbPRhzTotN1MyBlZRj16VqebMx83GT3wKka5YglsZA7CqVkNQT1Mx59Sx9lkVn3HkjoKRv7StwGWHeB69cVo"
    b"pfSZ5jJX+9t/rVnzDwdpww9KFJX0NVFGO73033F5NMKXtswmmg3BeMZ61viTyyP3QPsRQJLe6XJUrz09Kpza2F7O+xzk1wZYmKwl"
    b"N3GSOntUMCAxGTyzuXqcV04stPMm2WcZY59KsyWOnwqNkiNnrgjikqkuoeyZy8qyPEDBwxA5NJNGT5abee+a6WaG3mKhBucYAwOK"
    b"SLRVkkYPGQ+M4puq2Cp3OdNgVAGSMVHLCyEBiSfWujn0yRSFUVAdPlM2DGCBUtuWrH7NmD9jMqhlABJNPj0rcWJRjjvit6WKKHl1"
    b"AA9KWe4tUhzbFizDPtijSwezXVHPTaVleAeacthDHgAZcdsVrQXcc0hUBiR14qxHaI7MwQ5HNJbEukmYJsQzg+WB7gU6KB4ZGIiX"
    b"afX1ro/sRRQ8cIbjv0qvNDLHDI80YUN0+tNQT3H7GxiTksfniC44yBUYjh3EspxjnjmtZkh27VbLd6WCGGWRlmBPHFDhFGbpFGGa"
    b"w24kklUEYAxSPNZLc+TazGQADDMMZ9q1G0uVbJr5EXyFyMdzVIRxFfOEeDjuORTjGL1G4simlgCknJYe1UJZCCcISPUVsLbCaIiV"
    b"DsPU+1FzAiYURqFx8oHWh04hKDsZaXUki7SuKkBXAd3AL9ielX4ILTIEoO3uV9agurFUAITqeKycEZOF1YqrIrNjzlz6A1KyTFNu"
    b"FyehqtPaQInmIvz5xnPeqvl3BbidlU8dalQM3C2hekUj5VVSynkL2piwyOwzwvtUUcbRyDDOw9M1ZRgysSxwKuMQikRywywPsikO"
    b"3uxqaKGJ41UTjfnuavxWf2q0WW3jOYT+8JPbtiojb22ASgAB/GumNONjaUExi22wYGCfrXOeK7FneKdRjawBrqCUk4ij2LSQaXFq"
    b"LvHMcqq7zxWlKykd2EtCorHj3xAWPTrRpJpApA4Hr0ry+DXE8wgucV6R8SNJ1DxRrT6VYRSeXDwxHp7Vyd/8LPscAIeUSbfm5716"
    b"UGmezUT6GZPfwSx5DZP1rHupVDk7uPrS3ugahps+w5KZ+U5qG9gkigLvwMVvFHNJdWM0yyn1rV7bTbfJM8gU/TNfW3hfT7TwroVr"
    b"otnCqrGgzgclu+a8J+A3hxb3VrjX7pAY7VQkWRwWr3lbvfubjI5xXnYytd8tzgr1knyl9rpmHKDrx3xQ00x6k/lWYNQuTFvWPA3Y"
    b"rQhklESySYywyK4bKxwybk7oSPM4OWI9aiazV3Kx3BDemKuSSfwsgGRjimgxCNQiZXO3cBnmos+iLi0lqVW0RUQs8pOabBoNuMNN"
    b"ISrdMmpxJPIzIHf5RxkVD/pdyQhZsLxzWi5rbCfKVPEHhPRdc0i60m4iWVZUO3PZwPlPtzXzJqGltZ3MllcRFHhcxsDz0NfV8UMk"
    b"eMZyO9eSfGTwi9veJ4ktIlMEqBLhcY2P/e9wa7MJVcJWZ1UJRWjPGLvwzol6uJdOiLeoGDVAeCdIAG2wQH65ro2TymxT49pbcWwB"
    b"zXrrETtZHa8PTlqkY2nfD/SBMJTZKwU5w/T8q6qxsLLTSDbwpHjgYGMUyO4UNw3FWtv2htidah1Zy3FGjCL0R0Wh6gUuonBxtYcj"
    b"tzXq8emSyosiXWQ6AivFNPjlt5BHgjmvb/CF8NT0SGTAJUFD+FeZibp3MsUrIZ/YeWXzLsn1p8mhoVxEztz1zWm8SEZYY7mhbqFI"
    b"wFb2rgdRo8qU2mZo0RY16sSeuTTYdAl88hZ3RSOx4ra+XALHkip4XQHJ7kUKpcqMzOGlJZuC0zOBxyeKu+YqRg7zg9cVNfiFxgIc"
    b"etURcLBlAucjgEVo53NFNFueIqmYpQ8TDJB61REbRfKyfMzbgR6VLFJNIQPLKnPIqxIphI2EE4/KjmuZ3uRW9uofzG3EdT6V5P4q"
    b"i1JdfvH02Z2gkk3gx9M9D/KvXYrh0jETgEA5rxzWbrXtG1i9t7Nl8iWdpk4BwG//AFV7GUO/MZVZJHcQaeksPmxJgd6VbGySVcAM"
    b"4557VK1275FuAidSOlQfaWmOyKEFh3xXhxaRmqg3UTGTsVghzjC9aojy1+XfuLVdN2yHDwKSOvy1ZW1sLmWKSSJUA+8OlJvUibbG"
    b"W03mWps1ZV3HOasHw/PE4ne4DjGRt7VcntdGtyJ7STCKuW75os9VtlTdYsCWHVhTkjanGy1IJdFMm2RJGDkcn0qrPHJZxblvS7D+"
    b"EDir0eo29vKW1Cd3BOSF/lUd1c6FcyDygYgBkAnrSfKwnUS0Kb3r/ZQ2fn7+1W7Ka0mQi9my2PlHWq95DCRvhyV+lU02JMHweKcY"
    b"07hzJo18RpIUVgydu1TJCjAAgE1jTanb20RfzBvP3Qa9M+DsWk6Vban8SvFWmnUdM0CLzWtwM75f4eO9a08MqsuVEu7Zn6L4F8U6"
    b"pE1zpvhzULmNACTHAxxmu48I/CHxxqAupb2ym0uSJB9mW6Tb5pIOMflXtvwh/aH0X4j+HJtV0bTf7IvI2zcWK54XouDgZ4x9Oa7i"
    b"78THXNPV5WACEtgnvX0VHJYuKbY1VUNz86/i3oPirwhqH2fxLYyQvOTsfB2tjrg/jXlE1wpcs1foL8eNF0Txl8PNTtL1YZLyGCR7"
    b"aQ8tGwH/ANavznsVlvruOxgy80j+WB6nNcuJwP1aV2z1aOK54aEl5p+o6vazRaZa+fgZcB8YFeT+Jhe2DLb3Fs0UkZIeMnJX2zX1"
    b"Tovg2bRtOVJkiM0gzI+7nn+H8OOc15T8XvC6WmtZW3UxzRh9wHfvRhsRGErHHVkqkrHgMt5qFwu2CRkIP0Ne6fAVtVMkst/Kym3X"
    b"K+jjHf1rzb+yoEk5j/KvXPhjZRNZJZ+YQZ1aN9rYIrrxtWM6TUTP2UlFs9cstYSMgFiHHO4VqHX4pjG5l/eKMZNZFlobWMYt0jaQ"
    b"joTzmtqx8KapfXEQGm7Fc7VJwAT718q1JysjmjNp2Y+bUpHwV7jk+tMg1V0UrsZh2C1tz+CvEc6ta2tvbAJ9794M1j3Ph/WNKR1Y"
    b"oT3I5FXyVFuaKpIZc6otyQcKvGKt23lWiB3kQludh61mW+k3soElzDuAOcDip2vRJN5Mtr8qLxxz9aXK3ubwV9y5HFbSuZX3HByC"
    b"D0qrqEd1Zq0ke54rghQAeRSxapFDMg2BgxwFA5NPaW7SYs0DpzkB16VSh1Zq4k1kn2OMSyI6Y6ljya04byO6VSsMYUdyctms6702"
    b"8urRbxpy6HqB61R0q1v5bpvLYbIjuJJxmk30RXLY61bqwhG82oLjvmnRawk/n2wtBCpXOR3rl9ae9kdYoDgkjPbNMsr+S1Zo7iOR"
    b"pDwCBkD61aTXQlzsdDbh2hfyrpos52KB940lrYiZRHM+STknHU1nR6rIMNE6kc1YOtw+UqyfeJ4wOTmpbuy49y1cWVykzRqQiDp7"
    b"1S1C3ITCyFnQ5GDxV6S4kJ3wxu8eB1HIrPmufMElo0LRGRfkyMc+tXaT2HJRsUUtr6TNyl4CVHMfb8asWc8tsoNwwdye1VJJDbW8"
    b"llFIfNI+c5qGxeJrMruLXSjKlTkYqGpJmahfY3JNQ+z4nEbcHnjOM1LBdrPMJmQOcd+Ki0uC/m09r0MGReCDyWPtV+8kSNraGK3Y"
    b"uwzKEXO2tfYuSuxczjuRPrrKyoIBuU8BRkmo5b+ea7Mq2R3LyF7ZqjdGKG4aSJsc4XJ5pm5nkE0ly8eehzWDi4vUtVNTU1LUtU2R"
    b"S3KMxPGMcKKpQ6lc/LAVdVY5O3v7U86gvl7FuHkJ9elVVeedyOfkFKSfQrmL91cW6xk3kchAHAUcVkrd2bkzW6tyfuEVYW5ljYq7"
    b"AkjHPpVOdnSQZwM+lLm7ozlUSZpx6lJEqlrWMZPIKjmqN/cLNKyfZhGj8bVqOSWzkckzN5nQDPFPtrWPrM+5SeSGoScmZualoM+y"
    b"2sKgLcsW/ur0qZYZrJEupMGF+nqTVybS1khe6gwsKDGaz545GhDF/lXsWqnDl3BQ5mOe6iuJS5iA9Peo/ttvHtSGIBs/N7mgTae9"
    b"iIfMKz7uW7YqtJFBHclYnDIibyc9aHTTd0U6TtoaYnkjgN0eVUZwo5qjbz285+0lpcE/dK1taTfwXlp5U/kps/1Yxz9TUcksMJY+"
    b"ah2ngbetDh2KVJlSG0gvH+aDCA9zzWrHDa20TJGI8EAAms+SfemYmAbNZ13d3Dsxjb5BgY7040u5Shbob1rqOnC5Nq7/ALzB4HSp"
    b"pIbJpNxlQk9BnpXGMkskjXS5QoMZ9qs3kV3ZW0F9uZkByeetaezT0NlFHS39jaCLMO526nJwKwmv0kkWE5A3Y68iqEHiOVbrN0xV"
    b"WHyoB0qrf39tBD9qhbGTk561f1UUqaZ04uLeDJNwSDwD/epEe1dGW2nJYZ6muOGqTXMYnJwiZK+tB1V2izbPgnkmj6qJ09LHcW+o"
    b"wwKsd2ymM9VFMfxTopm+zRAsoGAQa4gXM3nRLJNu3DJ5qvscXQRB/rcgY9a0jg4vVkJJHo0PiCOTCosQ7Ase1RW+sabcSSW5uVRo"
    b"zyM81x1ha3E0JtVYl0JyadFpFzaM1zcNuYngjrWc6Ki7FNdUdtdXdiNpUqQT94mqm95rdvLP3jlGHpXPSxzzK2QTkYq5FaahFFFG"
    b"ZNqKBjnpUunGw03bU07W4uRLtD7WGTmrCXtzv3LM7M/Vs9qqHGVUcsMEkVFe3URufNsn2AgKfY1mqZF+Vmy984QCJzvHX2pyamc7"
    b"nGWNc0t7cxv5aAOWPXrU0csyAyOenBqlEanbc6CXUEGUuYQwIzuxU0dtpt9CHhhLjH8J61y8l08q+Wr7gBzWtp1wyJHFFLsTvzio"
    b"cdR819iy6JaFRCVCdCTTJL+SONoo2GWOdw6mqt1dQNK0Sv8AJnPPPNZt1dZuB5UmAo5anaxLOjOoX5tgscGAo6A9feq639/M6pLZ"
    b"fKex5zWKusS7vKjmfJ744xU19r8/nxiKNlfZt3D6VNrlXaNeWUuRZrAFY87h29qmht1wVZSXU4yB0rCttVby0eQkuGwxxV8apdxT"
    b"mVJB5IXoR3qZw1Enc0ZraWIiOK4bZ6Hoaoag92kgjitw0eBuY1ZS/wDtUUb3LDDtgAcU+4ja5+S3G3af4jVxgimkVo5JpAI/KJXo"
    b"AKq3cd4jlTaZQ9Crc1oRZtpNrTBSBnk8U99s6ck468HmmoK5nJGZHFPGoPlbV+uTTporxl3srlf4S1XJzc6cVaaMCJjx0NN89Uk3"
    b"s52EZGahxV7EOCMhrS5DgtAxyM9OKbNZyu237OyEf3R0rpEle5bEY+XHpSTT4ISQgZ79KtU0yfZ2OVksbm2bcbhl3+3NK8FxZ2wk"
    b"kSRhIcrx1Fb95JH5WGXp0OOlVReXDRrGnKjhSRkCk6KJaRlF7x+FmmUYAwvANNeSbyyN5BXrmrsMUQuWDXbtMBkDHyj2+tSxgCJg"
    b"1p5mDhn/AKUlTfQm1zOsbied1X7SqBjgk84rqfDdsJrm+ijnWTyY9pZejZNZkf2VUEMcCqPpXWeDdOWK2u7pIgFlfb+VaQg4vU68"
    b"DFuskc1Lptpa3Ev7hN7cFgOTXJa/ZW9wx3RgH2716L4gtFdnMBwc5rjdRsJGDFz8w5rrUuh9TOnoeQ+MNKgitpJETO1c475ryPUb"
    b"iafbbiNmLNgKO5zXvXia1JWSJhkHge9eb2+kW8fiOxEkQKm5TAzjv611xk+U86vdK6PWfhl4dj8O+FraG4G2WcCST6ntXaCS3Cfu"
    b"0z74pHsAm1F2lRjFXYrFthCr05JryakXKZ87V5pSbZTd4ihUpz1x0qAXSqVDbtwPyjNXUS381lZjuHHtTvsFq5LMwGRkc0KNtCEp"
    b"JaDV1W1eLbNGV9TS22q2u8llYxYwOKsrpMbQK7JuQnAI71XurC2UhVO1R2qku5oTHU7JnDRxZQ/ezSPf2gPypgjoRWelpKuURkx1"
    b"wTzUltCnlMrsCxPAod+hm5ST2L39qx7flt2J+lQalZ2GvaddadqMKulxCQvPKt2qJw0QAALUyMG5yyHGOvNEZcruEZSW6PmvWdIu"
    b"NO1S5spwVNu3l5I+8M8GqH2cYJL4xXp/xj0T7I0Gt20LbJG8qYjoDjg/jz+VebRo0xA7H0r1aU1NHt4WfPAqyTqjBIskmup8P2U8"
    b"jK7RdOtZ2m6Qs94qMAcV2+l2kdo4wRg9gaqUrHTCHcvtokVza/IgEuMjHaun+FLPDDe2VyDlW3jNZ1jK+4M+MGtXSZ7e3vXAADsA"
    b"NwrnqLnjqLEU+eJ1N5cxbdnkg54xTEjiWFT5GAvfFKIVuMGElivNE0phmJaYKh/hPrXmzp62PDnT11IJnkP7xSQAcAYpyzleCrZ9"
    b"cVZEto+xl2yDGSM96nKwTNhItpIzgVLp2Zm6La0KYvDjLE80sTndu2c57ipZJbZPlAU7evFNe9tnaMqm1DyTinyCVK24M8hk/dna"
    b"7d6ybm4njmCmU5JrRlukBMicgdMdaheG1uFDDO48nPrS6icdbIS2nmaRc4bPFeZa1qMelaxe2WqwvJKkzFW/2DyP616vDFChXyTg"
    b"gcnPevJ9ZvINU1e8m1CNBNFM0J9wOh/WvdyaKtJsyqU77nYi6a+ChIUiPTaT+tXILJ4dzR7WYDkDrWZb2FqZP9efN74PAqeGdNOv"
    b"83F0yr0WQ8j8a+bSaYRSWrLL2rhtzDBPOMVFMbh5OFXaOgHXFWDPb30xeG7+X64zSRvPBMy20fmsV53dMVTTZpdPYg+0yMpTaMfS"
    b"q7ERAu7lQfwrQjtWVMySKrdQpPU+lIyXl4fs91DHwOMD9KHBmXM5My5Sk0XyTA596p+TIJgpbI6dK0y9lp8gkeOKIIeQvNX5dQ0j"
    b"7Ms+3JbJIAqVTM5QMqFmjX/j5JUdqv2mnw3YWfzOCcUlvdabcDMFoeefmHSpU1iBMxwWBB/vYwB9Kr2aTNIrXUlvNBto7hXwkgTn"
    b"cx2j860db8bvYeF00Wx3WunW6+bqLqdwlGSRnj8Kz59TnuYW4fHdgmQB+YpbaxhuLC6sNQkP2S+jMcmF+8D274rvwdRU6l2a2b0R"
    b"2X7PfxZTxT4glLaIthYW0ZtreaMBRLnpux1Oa+ndJuDHZuJThW4618q/DT4dLoOnxG2crpSTrJD8/JwT3/CvpHTLs6jpr+QNwEf7"
    b"vH8Rr67D14yjdGbp3dmeS/G3UtQ8KvfX7StJY3MEiogOTnb2/Gvm74WeHo4bU+INQttlxdM5jR15QE19XfGGysdY0HTY3Be988q0"
    b"WMg4HOa8Olsp1ujgoiDjaOP0ryc3rNWTN6MLaIY2QBvTcuelcT8YrL+0dGgv1hjjNqSDtGCQeg/Wu3lsixDx3A3DoueDVDW9Hk1j"
    b"R7u0liDgwvx2yB1/SvCjO0jWMLM+V5oQkuW4y5Fd34IuGiubURdN43HHauNv1P2wW7jMhbaFHXOa9Z+GPw68UayFmtNHuTbhsl3T"
    b"ao/2uetery89PRHQpKMdT0WSW9VlkiDk8YNTWmvagJCJrmYbevzHFd9p2heG9G0+GTxFqzvM6gm1hjVX9vmY+x7VneJrzS9Zhji8"
    b"O6FFaW6OQSCXkkYcZJ/pjvXnTw1SEr2sc7hCT0OeXXsnLXcqE8E7jVu2vZbrEEU7S+m7pWStrIuPMTBHJBFW4hL9ojOyNIh99lYA"
    b"gVnLnXxFqnFFlv7TMxjiYlRwV9adcLf2tvJd3MKIhTYTjkD0qt/aojumRX+TOEPeiWW+u0eIBnjU52ZyaiMbmsYq2hm2mm6fNF/a"
    b"gnlW7Qg23PAPuKl/tbWpLvyZreWRejTPwD9KTzWAdGjGAcEHjFIBOVYzOzxkfKAeRU3a0Jkmjfm8WxaVpixIqu/TG3OPrWGNbvEY"
    b"XEDIPNORx39xUEolQKxVQufSljjtpSySAllUkCt4cqQo6vUkvdcvZ7dXk2SPGcJtGD+daWieNLS2gMN3p293UhnK/pXOiBjbkpnI"
    b"JOKWz1FWZbZlyucHjvW3tFBA4xehsSahp9wwmSI2ykkKgHBoubNr2AiK8RQO69aq3t3bonlCMMwHHtVK2neIl94C9cf/AFqx0m7s"
    b"FFI1rNNcgZE/tYCJOcv1ozq13fLJb3YuGVsqpHGf8Kr/AGwzbQRgt0ApwuW05S8bFT0NbKCWxbjzF0aXfyXMk9xdQQPzvBqCx0r7"
    b"A8klvcxknOMHqarXMBnh8+W6AD/w7uf/AK1aGhS29rZnbZC5k6b2PArNxblZEwjym34dudattKkgt7ALgljM/IU1R0PXdR0+8uHD"
    b"LPJOSJW25/IUzTl1e8kkhS9kt7fOOOhJ7U+78OXunXKpb3G+4OCwx90V0xjU2sZVIq9zac2d2ymSyX+8SRzms+4vtDMyW0tpIq84"
    b"YngGntb6vN8kUohEf32PVj7U9vC9/eWU9/cSqtpCv72TPzZ9BRKi2rsn2dtURpFo3nIn2h3iPVkHStZ4tCt49kU0vljo7Lya5nTU"
    b"0u9n8me6a2jQfIVPU1p2Gm6BLeH+09bkVF6IrZzWfsXbQGpXItW0pd8MljMswm6dsVHH4elIWe8xtQ/MAe1W3v8AQ7W5kgWRpDH8"
    b"0WDwRVa71jUL5oorWz8mMNk7m+//APWrCSS3HKlzIkg8Ox3+pQwQ2b/Z2PzYHJFddfeBdG0+CBr/AFS3+cnEUZyUHv71zSyav9pN"
    b"zd6mkLIOkPQCnXCRxwCQzMwkGQznlie9OE4ReqCOEk9Rmu3ej6fZy6bpUjys5GQe1cs0RuoWUCbJ9Frp4rWyRVuGTzZjwM9BUsDZ"
    b"DCKZAR94ACs68/baJWNo4dxOGeymt8ExygHuwqvIk0rZTIXocV6DdWtlPDsub0BW4wfX0rMvPDdrZwGWPU0Vf+eQGTWUeaOhpyNH"
    b"LWVvdeelvGTubpzgU6Y3y3HlMrEg4yORW/HYQxHzXfeGUqSp5A71Auj2scDOt/LtH3VH3iPatVK25bTSMq+vdVtphZm18vK7g/Um"
    b"mR3T7FMwJkPUDvW3bxQGESS73Kn70nWm6lb2EqpcW6LG/QL3Oa3VRJD06mbeaiqWpi8pQz4x706a4mljCzA7NgG3rj6VYttEW9YL"
    b"cyBHX1GcCpVtLS3c/ZrgyDpkj7vtSi43uxqCMG1tyjGTeHkRsqHHGPeoJ9JubiYtMoQzHfwOAK6GWwtn5Y4c9AOpqQWTSxoqtzGA"
    b"oJ6mtvaq2hSgrGKfCMs1uWF5swOKow+F9QtoXVZUdH+63oa64o6KY85xyafb2okg3rMhC/wg5/Ss5TkU6aOa07wPNqOlT3D3XlXd"
    b"s/C5++PatDT9BZ48SEAqMFgeQa04DNE5igQ8HpTDcXXm+Uttt3H5mxjFJVWzN00iraaG1ozBrjLMScg1dnSKCBPPBb0wO/rU0cca"
    b"uIw/J4+Y0+4E67bODa0hGDnmo5kylFIqLNamIuVAIXgEdaoi7a7ti+nyAjdtZW4/Cr5s7pJlM0SlScH2rTtdNaVlmezhiCjonR/f"
    b"61Ckrj9kpI5qJNUtfnwsoPbPIrKurLULi4ZlJQOeQTxj1ruJbAm5EileRjHTiln01XmVBg9MkU4tLUh4ZM4yFNY09WEsBVRnaepP"
    b"pU5l1BoIhjc7nJQCuyuNMitignlSQ54A5rOu7OOC7IhljLhdxUfwj0qJSS1D6ukczJBq1uxlS2dd5+761NbvfC3lbyJEJ6DuPet6"
    b"MPax73kG77wHUkVaSe5TDBY2DLnGztWTl1Rk6aWhzdvJKzDzVO3HpzVnzLWZWE1qUzjaRx+JrXW0+0N5yRcfwkDiqt7o7XMZ861m"
    b"CLySpwDUuT6kuFtirHFBNOscKgng8fzqcwWtzM0qZ+QYJ6gEdaoTaOkU0aW0kscUgydz8j2qZNKgST/RruVQRt2huDVKVjKSkOg3"
    b"TMLZVXyWbiXsDWhc6csSrtnMgbgBDmsu18O3Am3wXM7ANnys/L9a0JnmWP7NnbMvJx6VEqgczRILe28lW80h42z8xq9HKxZdxChx"
    b"x6VgxRXLMyMFcYJwTTEfUbhgJwrQofl2HmrjUBVFbU3pUhumkg53AZBHapLp2ltftAZVYBUVV4z7mshrtYYAsVpNknbkNyc/0q3E"
    b"k8gUAgKh4z601U7gqyK1zb6sFJuDlexJ4pJpAiLHJMN2ACOtTzX81xOLTaznoBiqurDUIkMENrExBw2PvVLmrkuoXLS8msw2X3be"
    b"fwp8t49+IkjhMZZtwZxjNZ+kC5gQ+bH87DAD84pt9Nq4ASWMMDnYE7VXtbCdQv3zxJcJaLdo52/O46A+lZs0Vyrhbdi0Z681JDaO"
    b"8CvLasHb+LsDSFp7dPkyrFsN6cVDrdibtkYN3bOzpAshA4yKkivL9LYxlgkcjb2GOSaU38sYMzkfQ9qJbwXNokRhAkU53AdfY0/a"
    b"21I6k0Ov/Y2Bmt45V6YI9elel6NOJdFgIiWMOm4qvrXkwETyIZF+UMCR0r1nR0VrBYAuDtBA9BW1Cpzs9PKot1bsyNYie2VbkjKk"
    b"4rk9SmjlZzjHtXdalCdrRyDI75rhdas/Ldir5HWulKzPpJO6sef+JIN7ts715zrURtryO7xkwyq4/A16rqcJbLbcn1rg/E1sSj4U"
    b"V0qdjhxELwPXbCU6hYW8ylRuiVsdxwKshbofOl0vHGPWuX8HPPNodncB2QNEBg9xW4sRIAZsEiuGpVSkfN1IPmaLxsoXiEjTqXPP"
    b"y0kkcJhEWWz978KgtIRDK4JlkBHACnANaNnf/Zre5sfsQk+0DbvYcoPao9onqKMLbhCkERUxzMzYGCGqFxb3D/vpjuBzgdTVdMWz"
    b"8I6geo4pEuI2n3nIwKXOh8rtYsRrapJjk9qLiGGZozFOyKowNoFRi4EbM8bDYw5JHIFJ9ujVBFKANp4IHarVSNieRiSBInVWuD6Z"
    b"IqdrGyS3JEztu6FaQXEMnyLtPsRUXnSQl44lyuM9OBSbW5oqTIrrwdpWuaVcabNIwFypG6Q9D2NfP+peFr/QtYm0m4ChoX2gnuOx"
    b"FfQsV3NIoDlcZwQDXFfFPS3u/s+qwwZktziVx1K44zXTh5anThrwlZnA2ekSWzidicGuu0i0sDCJ3Ql+nJrCgufOs9o5wMVJpl68"
    b"dwIZMhR2rou72PYSTV0dHPdRbjHGm0rUWnzO2pqecEYNNkCNCZFOc96kt4thSSE5J70ntYdjtbK/8hFjjPzZ6mrbSiF8tErgjqVy"
    b"AfrXPQTiPbnrU1zr80UYTYXUcEKuTXNUj1PLxdK2tjeRbcncUVe52jFJBLDcFpEmaNVzweuBWY1432dLt0G1hgYqKK8+0yrFAn38"
    b"cHrWPU5Iuy2N2HT7A2hu7i4JkmfEEY6ke9JGtrE+yUFkUbSuelQSWk0IRnBDxfdHpSLMrna+emSaehSkpa2JzawyxqizBWZsYx0H"
    b"rUrW0MGYUkVh0B74qis0YnOwgjHFRGOZ5twZstU6IWnYszWiQWzzo4JcFQB2NeT63ZwX+q3Eph2uj7HwepHf9RXqElrciM/Pn0Br"
    b"zDXraaLVrgW6H5my/P8AF3/pX0GVRXIzhxE0nY6QyavbyM5WKVN2c7cELU0/iCO/tW0iTS2VSdwlZMEn6+lOjlSKJYC0jFTyzdT9"
    b"auARiN4zkyMBjI7Cvmm0mTKmzOKvDAA0UA6YIbBH4VVeG9kl/wBN1GaSPqFiOMVtWmnWtzMGlCZJ6seM1oXdgliw+0WZKuMIY+QT"
    b"UTblsKNJ9TASPEmI5JzEOhY81Kl3qBYQRwOyZxuHXFbebeUhIbWSM4xsI5pTGbSWMiLy/MO3INFpMv2KRTgtoLgeW2l736Fugz70"
    b"smnOpMDFY067V7Vuizs4C52TFnGWct8ufpWXOthbzJJKGkZfmUF+DSs1uXKmkhsWjw7AscLuxHBHGadJpkEJG61nkAAJ7YPcVYTV"
    b"L5GS4t0iihxjZjvVfU/FHiFyLUJCdx6BaGm3Y05IpFKdtTkYWOm2DJA2DmRc856VftRqVtC4a1yyksVXpn2HpUMOo68pVLpSkbYA"
    b"PSrV5Bf2dxE8d2Nzx9M5GPf3q07bjVkin4w+IGu+H/h/eWMETq0pwCpxsBOa9S/ZZ8f32o+FLf8At66Ek8rlVJbkD2FeIfEmXyPC"
    b"l8HkDiQoC6jcFGefzqz+z78Ptf12aDxHaeKY9Ms7NztglbmU+g7Cvey+q3CzJSTZ778fpT4Zht7i0Dv9un81XBPBx+mK8eTWradB"
    b"I0DPKTlsLXu/xKnt/EPgh7W4t43utOA2nOencV4QirEpVPlLdcVyZpJzkik1GRNG0Nw4ZiI0646cirukz2KXcQuPng3jzAwyCuef"
    b"rxWYrQspYkAcgmuq+G+iW2ueM9Nsg2+LeHkDc7lA5GK8+kuerGI/aKxUbwn8Njrtxe6Zo1okXm5hwgLbuuTx+ldzod/d2MQ0+yhW"
    b"KGXgcDjPoK7i2+G/gq01261rTbF7cSMWeN33KZM/eAPtxWVeP4P0DU/tes384KtuRBAxQfiOK+6w+GSimziqTkx6/B221WeK51Ce"
    b"TEyhskjABH6Vc0n9lfQtRlmub/xje2tvJkGFCpXjpz1Ga5u++N9lvnKX0ccERIjJbG4Dpgdayj+0VaTAWsd+gUDJ+bFPEU6Td5Cp"
    b"ykj2PUP2cvgb4c0Fori4u7u5eEt57XJyOmGXtkGvkvW9K01NXubU3Lm0jmZQyHkoCcfjXYeNPizq+uWbWNnqQe2lXDsjHP0BrzsL"
    b"ctmWTIU8lieTXymaOHPakdCqSe5HBYTG7LBz5Ib93nqR2zWgjT298DdEhGGAyHlaqoIfvNdFs8nHanG5gbKIx+ToTXkXaLVRxNOO"
    b"00mVGWS7LSMSc5+8ainmltVEFtHGijqx5JrP3WO5AxfLHAx61qRkWbJcsUPlHKhuc1N3LU0dTmMx5XdGVVYyHowBxTfsFxsAVmR+"
    b"CSe/tXR3es295ag20Ma3rNhUAABrEeXU4ZWjvQikfeH8Qpqo1oZptbFGfz/mU27FRwcHFN0uOOIytPAxIGI1Hc1envo3QJDKORgr"
    b"jnNNtLm4imwULEdF2/rQqk3sO3dlaKGV3YyWxyQcjPIqoi2cLlJ5HJHaur07R7y/m8y2hlJJwSwwOa7aP4Q3gnt9QaO0lt5YjvDS"
    b"AbX9K76OGqVFcaqpaHl9oTejdZRkhOM/3a0mtWlhNm1tJI7DcWUdK7k+DNFsXaHUNQj09yctEhyceprW2eB/C9i1zBeNeTOvyK3f"
    b"2NdMMPKPxMpVW9EeURaBfTqAtnJtbgmuqs/Ddj4fsGur6dXlnTEVuGyEPq1Gs+O/NhEWnwW9uoHzD+Jj/hXKX+t315EVuY23Hoy9"
    b"xV88abCMZyPR/CHivwb4ck26peW8glQ745MHL9itLq3jTwrG3lw7J7iUnZKh+4K8kV7Es8cunpPO64UyD7nuKs2mhyW/lTLIihQS"
    b"4zyx9BTnj7aJG0aN9Wa914nu7y5keJgAhwM9/eql74n1N7R7FpZGSQ/MFPWqQthbyFmzzkkZpcJtcRyBXPQ+n/165Z4mUtkaxUYs"
    b"ptLKSANygcY7ipoAi/vPMZz3OetJEjeeE+coxxuPc1orp+xPkcDk8elTebV7g3GRmGXzLrcpYR4xg9c1e/tN1Ko8zbBgDB6U9tPj"
    b"DCaWVF5xtFJ/Zke6QzzIBIMKPSpVnuOyJ7fUY2EtvPLIqt0bu1JfanOIcB5JSmAqN2HtVa5dYrUwrtZ4sbT3qKGYSIjllLfxDNaK"
    b"gr3LurGqt9deVEsc5Eko5PoKfAYoJHMtwzOVwhB4zWI17FCspMu1ofmUZ6iqB1nfMlrhvMceYmO9augmTzI6ffLNGUudxCnPXFKr"
    b"XDyBXkBjP3fX8aqpdTzacXnTaexbii0l86N03FnwTkdAaxlhnF3Qrl+QyQkMJlaMH5qsWzRq5uTMqtGpwCcVgnUrWO1wN0rhuVxj"
    b"JrSNsl8geULGowWXv9Kh03HWxTuyzZ281wSLqTe7nKhT0FSf2Xa27SzfamZ4+cHqtRH7NaKDG4Rl6ZPSoPJnmlaZJfmYcsT1rJyd"
    b"7GbRo20Ded9oaQEMucDsKhuUd5DHblYUJ4wOc1FDcNAQjsQw4PPahL7F1slHy/eQ4ob6Bq9BXbZKgSNWeNerHr70C8k88RFF3yfd"
    b"YfdqjqNy9zPlM4Xj0qOSK4cxuW2pEnHPOaItplxjI0JVk3ssl5HGVOGJPUe1Ja3NragxWjR+Yed/pWVkD55ypLccmmm2SLMsLE7h"
    b"g89al3H7+xuWcsHmDbcbmJyctzTNTF/MQ+nHcUbLHPUVnWKWtswecMp67jV+K8snmMon/djqM4zVqF1uOSbWoR2d9O5nlUrkfK/Q"
    b"Zq3Ha3MUYeIGS4PGN1QxTG4YiNnMSjIAPFOk1UWzxNjbt4BB6msHTad7md7bFk3OoWkW2W1QNnnJzzV+3nuHtyGtz5znIROhBrCW"
    b"6jl/eyMzB2yRmnWeszb5FhLLtOMFvvD2p8kg5pI0popnn8lkKv6Z6VLb2e4GN2YZ7g9Kz4fE5hLCRVZ8EKx5IpbXWjdZaBtp7Z4P"
    b"HeocZor2rRdu7KRMO9xjHQtUEdp5XmTEK/mDbleSKqz3bXkbR3bsxPIbODUltvgt18s/KPU81m3Ix9o2yyLG5sgLloA3Hy85P5U2"
    b"01S6luJIvsaxh12szEfL7VQuleYjzNSEQJ7vjikmttNVStrevMx4LbuKaZDk7mrZWly7MqagsKgE8niob2e4W1W2kvBIx5baeDWF"
    b"NaIFVft7x85+/Uk1tE8kMPnyOzYG5T0pSn2HzsbqFtJJcQzvcbkUcJnGDV60SeKNLiaH93n5W9TVa4sbZZTaSrIxQ1PCFusW0d04"
    b"EYztb7oFPmlYzlJ3sWZNTaRCbRds2cEA8EVQa5czSKdpCclv6VamjWCDzYQh5wDnkmoo43uEMUaA8ZY47+9Tp1IfMync7d2Q5znk"
    b"A03dKhyEIXHyt61PNbQRIfOJHPY801ZRdQr5pwF4UjgYqr22JabIJJI49rOjhgeoPFX1lhmiQQzFW7hjVBBAHxJkgdB1qzEYlYkj"
    b"jPpWaeugWsWY5Zw3mwzgY4zjmk+zm+YrLcEdcsppEu4U3iJRkgjpVaK4CthMjsfeq66gNWyWNisOoO4HQlqmEUsqHfeFSPu54zTL"
    b"QATGURjdES23sT71G9wb2RpGU53Y4GMVN3sKSLKStCSGumYEYA9DS+Y0S8yqyNyfQH61BGXQkpFkj1Galks51i3XKgo/OF9aVhJy"
    b"RLcf2elsDOrSySHKhf4frVUzQxlYo4yWcYX61NIYlxbtHIGXgnHFMm060YI4kkDg5zniqsnuNq4wGGTbEFySQDmvT7K5Fu8O5wVk"
    b"iUceteUTaY0btNHfyhwcqh6D6132ku13p0UglzJGoGK68ItT08snyT1Oi1HY8RKtnIri9TVdzhhnitw6ugj8mcBW9zWBql3bMrus"
    b"yk/UV6PK+iPdc0zltVjUg7R25rhvEFgjxv71217cxPnLL6DDA5rl9YXcp461rCL7GVSUWtzd+F7wT6FLaXK7vs0hQeuDyP6115tr"
    b"YIJlKxheMetee/D2YQRX5aXavmJ2zng10b6nFkgTlF9T3ryK75ZtM8CrOKkzpFubeO38qOZDKT94GizaaHPyF9uQWyMmuX8q5hDX"
    b"MGMdQQetWrW61CdNoLBT2PBqHKxHtkzeuL/ERX+z5fLJ+buCaoy/Y73C/ZHgH8TA4qN7i7EP+uYAdRVaLULViVnkZlHUDjmp57Fc"
    b"0WXRfadbRvEiBlIwdx5qC4vbKZ41VYyGwvHUVA2l2d23mCVUDdA3WhfC9ukhntrzawGOeaVyU2aCXOiZy6FG6Dy1zU0a2TTZ8g4P"
    b"qetVItLkt0Di5DH6YzShLrJ2SjPbitYtm0Vc1kazX5BAnBx0qvqel22pWkyGJfJkUqQOucVWSORE3yz9D29auQXDrGsS5IzW0ZWd"
    b"zXlSPDNQtTp2oXFkq7RG+36Cqot5hceaDhTXWeP9O+z+JJJFGBOiyD696xwiyJtPBxXoxlzK530NVYnsi80XlMenXFWLVpreTyy2"
    b"Uzwaq2pa2GHYVZ80FgRjrRubmtBMxIFdJoNqtzPGJFVt+VA9a5GJn3BlBIFdJ4cvT/aEEZbGwEiplsY1opx1OvGjiQeUsA2jjaKg"
    b"udBtbOWG6hiYSIdxx2qb7UqS7g5DE+tTpeLNMc8jjPvXM0cbhBFV7aS5lZhu+bnLGgaPJbxFri6RYzwAME1ZkuFRiFPPvUWoLDOY"
    b"8uSgGWC/4VUadyFCBUbS4nYSwzIoX+LiozbRI5lM+9genbFN1bSJtVlRtPBgt1UAjftOR7VhalFfxXH2exnDOoCygSDNb+wJcEc9"
    b"42+J9x4e8Xjw9ZBXia0+0bsZPvXFXd9c39zJqFtO5juj5oz1Ge36V1914BGoeKE1++uoPJW28kozDcpH+NYWtXCadqlxbQwhYw2U"
    b"G3tivocE4Rp2R4+Jg+Y9IuIV27SqAk9R1pZWW3VDDF5sp4Ge1UI1klffZyqyZ6k0+VLqJgxOSDxg5r4hPU1c9TRiktiimWzVmBwQ"
    b"OAan1G+uLPy0YhQw42Hcy+grGeSTlSGxknFUy1xIjNaxuiKcFj/TNVF2E6l9C6L7U5VMgciYEhN4wazrgeIruQZZBJnO7nbTvO1i"
    b"Urb2+ZDnG5utbMtrdwWayS3UYdTyueTV819iU2yzHoviGG0W4ubuOWF15wwBXNcrf6PdW96biTU2WPPynr+ArWuluL5RHFNJu4/i"
    b"NR32my2cEbXQYCXoC1Zzdhu/QYbMQypI168rEDjPArVtLq0ij+zyIkpZiQ7Hn6VipZLnzSx9vmqRY2gjLx5DYwGNZ3uF31NGK4ee"
    b"QxXEo4JPsBUN5fW6EokpJj5PpisO7knTlpleT/ZNSom7LsN+F6Z+8abbbJc2M8TSWOteFdW0uNhGLqIBSg6MpzUn7PWqx6Skmga5"
    b"eJLDAQ9pNu4J9PeqV0CEeAo0QcYKkcV4z4usdb8DaiLmzuZ5LGWTzkMbHEfsfSvXwFRR91jjKx9xav4rW4knjMYEFzCYmOMEEgAG"
    b"vErvU7iG7lg80sYm2nHQ4rP+HPxTvfFuhpcahAESMmHcWy0pA4YD27/UVo3gt1Z3XO+Q5yepp49qTSQpvmIE1Z40kUucPk/jXUfD"
    b"nxefDPia11W4LPHEjAgHnkYFc7Bo010m7ySwIz1xkVXQLbymOWAqFPBrzqbdOal2MuRo+jYPjHoBt9s0rGXJYjOARXMeK/jPYfY5"
    b"bayt0lZkOBKm4ZIrx6Se2HMbc9+9VLm7gDDe2cnHrXtPOJKNhOxyHiDxRrmoXk08OmSMruSV3bR+ArOsb1obmOe40OTzM53NIXXP"
    b"uBiu+ZrPG10Q5GegppsLGZN/lgE88DFcVXMpz3LirFC08bxWabZrBlyQf3agDP0rSt/GzXqtiwk2dPnqL+xLS8Awo69atQaSkYCh"
    b"PlU4Hua4nOU9SvMu2eoWci7VtGQn+InvRNJAQI+ATxkVdi8H67KB9m02Z1PIYLwfxrovD3w/W6vBbavI0AK5ZSORUrDzqMTk7HJW"
    b"yjhgM4/SpzNGGGW3HOOtemx+AdC0WZLmT5oH42u4w4qrc6V4H0ffeS2LS7iSqI2duK6PqXKtWCk2cM2n3MkYkjt58g5DKh/nXQL8"
    b"PNXkitdS1K8FvDe5KySHpjsR2qa7+JLrJHFpOnOkMfHlsgwfeq2qePL7UrVreWyuHDdMchTSjTow3ZpaVjW0zwz4PhmSO+1u3Zkz"
    b"uw3celLB4h8L2eqNBa6XJMkZIMzDg/SuCFgt+TiOWJn6k8HNWrLQdShlZYNTLKoyQ/QD1qXXhH4UHJLqdld+N7SS5eC1mZNvKRhM"
    b"BT9fWubvfEl5ezeQ2p3KENuMauQM+tV4bRWmLGXcfX1NMuZdgdUiTIbLNjmksfVS0KUEtWU9QnaUtJ9ulaVhjLuSc+taFvIn9k/Y"
    b"5Ud3bDGfPT2qk8kDMszxruA6Y60kerDcEAGPTHFYvGTe5oqsYhcQGQieHT95X+LPOKtmyuoBDO7Ha652gdPaozJ5vSVkDHJxxTbi"
    b"1uZIcxXsqk8YJ6D2qo4lvUt4iy0ILtrQbpQMyg9Sainvp7aNQ7IeMgK2cfWqkfht2DAXTuOS7E9BVY6Xbodtqjuy8A7ic/WpdaUn"
    b"dGaxErl6DUlaXfMDhjwCaZNeILiWK0b5M/eb19qTTbOae5lXULbZHEuVdec1YSzQgwy7TCDkALg1brWRfteZlSLWY3UWFu5MgbqR"
    b"0PtV25vr2cKoBQqMHA+9SSWNtFtmitAGXlSRzT5rm3it1aYnzmPyqBUe36E+0uPnu7q0tIpQkc3nHZ8wztqPT76e2kcS263Mg5/e"
    b"HAArQa5tJ7WJIbZlCDkkdW9aoML2RsRwFlAPRauNRMbrNbFW5nFw7mEgu/VQeFpLLR78zAeYsRblc0+ysY8LmJoiWJkLDBNbSSQt"
    b"h1iJWNSg9TWqrSWiCFST3Oc1PSbYXcUc15+/Y4yD1qWXRrhbmO5iniJgG1dvNai+H7NmF5cIUJ5G9ufwq9bWBe4WO2RSuMkHirjW"
    b"l1G5Mw7a4uIrx/7UkJhkXIVRlRT3O2Jo9OuN25srs9PStiG1FzdPE65A424q3a6dp+lBndQGduSvaq+sdGawn3OchkWOUB7N2kQb"
    b"ueAGqyup3KQyF3wZW3Bj0BrZurLTDdh2leRXxuGaztfstPjkEdvcBB0ILcD6UpV1Yt1UQQLLejHkPMVOdw6A1eBS1mZPOc3DR4VD"
    b"0X3ptlaXUOmo1tcr1wUU8n3Jq7Z2kEu6W8ulMg+4g5bNYNqTuPmT1RhvPIplgnu0Dqh69RViy1ApCkDyrMzD/WAdKvzRWFzNHCpi"
    b"WWM5ZnH3vqaupplmrCTfCwPVU6VLsJSs7lGyllnJN1GnB4KjqKtTs924gFssaMoUY4NSbba0mEoQZB4xUkt/HcTEHarjknGBSvc2"
    b"VRWMmTw5dIBauAQp3Kc96faaLcs3kSYjJO4E8jNaU18FnjlUK8QH3ie9Oe/snlEqo7OP4Aam5Pt7Mxr621W0LyNEk4HHA61A7apD"
    b"Cs4sYWRhllxXZG2intwyDJZfu56VTjjiiCwMmRnAqlLQcqikjBi1XVrpEtEsFjVv4UHQe5oubMzpHmzl3x9weBXW2dnbLbSMrLHt"
    b"bJ3dap6tc2UUEcts7SOW2mJR39az3dzmcG3dMybPw/etaec90iIxwq/xD6+1SLov2SNpGl3se444q5NcTQxjzYsN1Y45xUa3c2oT"
    b"GHIjQ4C8UuZ7FpqxQGg29xHJLbyOpUZbjgVe07R4bZQzTr8ycZ7069F3aWzWgucxbuSoxVN5LSdBD5zKVXbnPf0q27EykXYbWI3S"
    b"gMjg9TnhRT7j7G+5Iodsi/KCp4NYdrJFaGRYJ3dicOSePwpBdojEK2PcdawctTNzSRoXFvaMMTAKT13djVKSHTra1Yo5LIeAO5rP"
    b"k1S3W5Z03TbgVYsM4qGOb7XEwjJMTnYD71LMpVLaotJJpCMpujOzEfw9BWhb6hBbzxx27Boz0J6j61hxaYEU7nYKo6s3apYLeOMG"
    b"bOMe9W46EQqyT1Ohvdce8ICQoqqduQOTWdNK28H7QsKryST1qrcrOiIoBUdcjvVN7G9vJmMm1omAwvegUpts15TBdIHik3AfxA9a"
    b"R5DbuCl5sVh0/vVQtrG/gAje4hSMehxgVKI7USCSe9h+U8DNRyplKbtYknM89wYY5RIpG4tnpT0lnt4HtVUMkg7jvVmB7AsyCaDB"
    b"5UIwzV7zbdY1t7d4jJt3bjggUco4q7M22nnibYYV3qP3e5ePbNRl9RCM17tcbuSgq/LeCWyeI7GORlu4qhJPHDGCGfrnI6VOzG0x"
    b"bQ3EglkDBWHG1h1HqaaoD7iJQNp5I9aWS4dowbVw5Izj1+tPsbhNuyaBFzycDg07hq9ELCzpcmaIbt3UevvWjawx3ClpmAZjgYqr"
    b"DcAyeWAoBHYdquYQlFiOCeG9qqyKjB7mlBoZkSUW8sRaNctvbH5VUhSWKMRxSBSjZJf5smq7zvHIbdnwx96uNBdR2YjNym1jkEDv"
    b"9atJWNkivem4kQebLux0AGKzr51t/LAc5xnaBV6S01B3AMihQMFs54qMzXyQ+W9snkZwGK/ORUNMmSuZ6RSTHgs2erV7t8Evgtba"
    b"5oS+KfFVxdNp08rC3gifYHQcZduwz0rxWSyvfMBmuAsZZQI14GCQMmvtL4a/DPRfCfhm3tP+Ej1fUxJAsvkzSfuI2IzhEHbmvYya"
    b"h7etaSOerOVFXic1qXwr+EMDPGvhOa9lx0FwzE/QisW98A+CRtkg+HNjGkY+QSSkn/gXPNerXVvAieXa3MZz1UDYK5/UdLunT5ED"
    b"E54Ug191DB0YK1jl+uVn1PINb+Hnw/uIm874ZWLuc5MN60eCe9ef3/wc8JTKYz4akt4wOCmos7/iT2r3PUtJvIt3mQOAe+K4fX1a"
    b"CNkUEenFCwlNt6Gn1qpbc8Jm8I6f4M1G5sdLMwtrhlcRzPuaM4PAPcelUrs/aVlgQqN3AOMkfSun8S2wutVkkaQ/IoVh7jNUYtLi"
    b"WNZ9gAzwc5Br89zKKjiZpGyTmrs56JBZwLHJdTvIvqelW4tSkbLIxUkEA+hrbfTI3lZ5VUjHAHSojpsLvHJGoUY57fnXBJaocIGY"
    b"+oXIQKpJlPUnoasLd3CpiWKDcB6danktEuEcIn+r5yOtSwWsd2oeaIEZCjjnFU1oNQZSXUpWKo0AUHjK9q0bbe5MbOcMOfWp7zTf"
    b"skYZ7XzIlOSAOvtTIbeyaXfFK6qBkr6e1UkzaMNSysk85WJim1PlHGM4pViESuS6l2HHPaoI5vPcxIhC9MnrUaIqs/nK/wC7OAew"
    b"9q0tZG6TRetlt5IPJnyW6gDmlt5TlwE2rGM/WqUVv5IlvIXky3UZ6Z9KljivU3PtSSMD5hnDGtIopNnI/Ej/AEtrW5iGAhZWPt2r"
    b"lbSLOADk56mu38V6ZdP4fuZ2kLyxkyhccBMDPHrxXAWMrFQwz2IrtpO0bHZhpXdjSNsokBfnngVJJFFgFRznBFVJJJBglqkik5+c"
    b"kitNjsLaTbGxxzVzS7vydYs9zbRJJtNZAkBkB7ZojlEmr2iA8Bxmm9jKqro9be80yEZKxkcc7snP0qcS2PkK1uAp9PWudbQtJilj"
    b"mlklVlXhS365qw8atGpjl2hSWHOOa53F7HG+VbnREWUkirJgu+AMmuRsrzxhYeJbyLUpLVNMUMsZQfNjPBqxG0JPmSSM02cj5unv"
    b"WnL/AGbcACeUBiMM2eauKdiLpBJDIEW7A88SDI2HBxWHfaDohmjumt7iJ52+eSNixH+96V0QsYrK1Elhd7weBzWVGn2O7lntr2aK"
    b"aRfnU8o/rxW8HZajbuYd/p+m2l7G0W8YO0bWyp9zXnOs3YudXvHDF0EpWM/7I/ya9XuLO1ku4gxKwuRv55DHrXm3iSHSYddvbdZP"
    b"9VKU44/z1r0sHO9zz8ZHVM9P1HR9RtbeWayWDGT5ZIwPxqtYQXSW4N/OjSkfMyD5QfSiK/spSrfbHcDjyy3H1qrcGxmmYHUXjROd"
    b"o6H2r5WNnqTo9iS4STBdeUz6VD9quXDQmz2IowG6Zq0YDd26bL9TCOQoODn3qnNp11nIumkx03HgUpMTjfQrYkDqFl2P14PNLd6k"
    b"IyqzrIrY4JHJ96sXGilAkpYeYeAQe/pWhJ5Js1EmnrJMqbVcnpWSk0w9nYzIJZ1hD2rqkkvyo0p6Z9azZV1CElNRvxcMv3cHcAK2"
    b"hZK0Jae0fJ6KR1+lV2t2syA1uqxt1BHIpym7inDsZQZ25Ltk+9OCHJEtxLsI65zitqS2so0wYw2RmoTHHBCJCQAxwKSn3MvZt7GJ"
    b"FZohFwgYj+73q3AYQ2BuD9BntWjEXCl1iG3PJ4qE28ZDPx3o5uonTexnXUWoLJjC3AY9W4rI1rSLfV7aXTbywV45MB8k4PPaupQO"
    b"YwhGc0z7Lcu+wW42+uK0jUktYjUbHD6D4atPDhYaPFKEB+WNiSqZ64z61v7L2Qhrg/r0re/sHUCQ62smw9GC9atL4X1G62QW1pMS"
    b"SMkoeDWjVSprYaSRjnTZ325uJQB0+Y8VDPpF1dStFb35dkGWB7Cu3svhT4suL2OO51AW4I+UumE+hrp7T4NaxbwtLrev2GnsxxD5"
    b"K7959x6VawlWaGnC+p49b6FMm7zrwDHfPFLZeGNbmufk8iYHhMDOa9gPw90TSIpDr3i3TSh5ZE+8w9MVq6FP4A0Uo+nXEACj5d/L"
    b"VvRwdnabJnGMtjx2P4feL7idVTQzuJ+XnA/GtK0+HnjBb9LS/wBHjgQ8M5kGBXrOpfEPSbSGaSxZ5p24ULGa8z1PxXrutTubppWO"
    b"ePLJG0VtVo0aaIUWdjpvgjw5olmza3JC4T5i6MPm9qtvr/gHTkD6boUIVFwxkG7J9RXlszXCjEk87L/tMcZqWByYNlxke5FYLFQg"
    b"rRRfKdzc/Fe5UPb6XAiw/wAJCY2+tYd948uJzt8zbIerKvNYiRxLG7Jzs5OOabLqOkmyL7AJAOcjmsZYybeiNYwjbUnuLu81LL5n"
    b"mx/ekPB+lJArjIk3l26rnJrDi1CymGY2uFLHhhkZPpUV7daoXPkCQiQbcr1X8aj2kp6tkTcYm4L4JcCLAQ9ADWq82nxQLBPclrmT"
    b"7mOEA9zXniW+vTXQklJjgjA+dz81a8cjJarJcyMxbrnnArPlV9SVWsh0uqtHdyhldVTO2RTw1Nh1e7eVYTMyCTqxOPlp05YxASWm"
    b"YWHy5GCfcVTtNDzI00jStGTnA52j0p3imJ1nI1onb7sU+454Of61p3Twf2SkqKPtEZYSjrvHY1gzWUNtG8mnmQkfcyePxFVY5tYM"
    b"WZZIoznhun4YqeaK90Tm7DftDzNmRSpJ71qW+nTm3+1vbuUBIzt9Oprc8CeF4vGXimw8O3t9HaRXRxJcMN2ABk4GR/OvevE3jrwJ"
    b"4aOlfD/wQYRaWpA1CWdEIlccfePPrnr1HTFdeEwKru8noYSvzXPnm20bVtRANlpVzIqYBIjPcZH6A0qSSRzPbSzCHyzhllXBGPrX"
    b"s2t/HbT/AA6ILfw/o9pfMDvPmAYjIxjoOvJryzVdVi8Y6hqXiHVNPWK8vG81VThVbuBxWmLo4fD2jSlc1g5PcwxrcMT3NnbKJ2K8"
    b"ueAPapraZEsMOscMvYjnNVbtY4YkhjtgN2N5A5JqJHYZi2BV7k+leZP3tipN9Cz/AGhaxSeXbXBd85Py8USzSyS/aC6gE42gUNDa"
    b"RjzZWjRQP4fWog9szMEBOB8v1rLkb0bGm0ht1dXsWTFH5wQ8r0p9ndWN+R5kQglHQyjgUljb3MFx58kzGM9UNXZDYTTrFHCG3nJy"
    b"taKnrqXFNsWDULVS8EkfmyjOxo/umrTXKCAtG5tnxz3zVG6H2a78i0ijU4zgDtVYTRLciK4kAZxleeCfSqtbQ1a1LXm3wjLq0ch/"
    b"vSDmorO5njZoZoP3R+dpO5PpSzIsKmacgRqRkZ5NWHNvOik5UHH3uKfNJbE2cSrNNfxI11baf9pnU4UO2FHvTP7T1tbTyWsore9P"
    b"35S3A+g9Kt+bdyEW0OPK6k//AF6fLa3Nwm25hLheFY96n2jE7lbTbiSIP9sunnYclk4XNPa6guWDyX2I1OeBwKmhsgI1tVXbk5an"
    b"yaHeW0Zl2q0bHaBt65qE5X3BaIptPb3JItkkkY984qozWjSeRd6ZMM9ycg+9a9ppbRyiN1yQOWXp9KlvYREVXnAPIx2o5XIG11Kc"
    b"Fxo9qGso7mRWIyB6fjT7HRtVu/OuNGthcyE5Ll8FR7Cr8n9n3FuDDYLGV56ZJqe0u7u3iZo2WEEYBTgkVaui1JJXMGDw7qNzMUu8"
    b"QgkgsT3rSsdLmtU+y+Y8mw8nuRV9JJTjcxfPPrVpLiOJRtBBP3jjmnzN6Fp3GvZmW0x5Sg54cnvVaOxt2BSaLDjqWPWr8kzzRhFI"
    b"CgZqqgs5SWu5ZHZTn5fWlzMq5Zt9LtjEDIqiMjAX3rNm8KrFMt0dQb5eSinqK357nSLeyX7XdpEQvyk5qtNazND5hkjdWj81SjZB"
    b"WmmxvQZBfQ20OxNq5XG5utZt9fvCVZVSbZyVBrOmvLdZT5NtI0jDG1+lVzIUKhk+9xgetZ87MnVLs3iC8vCv2aJCCMFSP5UWuq3M"
    b"U8bG2BaPLAAdTVOxnjjvPKOFY5wOlVDd3UczrG4Rs5IPXFLnaM3VfQ131m5upWlvImyzEtxVCbVpIXD+Uy/NlSKrpe387qscLuoO"
    b"Dlac+o2MEcnmsCS2w+xqLuTIvNkr61cyMXll38fdFLDMhBdyOTwDVbyYpD/aKSI6IMbUI/lViKKC9xMzArtyvbHtRrsNRk+pFeyu"
    b"G2gqq5x05qsTLMshjyRHjk8VoK6iRzLgqMbT15q1PDvUAhGRwD8oquUFTZSGmC3gWVJlYyLkoOSafAIoPm8sptHpgCpTp89pcqLe"
    b"YQwyLuDSA4b6U8R+YHWUBsHgg4H41olbUbgkZ7MJp2RZCVfk7hUhgVnCA7VPTdU01qygMjxlM9M1ZNk0uyW5ZDtAwAegp8/QXI2y"
    b"CKVpJhHdqfLH8Q7e1aCWUKkzRuZosZO0cr9apXENx/q7VRuJxz6Vajl1a2t2sVaHywNrBPvGo3Y1TZDPYySgptGDyCaS10e1hJ3Q"
    b"q5A5yOKvJ5KafIgs5ZLthxIzfIn4etUZnu0gjjWQBmwDz1qpQVjRUo7seuj6QjGaKzjSRurdajmtI4FDgwxjsQcE1HK+oKVRtiqo"
    b"HA71VuLC/cGYNC0Z4IZuVFK43FdCW6uLWKNIXuFCscnaM1G1xGSyibeh7gcCmGxyyN5asIiF9q07HTWeF0ChQTnI6io5bkpXKcNv"
    b"E0bG3vCsncEcEd8VatraOOVWWYsMYO4cVbawWAx5lViOoBqSFmGWRoVXoA2Mn6VfLcaSRWjS2a5O/cMj5SoqeHzpnH2eFm2cEAfN"
    b"j3pw+Vy23cc9B1pSs6yqIfOjeU4ODgt7Gny2LWhoXUdq0sckNuP3Y+ZSckt61B5CXEhLhvky23PFNtI1UXAUkXKjOSc4+tMkguow"
    b"ZBIWbA5Hc+tNy7F3e6HWMUF7dpuMtvCW2nB4qzq8lot55NpM7wRDaHcY59qx9MZ31N4FDLHCCzZP3m9q35EtJ7d7gx/dI4Y96cS4"
    b"y7nP3t5LJG6QByQOWC5Ar7d0LVZ/+ER0OaGVt0lhCS4PP3Rmvjxr+CKERtbrGuMEbc5r6Z+FWuJrfwx025mnj820DWjYG3AU8cfS"
    b"vocgmo13HucmLjdXOnvtT1KYBJri0mTslzHyPoVrHktxMSZEtkP96KR+KrrMXuXAcsoPHvVtlYrkRZz7da+7STep5qRh6lFeW6kW"
    b"mqOh98sv61w/iDUtSiVjqOm21/Hg/vo22Mn4d677UFcr/qe3rXHeJLfdYXGYwSY2xn1xRNcsG0EbqR4PqNykl7NcRxtIsjsQo64N"
    b"UDJOm4QIwjPIUnpVyGdFuCZAPlJzg5GagT/WvIr4dicA/dwe9flWNfNiJNnrR1gV5Dfg7jLxjOB0pPMvjH5wYBFHIzwaQ21wZfKi"
    b"lypJyW/pWgukCO0byZhv6ujNx+ArmBFRLtNoLHyR1LeoqW01WMW7JDINgbr3qWe2024tbeG5QO+7btQ8j0yPSpP+EftraRpIWBBw"
    b"ME8Kff2qr3ki4REudThaRIIryU9C654NXc2D26mIj52w3NRLaJGuyQREhfmK4PPbBpkBsbSIrOrKjZyK3T1N4K7sX7Pyrz/Uldyf"
    b"KUIwce3rUnn2Y/doAzA5eqCy6XNcqtmJ4V2dXBXNJ+7hZwiYOOh6mqumapNGml/byQmO2S3Ugn5pFPFUpL7RST9puA7rw0sYO0Gq"
    b"qMrSq+ZHOR8qDIFXjYWF60z2qvCyJyZF25PpTHuV/Js7q0ltvP8APSQFA2MZBFeR3Ctp19caeyFWtpGjIJ5x2r1yws+CY3YhW556"
    b"GuP8Z+BNZu7yTXdEtWuoyALhE5ZSO+O4xXVQWtjSnLkdznI1EoycdM81m3mpLDKY0bj1q5/YnjaYCDT/AAtqTt03MgQc+7Yq5Z/B"
    b"nxjqDefrWoaVoat082czS/gq16MMJUm9jWeLpxW5z02shELBhjHXoK6b4beFdf8AG+sQvZaXcmwjkH2i9MZESDP949TXZeHPg34S"
    b"06eK5ukvfEFwhB3Xf7uDI9EHUfWva9N82CzitVURxRsPJtbddkQOOBtHX8a9PD5Y5fEeZiMx0tE5fx74AtPCFxapFem6tb6LfDLj"
    b"lcYyCD9a5V9KNwxit8qSvBzgZr1j4rA3/h/TZnw9xYMY5Qo6Fh/9avLJZAVjSG4zJ/Ht7V5uYUPYVLDw81VXMzPbQry0kklYh3K4"
    b"455quyOi7bi13MFIx3JrpbGK5XDvJvUetVxAr34mK/vAchuy156bizqai1oZCarbR+VD5MkM3ClWB6Ul7BN9rjubcrJGy5xnk+1a"
    b"Gv2GpanElrp15GgjbdIxQF39gao2+lywxJG4dLgvmU5zhcdK05tLkPRlKTy7i6jtJmMILA7h2NeW63ci91i9ktgoRJmjyRyxHGTX"
    b"ttn4ejlCtsDIr9M8qa8i8VXWn2PiK/tNPtdkccxDZHVu5r0MBLc48WnZHUNbR2yIYQGY8uaikjjniki3hXcYHtVwkQruSNZN3U56"
    b"Vaiis1tjm1Dyv0kHb6V8xFnJdrQwNM069tQ8EOqTJ5nJyudx9vSr0N1dQ5juRLdRZw+Bgmr8DCCTywoJP6VNeNPEiPAFZRzKMcge"
    b"1KbvoWrvqQrCqXirC7Lbqof5myQfSrVtdnz2G0EqTtz0+prPW43W7RRxnLNkMeoHpWtpNlp9xp1z9s3LcdYiDjiq5ObY0ukMudUD"
    b"qZbuXJQbRtHSqEupwXKExxO7L2cdKnS1sbSUiKORj3P3sVdh0xSPtSWcwB5LtGcH3olRqPoS5ozLOWCcF5ztYfwL0FTSaxpcCeVN"
    b"EpA7Ec112mfD7UNYMbWcUfm3AJVW+Uketbi/BTTrG2a98TTsGX5tkRyOK0hgqktyJVLbHl8V14ekBkeKWND2LVt6XoVtrUIk02N3"
    b"jzwRz+dddDL8LtEgzd6W86SNtRmGSW9AK62LxN4D0XTYr3TbNrfYButCmCw9a7aWAhvNkSqNvRHDW3w3sZmWD7TLHd91z8orqbP4"
    b"X6SojiuZmC/8tWZ8ceork/EnxJ/t7UXvdM04WMaAKuDycdzXM3niXxHqlwjnVJFiU7SA3WtubD03yipxnJnrNo/gDwLePLJc3Gpu"
    b"FKpb9QvPX61jeIfijaqRFpej+WA27zcc49K8vl1i6tBKkWGZm+eV+W/CorzVpoisvIBGCT0xWFXFdKaNvZ23Oyvfihf6oFjUPsPG"
    b"WGM1W1XxPrd+scb3RgEa4Tac4FcpNe2jQCR5OD0A7imWs6/M8JbYegbPH0rnnia2w1TTNic6c9u6M7XF45yZH7fSq9taskXylPOz"
    b"uyRn5arale2dobaOKMs8wzJ7VC17qLTbCVjt1H3u+PSsFVm92XaK0NO4u5pRhboQBRghRy1VI7qW2uRJaguzA71/xqs98VLIbfdn"
    b"7vqR71lC/uIzNHyJmBwF6gVUafO9WKZq3U08/Cv5ajnFUrq+f/j2jLMD09Sayxql3bTR2pViHPIbqKElnnuv3EgLo2Rx3FdPs4wR"
    b"Eo2Rai/tZHIe4aCMHJQfePtWvdiDUrKOFVWJk+++Pve1ZsNldhzd3cu5XJLkmrFrFK0xlY7osHag/nXJUavoZJu9i9qWo25FrDFY"
    b"xhLSLYu0dfU/Ws+2vreeckvIFIwwxjFSS2t4HBjjPln7x9Ks2mlrd3bqZVCxxhwcYyfSoVmTJSb0FuJLcQsEdmQjnIziq32eYxI9"
    b"nfrg/eynP5Gta4mtbeNIoYtznKnjIX3NV7e1Y8nBB7+lXaxo4poiOkagwBN4XfqQR29BVIG7RxZI5R5fl25xzXSRzwWNu7klrkth"
    b"c9NtQz6Nba3Kt5CHhkXrk4GfWolHzG4aaGK6a1av5aWkZ28EZ5ptxJqxUS3ehBcY5/r71uLZT52WoJcjb5jHODTboXdnst7lhI5P"
    b"JB3AEVKhHctQuVtNvRYXsN5ab7Vtv3h1VvTIpup2dzqzt5TKDkuTvwzn0rSDWcyb5YAhAyVHc0QW8twsaaU0dtdPuJL/AHYl9Tmu"
    b"ynWajyol09TEtNIniQXE4cYPIY1ptZ3ht1uopwF3YC55/KsK/vr8yPB9oZkVjhhzuI7iq9leX00zxtNI3ljO1hjA9a56keZ3bB3i"
    b"dWkgVcOoYjnBFRyWFxeSLJPbCKOTgen1qlb/AG6WESKhZT6/xVfW/niiQDMrnjb1x9KxcUUlcpXEdvprss+nNIy/dxypqJb5biIz"
    b"W9kRzgLtrWmup4gqykBpOgC5Iqa2sZHxJGygH7wPXFSk73B0rmdaXd1lfO091TH+sPINPijeOZpeBu5GRWo3nOoilkRIgeATVsQ2"
    b"MULJJGzybflA6Cm5suMOU4/VNQmdJFtYEeQqV3A4IFUdKOoWOkzXmqaeRLGCY1PJcexrqGisIXIa2CljwQO9WAbd0UCHzGU/IpHF"
    b"JJt3uQ4Xd7nPWnijwZqfh1n1Qapb6rGd0VukGUc+7VNHdwXEEUzx3AkxuKTLtUD0HrXQzXOjQ232e6toUmfHQDctZ15Nps10s87h"
    b"5FGF54AopL2bd3uDaH2ZhubJ2VWiHTnj8qkgSOLaXuGYJ6ntWbJqC3DvDA+RjCgUxoNUhCjyg6Y7npVpXJlJPY1J23MXikXYTnrz"
    b"Up1SSVog0gKRgg46VmW1pc3FuJvtCbScEdGq5HpklupaWWIBhwpbk1Xs9RKo3oXC9pPbGOC9w/XiorJtj+XI/mgH5i3PFUYtFht5"
    b"B5SvubnqeP8A61atve6VpEyvcQ/aHZOVBzily62G7Nalo+TCZJWhi8kDKnNRW4tw3mt5e8jI54FU7a/TVHZbVNxd+I8cCtXUPDJg"
    b"0waxqxaxgUhY1Jw8p9QPSjka1HFplM3Bil2iUSZyAF4JNWrG6jZZoLtCrou5HY8Z9DXK3JC3G+2D7U5UnrSLI14cKJfNHL5zWave"
    b"xKq8rN+fVLdDuZRkfwrWc16UDhWVYyd2dvJ9qx72TyJQ1vluAGxzzTWvxkKWBHBIqZScdDKVZm2mpgOElSKUYzhlzml1DV1aJLje"
    b"Itvy+XHwAPWsaSV2f7QUwmMDAqW6Fs9qsTh98nKAdM+9EZuQ1WexJYst/qkccRMtxJ91HOAfbNJcJb2moTNbWrGfOJld/lU1lrZW"
    b"1syzi8kFxGdww3Q/WrM95LelEJBDHczDqx96uNo7l25tS/aRai6vI+ikgfcm6kj2qB54YiUmUKx5O77w9qlm1XXbWC3W3l2RSZQY"
    b"POPWuZv21m2mVrXRpL1mclmLYUD3q5OEhSVkdCv9tR3CXGklZQF+WNepqWewa5ydQ0+GJsZaNeu71rMt9Zv7aPPkC2uegVeQBVe6"
    b"1HUJwSWlDOeWxjcaylGy0Gpo19Pj0ZGH2ZTEyHG31rQMGnbmyomLZLBTgL+Fc5b37rtjkRdyjGQOlXYLyKGERyRvGgbJmUZJ/wDr"
    b"UJXKVQ07GVY52jtoPmbIAcZqzDeLBcANAvmKOh7H1qhb2tzdOLm3nYKp3Ar1A+lTTWl6MyxIXyQN3fNU0+hrGV1qWhqt3ql0yJbx"
    b"XG07BLIdoQf/AFqlltrZ4nKrlEOJMdX+ntQtsBbZKxBR1UnDk0w3ihHiKhdy8ZHarcW0VZEUVhYuCyqVPVVz90VYe1Rj5wvIUjbk"
    b"ADLMR61Xj1XS/LTYHYxfMz7cc+9TP4i0y/tXhBt42TLCUDDOfQ1HLbcpOKFLBLdmQKxA5J4wKqrqSrlzZnDcBlHWqJ1Nrr90DsRT"
    b"ktjim/aGiChXaWUHcxIwu30ocbCk77Fq41GWZ0jVRBEWxKzNjAp5tra5gdLV92wn5S3zkeorJlRL64aa6h+R+FjB4GPWp2trN/Lk"
    b"Fy8axjpGefxqW2KMXLcuWVqZn8uLzDs+8XPNOuLWJZC0u4IBgnnmmWsOxvMEzMsg3AscfSrcl64mhCxK0OwGRh1DURTerNJOC0ZR"
    b"h8n/AFVve/IxHJQ81eNnNHL5a6oUCruPYYq2t48sBkt7aKSTPy5UAVXdEnuw2rRFAOflrXldhWRFDZTMS63O4En5+9XIvDounVms"
    b"mLxkPH8/BPvSxy2LI8UP+rLYBB7VbN7O12kVtJtQrgn0xTXui9nF6saNPSO5+23sEwmX5QqH5RRcSXUp86C2lXLbVJ7H1quZdRil"
    b"+0W90wGcFGOdx9atJrF6HyyZ3ELtA4pS1C19CvBbXQdvtMDq56up6/WrrpcopkfYUxhVHY1P9sZX2lugwSTxWc2o2Ujzxu25gflK"
    b"HPFJQa1NIpbEkcV7bB7ie2RhyCfas6+uNQQJbLbbVc7+vOK0vJulQQyTH7O43Bic4+tVrlol2rFdrKwGN/oPStJaIpxSKtxbll82"
    b"d5RtHJJ6V7B+zHqkdzea74bnujNHPGt3bI/95eG2ivEZlleQStdMwRjlM/dHvXb/AAe1+XR/iXodwk6RxzT/AGaQY6o4II9ucV05"
    b"diPY4qMvM566ThY+nLm2jtrlQFXBXPHFSDc67Q2B9M1b1i3xIFwMqSM+2aqhjGMBM1+mQblHmPKj2M26hOGXOfwrk9dhzazIQMlG"
    b"x+Vd21nPcZKxkA9yK5zX7QqGjCjhGJx9Kcm3FxH1ufKl1FLFI7hlADnJz0GarNLNby4VEkXaT1656Vqai1tK89rbzoNsjZU9Tz60"
    b"RzafGUGxcqBX5fiopV5fM9OLVjJiuLwXKoIWUt6DIH41andzHGrSxRS5Ktk4znpWm1/YFwtsyAY+UMOaf/o06qzSW7Pk7hkZx/jW"
    b"MYqxorMxmEKTkptWVhjIPPHeleS4hJa1nDblwTKcYrWktdORJXNuVZV/1oHQe1Z9re6RNkGUE4wu/uaaimzSMLjbOy1MAyyzRjeC"
    b"V2twfr6Vcd7/AFCWL7DbQiSGLaS5BU/h61FeSJEBHIOG4Bi6H8RVm0ggQBhC1tx0LZJ9625UjdQSY1hqzW7QXE6nkYbYBg+gpz6W"
    b"byFUllZMALLg4LfStCVFeJEhkaTByQBUyJbKWC3AmcDnb0Bo2NFFMxxMY5n0y3haC2jAdj1Lkdyatx/6ZA/2USiPbkSyeo6ikcTy"
    b"75XiTIBwVPJFNGqiRbe2ckYYHAHFaWuHIhsVuwJFtMxB5wOmasRDUYpi1vNJETwQjUy61Sxsomup5AgDfMR0FSQ6hBKglgJKsPve"
    b"1aQnyMUo9hILO/1W6eB5J9yEA75Dg11emeGILOPe8aFz3xk/rWh4KbRDpM1u6qZbeQurDkrGfU/Wr7ax4fQt5t65A6KkRJb6V9rl"
    b"slVopo8HFJxm0V4LBI2DebHGo6tIwAFWDqEFtKE0+E3M6HiduI4z6j1NMbWbN8Jp2gLIv/Pa7X+lV7zUbqYBpPLXAxhF2gV6C91n"
    b"M9R/iMtNoMsYmbOfMc55Zs//AF68++wMiEQbVycn1JrsJrsTI8DtuDqQcGufa2df3mflBr5/PF9pHrZck0RRRXRhEQzkHrVyDT5J"
    b"SIdgG0ZL9zWvpU1nEFDSKhHHzVLeGG4SWNXEOw/K47ivmV7yTPWcVEwZLSaCRVtkBdzt3Hoo9az7jTNShuZIDcDyxlxIDyxrVuLh"
    b"7YlBcJKDyWHas64vJZFbIJbk4FWybIrmafTYg6QsZgeGZ/lz9K8n8Yafbya/cXMcylp8Syf75617fYfE61stOi0TVvAzTRyHab+3"
    b"j3sg/wBpawtUj0DUbx7iLR7eWMfKrldpYe49ea9LCWjc5sQnKxxyoIiIiVYt0AHWrayxrGsTbV54Gehr1G3f4d6RFcabHbpdzDOZ"
    b"z6Dris+48V+AbkCKTw7FKY/lGF+Y4ryY4BLeR4cZSZ5+bDVGlU22mT3Dvx+7XP0rpdL+H3ju9IeTQRaxHqJj81dDc/EvTdPtlj8O"
    b"6N9ndRhJWwfLP9aba/FLX5hHJeyGVlOQ2cB/qO1bRo4aHxMvlqPYnsPhJfSOFv7m3iyP4OMV1Nl8OPAujRLNrt3kjlgz4DV534t+"
    b"IuqeJZoz5y2ckQwvknGfrXO317qIeOLUL2a5DLuHmN/nitVVw1LZCcKj3Z7ne+NPhh4dsDZaVpFjIM5KsoZnP1rznXfjP4me/MWk"
    b"aFp0GmkALGYRmuMhnh3s4jLbASeOKp3OqxXwCRMq4PTPNY1cf0gi/ZWVzR1b4k+JbrUY7ibVDAsAxF5CbWU/3eO1SweOvEviJnt9"
    b"S1Ge3jRMBME7/esSGaOOXaYlJHO7GaWXVVggkEWDKfujHWud4yqOMbbiajpFzdXgu3uyxQArGXwPr7U+8TU7Zo3uro7mXgCQOAvu"
    b"awZDe6wzW+qTmK325Jj6n2qtaaK2iwSRQS3M0Mp3KCxYAVi6s5K7ZPtUnY1rbXtPNwLZHfZHnc46M1bkmr6VpWitKIDLdSgkt1Ma"
    b"/SuITR7pm8yFdvcZ9arav4Y8T3mox3tlr/2VRD5TgruUn1xUwlzasI1+U1m1M3EwuIW3xsv+TVi3vIZojGzJMuMYzVPSdAv7PSWt"
    b"7iRLmZW+Vx8oIqe20a/0wbrfSg8hO5pHbil0L9q5bEstil3DtaXyEHAPoKis76TT3CXNwXsYcruPOD7e1WtRaacQR+UY13fvQnPP"
    b"+FQReHlcG2hm2qDlo5D976VcPMuMmgXXbe/kaSFP3nAiOOMe9aF1qEcMcXnWzNgAkjvWLPos9rNujnEaKRnHJFaIttSE1sRIJkiO"
    b"TkcEehpNpM2vBq/Ues9xdbriGLy0P8TjAAqjdzW5uFWZDJEBlmj4YH61tX0F01usSsH3nJ7D6UkdnOWiWWBVjDAnC9TRCfKHLc5G"
    b"71O6d2kntvMVTiMkYY++asWEciSxTwyqkrfeDnpXYavpcNzcLI9qsZWMbFHTPrVKDTVtmjmkgi85TuO3lV9KPa30Y3SutDOtbLU9"
    b"VmMEzoqCQFOxb6iu5j8H3gjWWf7PCEXLM0oAIrG0y2X7RJORgBvmOe59Ks6tNEJlMdx9oiXnG4kZPaobjYzlSjBEfnxsjxwwbASQ"
    b"JDyOPQU6K3X7KyPKhkZvmZeMj+lVHmbKzrMAo42DtVjz7q9UpBGGUKc/LyT7Vi5K+hMY3JXsLI/OzuF7hTyaYs9rFJmCKWGPAB38"
    b"8+tLaafcC2NyJcheGRjypq19lmtLhWuApjkTK+xq0pWKVLqU7k3SESWdsZyxAAbgUklxrcUWySOPzG7BuVFaQOU+UqUz64qnc3Vq"
    b"szEQnPQNS5dC2ooxp5NX5IuJVI5baKljfUWUSTTjawzyPmra+1WZCpbRsSBlnI4NQT263QYBeW4BHrQoMm1tUZ0N6n90n6itLTru"
    b"yMpEqkIB82eAajj026BWJggUDJ9xU+nXdlcQ3CXFsPNV8IhXgqP60lGW4ovUuy3uhXbYtYYwyHBKr3qM2Gnu26dlyT24J9qpz2/l"
    b"MJIbVYRnOR3ol8tYtwJJOe9PlkzVtvVIsGC3txIY32M/BJPyqPQUkctvGGazmjGBglhzn1rHSK8u5RbvkoF3AD0qc245CYUqAT74"
    b"pKJnKb7CyavcSLc7pVBjABYJy3sPSoIvEcFqu9g+3+I1JKJpiCmxY3HJA5NVpNItieYiwPUk8GlOLSujKTnYjHiO1vW8x43VQ3yt"
    b"6U6TWGuGz9oYj0zjNPMFlBEY51jx/dHU0+xg0+d9stphR05qY029WRKUyGW+nkjEig4U44pFu7tyWRmC+orZ+y21qhjitfMQ9j2p"
    b"beO3UbWsyoHAGa0cOVDi29zn5IUnYyXJkBx97rVprC2gt42YeZGecsMZrcNpDJ8qR/Mei0+WOOJRFeRkcZEZX+VKME0Dp9TLszaq"
    b"we2hjx7CkuLhpW2NE7LnoMire+CBt67Yk6AY5FTPfWSQfvJUznOapNJ2JsluR2dr5YGWMagfd9KsNBYyYkluUacDCux4A9KpvNG8"
    b"LtZtuLnnnOKzJJZARCsYkxzg9qpTtqVzpI321m6tbc6dYX0ECk/MzIHZh9TWVcTxISSUlZurgAZrnbzxDHa7hNYng4DgfKas2OqJ"
    b"PHg2pBI6dxWTm90RdydkaVpqBhUMHVY0YMBGcbcVd1/xLdaw0brJJdJtAQP0UewrnotM0SRvNuri4tpCflGfkJ961BHZxQqIZQG6"
    b"BgeDQpu1i4dihLqlxIVjjtyGA5xWhoeoXtssovLRkikyCQMn860LbTbO9QPFIgljHOw8H60+WG5U+XbsJAB+8weAKp73D2d9TEdY"
    b"ZbrzULxpIeQecH1o/sm2fcDM+VPyuOM/WrF1BPBby3g0+WQLk9MZFSWEiXNukM1u8Ej/ADJzn8PrQ4c2olT7lGW0ugP3GpInGChX"
    b"JqvHb30kYjeVCE6MTithks4psSK2RxUV41hDC89vZGYjqp/pU8i3QciIrh7KWRJ54fmjj2AD+dJDe6fbpsQqSw47kVSS4t1jfUr9"
    b"TbwID8jcUtvBoc225gWVhLyCxx1oaaepexoG7hkCQrcq0jHJJH3B6UDyBlGuWkYnqpwKWK1s/OBiUFgNoQGpLmOKxXYIsS5+VKbi"
    b"3sRfuPhjhjYudrZXaNwyfrSv5M4RJ23eUPl45AqGWSOQlo3BTbgtjoapRpK0xSSf73GR1xU2Yua+xee40iN8yOAO4K1qLqNiERYY"
    b"FjRxiIEct71lLHcRkIESZB3YZrWt206+MUUtsftKriNxwAPaklc2glbUgilmgLRxjZvOc9MUSQXMbteyTsm3GAp4f6iofL2XRSeZ"
    b"mwcYBqtd/Y7q+8ufUJYghwiKeD7Grs0aKxZ/tiYyjzrVZCO/SntMmqxF44xEQcZJ9KiNhYyYRZimONu75jTFRbS4RIQwticsOpNW"
    b"pNFKKZOwDqSVi6YK4wDVCJICxSCKyj9MjOT61qSS2cSOjDl+m7tVC3vvDlpN5d7bzXAzwsI5J9M9hU3bZnKKQxY53WWGaa35HybB"
    b"0+tSpGscQa4u0dwMFQMCrGp3O+MC10uztQ/EQjbJx6k1gx2+pySN8yuEOGOeM0WuJVOVHR6fp9tdTrFHqqW/G75hnPtWVdvbWlxP"
    b"bW5A5wzY4I7moXttTkUPH5EWByS3OPWpoEluEWO7ubeSI5wV4Yn3quVJC9rLZEyQWl5bwhLkyRofkUHHSrVlBFeo0VqHhLHYVbk/"
    b"WrOnaKgAdbc7EwcdOPWpJ5YNMBnxMPMcLCI495P1FJR1NIxe7Fh0u4tAba3vPMZRkgdh61qWunQG0VPMNzJJ95j1HsKrLDfGI7S1"
    b"vLKP9aEI2g1nJd+JNMaSOK3hFtnh25c+9a2aNttzTk8MxW03n/vcLzsB+TPqamSITXCSh4Vt+hCfez6Cqtje60ZCZDuRh/q2HH1q"
    b"xbz6jp8Uot9LSaSQl8txjPpU6sloqM2qW0z4sk8pmwpY5IHvTbmx1GWVJrdzG6H5lJ+UZ71Jf39zZrai3tvMkMZNxuPAY1nald6v"
    b"dJ5xlhiiKhWbzME+wFLQd0kWtW0ZJLcBb+VAo+aPpvPrms2w0iKxRbzzV3E4DKflxVe5m1OPyE8xX34CoH3YHqfShm1SRzFM48gj"
    b"/VgdD61N29hOp2Lt7cXDrIEuSsTLtIz0HqKp2elxRYIvZXCjK7jj86SPSb5kZhv2Lyo5yT2xUjaXdwRNv3BpfU9qOVmblUexYe/0"
    b"1bN2DZ+bY5HVj7VJp95/Zl7a6hbyLi3mjk3D7xAYE0zSPD77910VSE9GfoT7VO3h+3FxJHdGREIYfIxHGOMfpTp3hUU+xXK5rU+5"
    b"bSzi1bSbXWXnVYrqNZFBPOCKq3eo6dYwkW8QkkHQt0rlfBGvwSfCrw1dXF4qrDZ+Q3mHByh2ke+MVA2sHU5DDZREr/fbpX6pg6il"
    b"h4yfY8qceSTRr3HiC6uCFDhRn7q1nao7S28rOmSUOMdTVmG0YKC80mfZBiq2qriPaGYbgQMit+ZNOxDPjzVY0XWLrzlO0XDngYOM"
    b"9KhtTHIZDMhjVfukjkj/ABqfXfPTXL9PNBTz5NxY9Pmqr9uklIt5kiWNfuEj5vxr8wx8bV5ep6dON4lwywyPlXCYXIA4yRUkVrcF"
    b"DfXao8ZHCKu1t3aqEuJlUPMqSI/C5+8PQVYe7kS1zvKlWCsD/KuWysjaN0Xrm7mliSMSt8o+Ydv/AK9V4G0xY2inghdyDhscg9qc"
    b"bRp79be2YohUHcTxn3qC9uU0pZgbRjsKkkrnBHf3q0mmaqb2NjS9Yms7B7AWcaCVvmZxubjoQe1VtQvL4Y2Ku3d1HWsy41iyuhHK"
    b"0zwmZgFyOpq1JLYWMnmS3TysMAJ2571ad3ZmqZpWGo39uoR54MhSAFGGP1qyLuWLyViXEmc4VeoPXJqGFbO4vraG9nMNs4OZYsM0"
    b"eR1I7002MJu5TBrKyOBhIxkEgdzWiiaLUs3spjt/OQGNicbT6etVYIYt4nd92/GSOi1PcwbNNguLnUkaeRsG3YcgeuapW1u8zyRw"
    b"qctzgnGaY1foT3el2LholbzEb5ju5DVNYwxQQi2hBJUfKB0X61Ss4b6Scxyybf4QD0q1bR3mnM28q8xY7h2H1pSi2aJnS+EruXT9"
    b"XD3Ox4LxPszlTjbk8HH1rsJdNNtI8e4jaeoHNeXpfXAmVZdsbhg4KdMjpXsMF0mqaRa6kuMzRAt/vDg19PkVbemzzMfTXxHPzRyq"
    b"2ftcg9gtV0tFdvvO4/2jWpOpXIwRTbdUUnkV9Ly2eh5VtSr9lWKG5mEQ+SNn49hXGy6m1xGvkxO3IbGK9AkIFvdPtziF+PXiuEtr"
    b"lYUWa0URnqDivAzl8qVz0cDFl2J7e5mj8wtDMuSEI4Ix3qe4kLGSEK+I13F8cH2qtuv7q48+GOOZyASp4OPrU8t/cAGG4t0hycYL"
    b"cKPr3r5mC0PWk2ZstzFcw7YyozzkdaoR33zMqDBzj5q17o6VCnnWqqu7/lofut9KyESC5l8kYKyNuY9OKqw0xIbi8ulcWcjRMuS2"
    b"04OB1rO8t5SzGVQc85bBzUyMLWVysjGIsVUjr+NRSanp8TtHcWEcrg/eJwTVxlyMVuZHCQLqkWpSwXd5IY485KNyRXQaRNbRO0ss"
    b"r4RSSrL823196bdWtvaxxFImuLt+Sg6D6moLeG8gle/v1O7BCp0wvpXmJym7tnhKHKVv+EksJJpIoCzLzjPGTTo9UEgVI7oNID8y"
    b"KfmA+lVZ7awLM624Usc8etPstDtIbsXkIV5O208g+9SoRY1KXMbkF9ZzIb393lBsKk8g+uKak8V+wm80qjcFm9PasTUrDWLzVN0l"
    b"xBaQY2uiL8zLWtFbW2lIgjmMxkXKhxwo9qagmjVyV9R6TWYeSH7QyoSQD0yKz3sIWut0DhVXrtPWrlzHbyW2IGTzie/SobZGhDxX"
    b"Nuih+mOn1zUW8zKUxlyGt3WIAIz/AHWJ4qleyWlhIv2uYtIvPyGr9nZW9w0ltcbyQT5coPAPb8Ko3GjedOQHEjpwT6H0rOUrdSW2"
    b"9hsmpQiET2MKu4YBlf0q8dUaVRHt2LgZ2JkVSg0IwsbmZXBTovQGtuw0ud4cxKMSjBAojNvToZxo80tSiZlEHmNIpYfeSMZ2j+tU"
    b"I1kv90tlfrMFPLKOB7EV0P8AY0UNw3mgqygBSvY1qadpVnZI7rAi7+X2jG4/SrbtojX2F9Dj47HxDLC8KTIIMgkAdfqa3dP03VEW"
    b"KxnuoiZAdjk8HHY1qtdWt7YXdppsBiuIhnkffrLktr+WCNGBVoh8zkVSZvRoKG5Baw7p5BLcCHyz949CatwQmGzn2hZ3c/IcZK/S"
    b"nPBAtpm4gLynhAOjH1NQ2LX1q481DEu7jjpWikkrHWqdPcT+zFSLfNF82MDLc596mmtjFa8nO1eEX+Jqr6h4g06OOXySz3DsBIWU"
    b"5/Cse68TlMFkfGRtHehuNylTprVmn9qe3QC7hIYnJB64p1tq18t0uRGiZ4B+YEVy+q+KrUlriWcK+AGDnpUWma1DPuZSPLPQ56ml"
    b"KSsTJwjsdjdajbRXnlRHdKRvZZD8oBqWNI5hmNhExO48/KfauUS5W7fzZB869/atmwupVjDDBTpzWaszmnWUWXGt7uzinkhvlaec"
    b"bRJj5YR7CsfS7PVTK0DataLGrcBRlmz3PvWobyIo8cs2S7DAx0qy0lrYyNc2umCd9mUZuFBxyfep9mmYurzMGs2tSY7i/jUgZKuM"
    b"Zqkbp7eTzILsxkfdqql3qcyNM9rBMS2SJzyx9KbeIs8KobG4gnz8+0cAe1EqaTujOUnHYjutS1IksyNK5OchsD8qmbxLrkjwWt2y"
    b"zR9pAmDGPTPcVY0/Q57qwZoJf3SnBaQ/MTUEsd3G3kRuq7TgnFaKdonQq7UdUWr2EyW+6S7lgmU5AA+V1piz3UozbTRyJGPmV+mf"
    b"rWdd6lqO0wTWsrLnbhlIJ9x7Uthp+szJIkVqWiOSQvWs0uYyc4yeptWN1JFAV1PUrOMAEkKeT6AVLHqb3Fi7W8GxlOE7ZHrXOv4Y"
    b"vdyve2wtiWGxGbLN71sLa3kbLZghmQDYoPX3q1o7M09pG1kNtL6+jlZbhzET1M3HHtTzLcWkbyl1CSHiQc5qBLnUdUA0/V4YzFCx"
    b"EDt94/jSxWkapJZ6hIQqtmFUPyg+polJbIjmaIH1eZm8oyM7EevatDT71FuI4pyXjPyk91JqraQ6XNdE/a1kmjGDt+7irq2VnDIX"
    b"U7Gl4Jz96hSOqnXUVqX9Vgu4in2C9tYYkA35OXc+1ULZnRZluJEZzzvB4HtUMkUPmNC7D03DqPpU+m6bFeXawxSExnjLnA47mp1e"
    b"qFOvF7Eia3a6dZy2rWfnSv8AdfP+rHoPWqmmie7Wa48zEYACg92rTNpYQ3jxTIJZFyMgcYqI3KSTNb28QVV6kDAp3uiZ1E1Yglsr"
    b"a+uEhiCGRQAfmxmtCOCzt3WOQKnl8HB6motU8NWiaXFqF5dKXuH2xxRNhx/tE9hUMWllwkbOACMJubOTQ0c97mxOIpICYZFAHfvU"
    b"EDbrcWzRZcsGWQdT7Vk3+mX8IjV7+JCjfNtbhqltkuhJGr367gflOeB/9ap12DzLbs8E5uUulc5yV9DTrjXYhsmu7mMIvQtyxqhc"
    b"aLIZpbuO+W6ZBuby+n5Vn3f9mTMotLdTeEY3ScqD9KafKrDavsWb25s7xzNGXQH15rKkjgEmWhkkiHbOCD7VoQ6RfxbbiS+g8n7r"
    b"YPzBqigN5qU0lvpzCRrd/wB5xzj2rNxbkZuk5akOks0UxBjnjDHO0jGR71eubeO6laS3RkyPnUelWngjhkkl1Od441XOUGdw9Kj+"
    b"1W00CS2LtHG3A38Ej3okrKw1BoopplpfSLEqo2w7hvPAPrVx9CxGXmBMbdDF1JqxBFpqQm5vZkjZehB7fSrEGooYgtteJ5S/MjE0"
    b"QgW46mPHojQP5QjZ0c7hDNyfwp8dlFd3BdisbIcFP4QPStTT11HVbmVzLGQFJEkjAMR7VTnW2t7jy0QrtPBb19alxsWtNxl7ZXGx"
    b"jbXcVvDnI28NTLVruVSkCyFlG7dnhiPWqerX0Fom8RtJKDxjkVBB4iby5N0UoLrggKeRVrXchz1NeW6vJmdb/UGaVgAqqPl2+9Fj"
    b"r2mQh2lCySRHC88/WsaS4eSL/RWZ3I4BqidHnmdRNC6SkbgUOKq1upm6klsjdvNXhS5aaCMOrc8+tRXWpQ28S3Hkbi33gG6f41n2"
    b"FlHYTSSahvnAUgKx5BPeo8Tv/pMGWhjOA2Mjd2FS0lqT78lc17vWZNTtbe0vbKKaJfmVCmGH19ary3llEhWWwAlX/V7ei1JYTJ5i"
    b"3V3Ogl2kEU67W1kCyxKAfQn75ofvI2VNtFD7dKG32+6Buu8jOPerUl5qDRLObqK4Y4HyDlhWibXUpdPks/KgS3mHzBwAz+2e1U4o"
    b"/sdpFZrpAjMXAZTkfnVp20KVPox6Q3ELhluogHGTHwcZqdktpW8p59hx9/Hesx7hCDtt5I5G4DN3p83+j2oaW5mf+8QufypWbISS"
    b"ehbGlagqEQXzqCfTPFLcabeQRAw6jINvV/4voKomS/nVILeW4jRuQR1HvU9zFrVlDG9oy3StwyyH52P+FJKw3fsS2ULOWQ3bySqM"
    b"sTWnpNhazyNPcSrDAPvSldzD61z17put3capNbm0OcgRHBP41ZS31RIgLifbEvBRDyfrVJXQbDtVtorW7lmsLOSfB+SUuRx64qu2"
    b"oazIqE2cowPTirA1SeApGIHeMsF6cj/61Pv9Q8u4aG3vXnWMbpCBwD6Cob0Js3szGuNa8QQzCCLTVkyCSW6D2p/9r36KJZ9MCnuE"
    b"GTWgdbtndUdRC7DbmQY4qRptOldoVlxhf4TnJq46K7MbS5tzPtZrzUCzrZSAHhTnpV2O3uoIjEsTE55APWr1nd2Voi2MUDtvBYkH"
    b"jNWdMtFuZGkE53k8Lu6H39qGnudFii+h6gipcSwbw3Jwen1FXxpltGymdopNwydg+5WiCVU2sZZ5X+9IjZX6VVu44LaIyJiCIHDK"
    b"x5Y9zV8ttxONtUTnVpphHEWZY4hsjA9PVjUttNc2yyXStueP7gJ5A9RWbBHIYy8sbxxSL8jY4erDtJKLWG22iNcl2bgAD0oUWtTW"
    b"LZ0qa5JfWJ/tMOYChK/39w9qzLKZdQs31S1cGRP3QLfcB/qazo7v7LJJLBOsjO2XY/dC+gzWRZXdvYT3UdnfZhmZilvuzsZvetFq"
    b"jZ1UlZnRC81zUjFb2JURjh9q5eTHcVM8vlW5+1XUiTDKsk3ykD0FZlqdQsbaNNzQSx/dmU8oT3qK6aQzEz3jXsjDLzOPvH1qWS5p"
    b"K464J8pliST5vxP1rNKo8MhudjAHCHPJ+opn2zU0meSOKYM/yhgMg+g+lVZLiWNHXVvKg2sDhRywrJ6sxu5M1LCCOKfzWiG11Az2"
    b"xWhG9uu/7QQGHCBep+tc8t6Hjkgw4ViJI2wR8voKksr19RuZWNhcxE8oxXhgO4q4arU0jJnRNr80MaoYYwy/dYenaoDrBn3B5SPN"
    b"4LqMjP8ASs68gmVY4VsBExG4y+buLD3XtVOdr+2hKSwtFHK21QRgsPX6UmnFh7Wz1OhfV7ma3i0t28y3hPypgAKT1bNLc38MCDEr"
    b"yMowM9a52HaJWt/tY8xFyydwKsHa5VYZQ0xGVDNjpzVG0XKpZRW59M/BQ2viL4aW7alHgWN/cKxY4ADHcP516bomn2T2qtbW6hDk"
    b"hivWvkLSviVrHgvwBd6AstsPtt79tKu4DPxgIDnIGf0r6C8PfH3TdN8Iadban4dnutQlgV7hoXCIrY6LnoK+swud4OhRUK0rWO/D"
    b"cG5xmfv0aLt56HoslusbFAOOlYviC2/cttAGFOPbiuAvvj/cu5XTPCapk/K00+/H1GK43xd+0td6ez2mqJpUZdMhSCNn41rHiPB1"
    b"Hai7ntf8QzzqMHOqoxS7s8q1aS0stZv5J5CXS5kTOByxPX+dN86ytSFnTzC/JAUEkVRvNTsdc1g3cceFuN0rBTuQk9CCe2c0QSGO"
    b"4ImZgU5Ga+UxddVqrkj57HZbiMpqvD10rpX0d0WlubJ5i8QjVE7NwfzqvdrbO32oKXKjLRq3yE+v1p8yWgh81YlTPJPrUVi8WwxC"
    b"9MUTHC7124HrWD1OVSTJxby/ZxJa3LJdPzJnJVVHYe9QLfaxY/MJVkRmxH5qbt2OtaM7yw2xtYJYZVYgLKpzu9ead9glktC0l3bI"
    b"IGCRJu65raMeZl8tzMi1uzhucyafA8jKcxle/rV6z8QaJGJGNvFLcyD5htyFX2FQtokxDC8Nu5B3KVbDEeh9qWPS2ebzIdNhtyiE"
    b"74zwQfr3oV0wtJENrqGi2kn2wklixK+U2dv1HpV2HxDZ3jSpFcxPJg4kCYI9qyrDRfst0Z4Fs7cqxZ3L4Z/qDWjeW+hWO7UIbRJ7"
    b"m44bjCe5471Sbuaq9jTgtLa7jEgZd6ruOT3qQ2vlzRPcXCusy/LsOCvsaw7addPeNTudpOSo5wKmu4YHtVeC5lgM2SpXkj/CrehS"
    b"lZGqNO3SbYbzai5IHUk1Xm+02swuptQjEStsKjqT61nWWjX0QzcXsoXHzS54+hqZ9I+xRW880jSziU7echh7j0plJ3NC6vXnbyZr"
    b"VFIGMgcmvS/hhcnUPDl3pbHEunyeYue6N2/OvNrNbiUSG4VFl6xjGOK6z4TasLLxHdafLKSb63dUBHG8ciu7LKrpV0zHExUqbOvu"
    b"oZS+3y2JqrHYaoz/ALqxmZf92tHULm7hkO5wrDrimprNwqANcSjHcsAK+/S6nguRa/4R+8l02Z3h8vMTE7vTFeVSabNghZVCAnHb"
    b"AzXpaeIJxII/tJlD8EB+CPSvMdS1axGoS2UkwRvMYBPTnpXhZ3FSgmj08BLuWtMe9tRJFEVbdkLIRyBV65NrcwLbXSK5iGQx9e9V"
    b"LSeCJfMmnwCOAvWnyKrQlomPnscsOvy18kpM9fczdVYxW+5IlYp8iIB8qg9Tj1rPkj82WJUvAIlGWAGD7CtC5MrKyTw/uwOvRgaz"
    b"ru30y1ffI00e8cY5rS+hKIA8jzFSV8sZ61BqFja30yz3JAbYFGB2HSrSImw7FLc4BPeiebypNnlKMDoR0oSHd9DmJfGVtLKE02SN"
    b"YehmxkrWjDq2ma1/oOWSbAJlZf8AWfj0qlZ+GNNizPbSloXXJ3jBJ9Ksm0ktraOKRUggZ/lc8c/WuD02OBU290S3R0W1ZYls1yAA"
    b"zN61Y0RNJsPOkaFpWl5zjge1N8q0uJys4LBBkke1Z0+vafBcx2bRSyRvJjCDk+nPpWald2RHsrs15rawuiZPLJkPU1DJp0kmMwHZ"
    b"GMKx6UG4eBnim2RxdVz1+lTbQ8Q/0uQ5H+rz0FOTktCJ0GzLmtljk4X5amM/lfJKgIPKAjPFXljglt/Kto5GIbZuI4z6UXsC295F"
    b"DKA4YcegqeVsj2LRLbafGliL68CpJ5gC28fJKnv/APWqjqDW8c5RYxD5hwoxg89Pxpwmk3N5ZOScfjWbr63lzBZozqLqScEYP8Iq"
    b"HS5ma04LYmv9AvowtoEnMrYLLI3yhT3rTtmvbfEaWvmWsa7BsODxVX7dfy3srTXyoQAoMh+8PShbx1cRiPPXbIr/AK4ptKKJfuy2"
    b"J9RN26qsQijxyig8j/eqnBJdmbbNmXHDENgA1NNqCgCTzo9yDBAGcn1rNF6s7SI5DM4yI4j8zN6n0FZLmlK4nNI1YpprTejXogjJ"
    b"3nC5yfrT4r+M2s09xMZI0BIYjBc9gK5yPU3ki+x7kZySJec7QO1SPNHJA0YumAThAB1NVJvYzlXtoWzrhuNoSPy8DjPXNaEMlxeW"
    b"01zqMpRbePekajP4E+tYkVlAtssgEzZbh2OCfWpdl4WJW7cIF4jzkE9s0o3vqQqjlsWL69hS3hmn04OsoG1sc496pW97oN1cyWv9"
    b"ntM/TBGDn0FLH5yx72hHmlsshbIb6DtWZcaXrFzfCS0ulinjyypj5wP8K25I6ClKeyNfVtJ8OaZcrAbSLUbmRQ80YXIiJ6Ln1qrD"
    b"DoQPl2WjrbDPzPj5V9aii0rWLezZ7W+ja6k5mAGWb3z2qkqa4F+w3cDPbyHDojYdjVOKJvO9zRtdQ0FppbSFPMIyoO3hvoakje3j"
    b"2xRyHaxyBjJq1penCHTZdIis40ES+aGbBZD6ZqWxtIIVixEN0p+Zu/vWfLZaFyipbjmt2gwI4C7bciQ4P6VKl03kLHdRr+6O6P6+"
    b"9TXtvdWUYmgiLRDkt14rMZ7y+geZXiikPEYbowp6pE8l3ZFqe6tmV0mKhxziNePzqsNYs55xHJNOrgfwr8p9qhTSvEUdm199hE0G"
    b"cFgeM+g9aS13CVX8lgzLzx90+lQ5aB7OxoQ6i1qjSpmNJsbgf8KZ/aEF4CRa4cH5WU9T71Xn04yDz7yYEMeIs81ctNOhjtC0AjT9"
    b"5liTyw9BTvZFK+wXeo3epRJLeyI0sR2JtQDaKsQXt3YnypRtVkyGAxVK6lRp/LtLeQ4O0tjjNW7SO5uSQ9yhMRAw5ycegpJsPZ3d"
    b"yvCzancMCHV9pKsevFWo7Vba3QksZOpYnrUEtzN9seOJGEa/KSB1+hqeafUxEts+kzADBjkZflPvTs3qXGFtyKDRlLPM3nsOvzdB"
    b"9KhfSo7wiGObYDxg9/atKcXctlh7ghxkAg9DWdDp97HGbtbzfOoyxf7oqUnctRT0LTaPa6bAbeNFEpwGPU1GdES43tFLIPLGSX6D"
    b"6Vas7WRGF1qTqfNXP3+vvUGrXErQm1t5TIC2BtPUelX1KcYpFr7DbeVHbun71U3bxzuFQKI7JmEOX53FfX2qx/bbrFHF9k3LCoBV"
    b"F+Y1AmprftLFaW2wMMsWXkD0pu9tCFbohs905ma5ltVgdl27FORipFkFyYoNO0mbcwzIyrkn6VE+lXM8XnuzLF2A4rJlHiyGbGi6"
    b"u0IJw3rt/pUrXcu+upo3t3JfXeEUiS3Xyyvp7GmRTTO8bJGxeI49hTLWHVQ23y4JC33pCe/fJ9auq2rRxvAtvboEO52Hb3osjJp3"
    b"0MXWNJe/mN0blkmDZVd2Fb6iqVzoGt3HlznVFiki+4O341080KxRpP8AahPKD90x8j6Vg6j4giWUwfZrkSE8lkIAHtQ79AcbbljR"
    b"9O8VbZpJNRtUjKbS4+VmHfAq3p3hxnt7ho7gpcHjLDO4e1V7q+1e4kguBpMkdgoUfKMOx+lbVxPKUAtIplfHU8bfrTTdtSoLW5n6"
    b"b4MmshJqerSzyRHKoDnaD61pWsEWlgT6bYu81wCjOD91fU086zexafHaySPIqDBBHWm2euW0ETS2llI8rDDI/C59TTT1NrxiLqGm"
    b"XhgikjCOyncQWGD7Y61janpUurWzx3di9t0BjDYP1GOgq9PrlusRC2c02pHLJck4jTP8IFZTanr8jNI0m524JA61E0zOpOJAnhRj"
    b"biKOZoyOjO2cVrWGh34tHF7cWrzxY8vyyArj/GsWU6xKxa4uMqvPlg81WS0mlleVHYSDJIVjgUJtI53WSehqXNnqdtMtxLEsCHrt"
    b"kzgeoqlcSXjTbreF5I05Z5Dg/SotOmmjlkkuZCSF2RRu3Bb1OaszRSRCKW5v43LnDLE2RH+VVJKUTOVVzloUUurq4ZpZ7XyduflJ"
    b"zVyXULaOzildPvdGQZJ9qsTSafcRpEiFQh6k/M596fbW2Ig3lxG3zweDz6Cp5Ux2J9PeF4zfC3DZGNj/AClR/eAq09xHJJukK7Yl"
    b"3KR1asJhLLOX89iOy9AKsL9jgiU/aN7tksP7p9KpJXsbJ20LF7f6c8MUTqvmXDYUEc1rINSubD7LYaQjJCPlEYB2n1x3NcnMMzRs"
    b"0YaFfm8z0+hpsGqXdrM22eZIc4V1JHHbmm7LYqEkmbq6eAc6hKquvJXaASfQ1sWiSRhbGTSdOO9MxPM2BEP7xrkbXU7SV2N3ceWc"
    b"/KGPzSH2q1MLqWzkltXDLwCjZLvz/KlsaXNm/sr2G28zUWt5lVgE+zvkN71BCunwCQXEkkwl4jiDdT6VQWe8sXisryEohTdt780p"
    b"eKDLRW8qTINybxVpJ6lbmj9qiMkVpcQRK4O1yP8AlmtTRAOGlBUQxPt24+8PWs/ZtgaeUASyjc5VckmopLeceWHuH8o4IKnvUmdm"
    b"pXJ9Ys7iS7jbT7qMwMMtg4K+2Kjd47KaOM3bSF+ob+A1UvtNuVm8y21UwwEAD5ctmo7i0gSSOeQSLtUb3d+WPrSvcqU1Yu3d/JaS"
    b"SYEhI43DkEe1RC3hmCyHU3jLDe0OM8+lWNLMDW91OSHUcW+Tlmb6elWW1C7m2obK0jVRj92Mu3/16ZjLuZsImkZohMu0KWYEdB9a"
    b"itTDbyLcpb7mzwD/ADrW0fQdY1a4LxfY7NX4drlwqoPVq0JPBOpaXHJGdf0W5MZLlEnBLr6rTlDQXs3uYiJZagXE8KSg9QR0NLBo"
    b"WlkkIuNgJJB6U3y9S8wwQaW0cR5LjkufQUGzvjPm5lS1V+Ng52/WpjHox+zZv6HohuyscKIBJx5kjDkewpH8PWNnd3EV08m6PJOG"
    b"xxXOXOma1FOotCijcCkqSnP4CpptVnBZtTvMzEhZAOu33rpkloi4Pl3N+Kzt5bOKK3le2uGffGVbjYO5rLv1gtp/MmlM8jffB5+X"
    b"txTbm4D+VPpNvdT25TaWPH4Core4H2hHWNnkQHcCM4HvUtXdi3ZlltdvGsxGsavbr8kW7qg706JmmWKd4yyRNwvY560wyyXgZbyB"
    b"fKJOAgwc1Qup76COOEMFgVsBB1ptIEi7qmk2urSTQSlwjDckUbYH0rK1KP8AsmC2tbiCKIN8irGuCB9eua0Y75YIvPeVQVbO7Pas"
    b"vWry41C4SRbFzbg5Eknc+1Tzimk4knnXen2DI0sswVtwXdliD3os7ye5Gy5uRCU5UqMl/Y1TOpXu43ElssaL8pPU5HYetWYb+F7m"
    b"aa5Xyo4UDZK8yZo5+5jF9zVtLlIJjcXl4kWxeI15yP8AGpbgWc90t8YopUkXaqvywPrWXHNfXtw0em2EU1uF3Msg+ZR61Z0yyleU"
    b"xSKVO77zdAKSaNFKTeiKkt3a215HZ3DSeY2Ujz90D0rSB+yWxRrqS3Ofuk5Le/tUPiDw/BqFveFLrbIzq0DLyVx3qtBYay1tE9wy"
    b"SSpjdITkOB6jtQ49mL3lqy/p6QtOId7F7huCTkk+1VNQmeCWRbueVvKYoCF3cjtUWnfbjqLThV3pISpVuIhjtUvlTRXWxLkvC4LF"
    b"gMkt71F3syVNspSNAI9wt5FncgmQ8My+n0pI51NysyQiNB2zRIktw+J5Hcn5cnsPSrmmaNJc3GAcRoMsSMDnpz+dUlzPlR00KsoT"
    b"jKDs07r5Fy20iw8Q3sK61chLBJlYyFMnd1AzjpXe6ro+pzmM6Zd28sKqADGwYgfTNcDdax4c02eSPVYp3tYlyIYX2kt9e3euKu/G"
    b"dsmpSSeFYLy0tm7STksT74rq/wBUJY2PtOa3kfqWWeLMstSpY2PtGuqt+R7FfXVp4dsZbrV9eDPGOIVQB2PYDFfMnxE1e51m+uL+"
    b"6JzITgH+EdhW3qut6hO7TOx3tyWbk1wniW+mliZJGDE+1e9k/DNPLbyk7s+X4u8RsRxHD2VBckPx+dj0f4K6pPqmiSwXZ81rKbyw"
    b"QdpVTkjJxXo1xeL5Mam2WML8pkbkuf614V8GteXTp9S053P74JOo91yD/OvWJNUuL61V3uA8cR+VduGHtXj5hho0sTJbXPkJ46tj"
    b"FF1HeysbcEUEjIIpQ8TcjcOM+mKs3FpHeXEZu4GWMfIGHGR6j2rmodYt4JjAkvl3bcYMeYkz6n1roLa4MdrHBcztLLGpIyP0Ge1c"
    b"UYX3LhFJI0IIvC0M4ttRgumjh5GzIUH1JqlJe+Ho7kma0dFjz9nBbcGHqajN9Pd2bQyMY0cEhP8AGoLGWxgXy4tNR3kXZuk5APqK"
    b"1S5Vobp6XJXvLr+1Xktgktr5eY4m6k+9aNrqtxZy+fNarcOYyPKHCqawdQ1Kxluo7eK6ZGQY3quMH0qzBHfRJ5rSCYnqxPKrUa3G"
    b"m+hcS6RX826t4czZA3KW+b+6KeyocJcJHEnOY15yfaq82o3Ah+zWqAx464+Yn61m3uqSWun2tzNpdwhDkbVPzY9T9aq43OxqG+Nv"
    b"HvFoZmb5CFHzD0xWWLjxTbTGGGaHDHcivH8iL3yfWq2n6xqF6832fb56neyznYqL2571rXGr6pcTQQ3EYOVG0qoUAe9CuJ3ZOb7X"
    b"3lFu1iGUoDvDYUn1xWjHY6tHbxSzBhPK2NzjgL3xWdfas8UB84MssS5YoO3+NMn1ia+hhmm1GZVdQIwc5U/TtVxuawdtzS26lcXy"
    b"hpkRFXCox+ZwPetbwnMLbxHptymd4vUiCgctk4IrmZLc6haiNpi7RdZFOOa6P4dIE8Z6Ml++20F0DLz1GOM/jW1B2qJlSvKPKkey"
    b"a/FZ/bZyw2NuPBOK4TW/D8OoSArqzQjoQhYkivVfEraI0zT3F7bxsTkF3UA/SufbXfCduDE3iTTlz1UMoNfbxxdLlSckcMMnxtb4"
    b"KUn8mefDwvp2hWU2uSvfTJYgSsTKflH0rDv7myuZhqMcKnzR5ivjJwa9VXxb4A8q5gudb0+WKRCkqbwdyntXl9ytp86WLo1sGbyC"
    b"vQR9hXk5li6dSPJTldndTyTGYSDq14NL0KKalZyNJJLdZfYVVBxz603Shd2wPk37gMSwZuce1Qy6NZOvnTRZZztDqav6fbxwlLaP"
    b"OxeBmvnLamvLfYkuILseWDeB2kIb5uMU24tJX3OSrNjB9qtXemncJk3E8DrVO9tJhkszA9Rg1VtBaopyW93HCXtyWAPTPAPrWVc2"
    b"L3EnmyTTs7D5ipOM1pXX2iVPLV2VfRTjP1qKOAKu171kI6qCeKaaQK9inPPeXNqtlaIklvAcsFOGA9TVG9uL6/jSO+ZGijYbdn8O"
    b"Omalg1W2VJoRjzZUwWQEbfTNZhhu2tyY7qMOp+Xcnyn2NefN+7oZuS5bs0ZWuCiw/al2nk7B8xHvUtu9nDbtNF5YUdWYfNmsu10+"
    b"/tr03lzcCaYpzBEP3Z9MGoL7S9RnWa6kl8iWbgRp92Mev1rCMnF6nPzpK50Olz/2hdyELB5UYzJJK2QT/dX3qQ6ppYke2SRtzuDJ"
    b"IRgIPTNc3YadNbQxW87uUhO6Nf7zHqT71oTabbqm6+RpBL86R5xtPqa2u5aslYpGtLq2pT3LR2Jg+zJgfKvX3NMa6jmLNJKTMoyF"
    b"x94+1Zp09pbJvJvJIUkO1ih/h9Ks6jopn063vYr7YtsBtIOCahyu7CVdN6kT6lCIpGYtDNt4DDBzWVGZ0volhkeS7ZDIkTA/MO+D"
    b"WxB9g2pJcBXZ8Z38/jV/yI55BPeXUA8n93EI8CQJ6CtINIjmcXdHMB9Qe4IltVLqpJJOVUe5rRS0geLzpFmXaMPGh5cnpj0FbFta"
    b"6btljSTe+DmI9Pqahgs4452uJJi1xjDrngL2obj1L33M+1065nljs1jEKMfmdzwPam3mgwwXMtpExtZyuN8fIYfWrVzHHd3UMSSP"
    b"mNs5ycfjXQQJHcB7S4kSQ7cswOD7YpJxWxm6XNsecWvgzVYGK294rDfuJLcmtGDQlSVUOo+ZKrYeNB0+prqks4iCHTzI0bDHOD+d"
    b"R6hbR2kZlivoZYy4AWNcGM+hPes5amP1W7MlNL1COeRg5diu2KI9BUv2CaOQwKwwBljnOD6CrgvLsO4ilJeFdyyKucDuT7VTkiL7"
    b"rk6hsZyGCJ29/wAadramkMKogmlXMki7ULAjj3q9Y25sfOuGt8XEiGLc3ULRY+cbadRfFVk/hPU/Q1DAbu8ux9snxFEAF9wOxpNX"
    b"HKlbYq3sktusUsafPCCDs6yD3qTTYbrUoTOkaAqNxLdat3t28IItrNT23Y6VTSPU5EitIY/KBbez5+7VytKI+WxPZzxTx3IlQruT"
    b"b8vBJFQ20dxGrNI+UH+pTHQ981PM1vZFbmCznmhDbWwMtK/c47LVhpJp5jDJpRVSu5ctgZrJXWhLiipea3eSWZtZYPKj6sq9WqlZ"
    b"S2t7JueF44k7MvAPauisNNu47hbme24CkbWGcGnS2Mt1uhvJksoEO9ZY0yrN2HtWihcaTuZeqw3F3DFHLq8trDH9xEGF/Kp9PtEt"
    b"wjoGuNnJY/xe5qVdOuWkK3N3DGi/xsSwYfj0q9G1vYsFDIUUfMARyPapkivZq92ZcyRXtxJd3CLbW7fKPVz/AHRVcJFFJI+AqxgC"
    b"NQclfrWpK1ndZZUym7Ma5+7T7gW0jNGlrHCI1HOeW9zUuN9hOl1MtZLSdfLkulHBJHSqelrYWd0102oeY7ZVU9KuzQW0rCIRxZPO"
    b"496hh0+1guJHtYlaR12kt90D1FDTWhOw7ZO87L9rDq2flVelPF3dWgFot7O8YB3pKc4+lS6dYRWEqTQ3e6QckntVv7CZme6ljOJT"
    b"/EKpRkOSbV0YKCSKdXbUCgc/Kjmrkl3cLI1lHChWTBLn7r+1a+owaK3lyWun70xskBBJU+oqOKwsmj+ZCiof3W7uaNUVGDSM6+tL"
    b"O+hhkHmTujchTgR+1LIkVxcwiCUr5YxtA6VqmyvfJeaxhRYkGZGHXFZv2PV5A08UEaRxkBV/jY+v0qkm9QcB1jZsbn9++0K2d3cj"
    b"1q5LewB5BBCF52kgfeqGK1uMSPM2LlvvsTwFqaC30+3jlur6VvLhxtVOS59KV7KxHvIj8+4MyqzYgUcKOmaYguLkzT2UanAw/wDh"
    b"VafV7RZxCySfMRhVQnGelX7W5tmlMKJKjDnpgGpt3NEu5nXN75SCBrYwuACV7Z9arNePFNi43gSDj1P19q09WmiWRpLxcwquc+9U"
    b"ntrq7hF4sZYRsC2Ryy9gKmL1ZFSGmg6KaGcgEyK5zg44plzexRQKLmRWlBwhK84qYzSzwSvBaGKJOSSvQ+lUokhdg11CX+U9BzzV"
    b"t20FLSNi3f6zqyafHGFJ8tcxOQPmrIg1vUrqMGfKS/7VTyyLHLGss0jRR9FI4X2rLvIFluPPS6Z5Gb7gPH1qTNzsb1vq9usTx3Up"
    b"Z8Yz2BrntavL9PKu7K4kBgOSsfKSD/aqA6bbLN8+qBieoHrVu1tbeNmtlnnVJOWx0b2q42TuYOo5aIzn8bXUiveaotrHEvyKEbDA"
    b"/wC7VIapP5i3TamPKfkKjZAFbn/CN6S83lNp3mK//LZxytP0vw3plmZGS1RV5GGGQnuBVSnHqZunOT1MKbxJawg7L1rh84WNeCfc"
    b"nsKrWvjQG0e58+IHf5QiUfOx/wAK6+HStPUO32e2JcncNn3qqS6VZabP9rXTbWPcBtYxiqUoS1HKlYx0v21OQ201oWDplopDtbPo"
    b"p7mtq00u3jjEcUBjyuWTdkg+9WHsbkz/AGx4tjLHn7v3R6j0qxbWU9yvn2rsQ4+YEYJqZWewQg0UBpEcBkvLjfIcY6nJqeO5hjgE"
    b"EEHloOQueR71JLf3SyhWhDbTtwOn41UdXw1zOjJuP3T2rNqzN1HQtCyF/BsS+ZZicbCuP1qqdFntpUE0u5gfmx/FUv2t1x9mhdzj"
    b"72KjbUjDL9ou3aNV6kg8U93oUopjlkCZtbjT2jtwfv7s4pk89rY2zn7X5iLyEC5z7Vfu7yGNY5o0cEgECRMbvwqrcA3JQuka7xuy"
    b"BxxVq8dWXJpbEFncnU7HFrpSRs2czTL8w9h6U2F7/Rytze6nGI4ckwxJuZvTmrkVgt0hWW5mZQc7lOB9BVaW0smf5WdirBWDHtUc"
    b"2t2Rdkmm+MtJ1CFrueIm7LnbuHBGeM1OPFVncXrC/kjmmxwE7D0xVNdNtLecNDDGEz0AGCfWriaNosFxm7stvnHc7R8tn+lDknoX"
    b"Fye5of2rbPGRHG4B7A4qzAhnQpBp5lijXc0u7hPrWZP4eCZmSV1izhY/4setVXj8S2UrLbTFrVP+WadG+vrSWprfuXrlliiKSqBG"
    b"TnzCeKk06SGcfYwqNEwL+a/P4VXtU16Rdl7bwxwEZwwzV/w/punWsVx9oYPJNuAC/dUe3vTjysyaSdx0NkkkAvZrRECExqRx+VU4"
    b"9IkmkllN75ZjG5QOCarppevWl8lwNfibT0fAs8ZY5PU10ctnZXSnyoZBwNj5wM96pLmeg3BS2MyNGSNmurh3BGWB5BNNGqaVPNsa"
    b"OOK44Vdqc0t7pWo2ZNshE5nBZfm+UN/dJ7VjLbeIdOb7VcaZFndgnIJH0qW3sUovY0NRvLtLlFS/CmL5yucAD3rHvPEGtS3Ju7PT"
    b"POjHUEcv7iugnt7XVEhMFuqsBl42Iyzep9ahuDJHALe0D28oODK3T6CtFaInF3LGlyLqUSaiLCeO4j++H+VY/YU25lla6nkh0yC4"
    b"DDlCMEf7XvTJjeR2IhNz5iuQSqnkv60660+SWNGt7lFkiUGQb8MzetWnfUhy1JbG/Gzy5YmLgfKinABqtmOKbPnRiJzksp/i7g+4"
    b"pxEkYhtZ4Iw55aQNw57A1lak17AZZlmAaQ/O0ceRn6f1qlC+olU0NmUOYsKWgw4+YjqvrTml8yK+uUsmCQxlg74OeP4a5u31DVrv"
    b"MMsT9MDJ4I9fao5pGmX/AE25uoZU+XZGxMe3/GqaSIc+Z2NmE6PcafAZIyLnaCyHpn3FSzizltkgtULyA5kkduF9gK5i9ttQSEHT"
    b"Y3eY8jcfmI9qZDY+IhGTNYsnmLzl+Qe5xUNRL55WskdLLPALdlmaKMj5Uxzt9/rUVolptW4DmYk42vycetYaaRqsapbyxjyGOTkH"
    b"dWs3hy7gSK4Fx9mSUhS2eAvqKz5UwSbLMGuiO0utOjiKvczq5mi4ZVX+HPpUySyPK3l3JBiUuQxzkehqlHoiRq0FrMzoCQJP7xq5"
    b"aaNJbSKtwJIFHLF+rf8A1qUYq5UXIbYXVmltFdTXDDz5SFTrketPu9at4UJhkyCxBx1Iqve6MwLS20hePcWXaMnHpjtVO2mhWV5Z"
    b"pY40ZcHcv61d1FhKV9BZrq3ceezywx4yp5BJ/wAKz7aWEMb9L51GcFS3DD1rbsL+SGGaBZLW4ikGS8kW8/QcjFdJ4C+Feq/FCz8Q"
    b"39vFBbWPhyyNzNMIi/mdcRqoI+Y46571UYe00RHK9yj4G0jT/FWoQvqepmw0aPnUdTWISx2gOQgfnguQQP8AdNfUnhX4Z/BXxToF"
    b"rDo8lprhgjaCW8gudrlvZB0I7Gs/4DeMvgb4t+By+B9D02w+VTHrlrchftMsylvmb0I3HHpmvmr4y/AjxN4d1W48W/s7ePr3SnhP"
    b"nf2V9o2ASrzkHoR9a+gwWCp0481QhyknaJ7r4t/Yj8A+I5WuPC/i7VdClVG82K5PnpPJ/C3PI9/UV4h4j/Zb+MnhTVhZaT4OXxDb"
    b"mJjFNZTKN/bLBiMHvXTeF/2jfjh4d+CsOsfFezgj8VXN08OnqyhC8KjHmMBz7j615/4Y/aM+Kvi/X5YJvE873Ea72WBWwuO3y11V"
    b"cyeG0pq59Dl3CzzGEataSipbXOC8d/Dn4veDUx4g+Hmu2ImVip+ziVcDryhOOo614f4j1e/hkMd3aXNu3TEsLIf1r6ik/bR8V6Fq"
    b"t9o2q3L3iI4ikjuNxPHXBPSmL8Yfh98Ro3s/FdlYFZvk8mWMbmz6MORSpZxVm/eQ8z4UjlifLUUl5Hz18C743Hjh4pF81RbOSPWv"
    b"ou0J8k7AinnliM9+K5m1+HvgnSvEZ1jwJZfZTLC0LMpO0g49e/H61tR6ZDMUiupZl2ZBwDkHPH1zXkZhN16vOjw6dBxehpQCykjl"
    b"TU1TesJaFUXOX/2sVJHcSX8EAaLy3gUBV9B3JNVodJ2AXNv5jhht3HgE/j/niqosdSmYhbpUtwMuW4yfQmuJUmjq5Wi5eXNxdBmt"
    b"WUPbLtY5yDn3rQhml/s5LqO2BVBtzj5m+noPeqVnHp1kuGlBR+Gx6/1pdRurVYVY3hjDjbGpOM9sAVSg09SuTQivNc01JFtbnS2j"
    b"dmGXRM7M9yauQXSwQSW0jlmdwY29ay1+1pP5DHexHQ85FaOnxXhiYTwRop+VMcn6+1W6eo4LoXL77M0Ijt0jilkAAcPimR2NwIWk"
    b"vZCZI02JGWB3j1NZraZaM7W1+Z/LRvmCHnNW2lsbWHZbrJJzgqTyR9aXs2aez1JriO1W3W2lhD9CR/iaqeTJfzibUbC1cQDC+VOy"
    b"717fjUy3Gm7v3EilgP8AV7ssfaqVvb3l6JJm2IqNjZnBxVRoscoqLOltbWJbRLh7RUBPALbzn696q3Flu/fyxRby+SEPBrI+0X9k"
    b"4hMoKHoVbhfrViKa5B/do5yMkv0PuKv2RqkkjaeBAViDbQyjOOMZq3YvZQRugikkaIYyG+Ye9U4guoQeY97bpCOFlzhnPpip/wCx"
    b"Liwjju7W8iTzDlvnyWPrTdHSxpQqKnVjJ9GZXiu8tLHw/f6ldavLNcWkbOkUkjZGO3tXgGl/GjXkvY7m9tobmwbBeMLltnqD616Z"
    b"8U/F8iaJf6RFbwR7nKXM/G6Yf3Rx09a+fFtyEDIoVEG0dgBXTlWTzqQlKu99j7PiPjt4eGHhlkrcvxaH0i1/4ZubSDVNLt5rlLqM"
    b"Sgqp+XPY9uK7fwxrdrdWEOlTgRXQXcsTDBeP2r5i8GePL/w0h0+O58y2dgxgflM+oPau00rxpDc39xrVzeeRqEZVrLafkQDqp9sV"
    b"z/6vV6Ndyi/dOrM/ELB5vkyo1Y2qnvK3mnqWWQccqAeMH1NPibTxGwknOVwQyHI5pdJvBqXhbSNY1vTlQa9HI0aqvBCEZye2etSx"
    b"6PorTJevcyRgAbYFbAz24rSeGlTdmfnUKyqq8Sq8kcQ8y2uXmYPt2ljwfQ1FObgOzS3JyP4T0FA0xbeQtHKTFLMXXc3VjVW6028Z"
    b"JkB3lm5w2dorLlexd9CWC4gwfNbdgZypyeKovqWiXEjSysxYnqflz74rKvbl9I/dLJiRDnKjPFc/f/F2fTJ/stlobXce0N5k1oM5"
    b"7j6VpHDtkuR0Muvwk4URsHHJCDNLbXEd8GiFq6IPm3MMBj6CmeVp1jbQ5g2o33B1YDsfpUEN6s9xtmidIxwcHt7V4d9Dy/aSWjNi"
    b"z1Sxs2eGW0Kx7cNNngH0FRXOq23liOC0Jhc8bh8w/wBo1m3MFk900izPHGoAWJvut/tVYaWSRSNLiMkgTaTKfl+i0m1YOe464upB"
    b"Ou1dp25BI6e9WtJtbOSdJdQuWnDNlwrcFPQe9Vbm3vXTyoZPPVEAkkI4Q/3TVX7Pptmsc8Ms4uY3AZv+WQHt71dNdzWEUtWjW1TV"
    b"bETtaJAlkhbbbwD7xXsT71DBYXeovHp4ugMtlFJzlvTHeqtxENUu/tZeNppHCrKDnavTNX9PuDoGpGZwokSTEErjPbqKr2fM7kzp"
    b"uT90jGl2sbuLu9SORSRg9j6e1Om0K3khaXTrpfPHJUnlfceopl21jJqBup9jxzE+ZyCdx71DLqNnZIscDEXScKhB5T+tZ8j5g5Wk"
    b"XLHTr6fCkbY15eQHHHfmmfY4WnkVZ5JFAJQdyfQ1HFrsksLEAwoDjaB+tZwubsMJrd8AvtU560+RsJXWps2/2XOy7keBl42ouT+J"
    b"p8U1tFMTaI0jc9ep96q3ZSCMzO+3Ayzk5qhb3j4L2NpOQ4y0rnAX3HtScZLU0SnHY3P7Ujiikt57UsJTls1KLu1e2EdvAqqnQYyS"
    b"aw5NSgFqwkuEdE+bzm4Lt6Cq0Gs3sb/bLd7ZYf4/M+8/+6Kpx6hKo4s6JNQmi0+aK2gA835XkH3gPQ+1bWi+ErbVNBc6fFGbp5DK"
    b"wY4LoB9xfSuMsNVF24jh3rBvLyE/rmm2/i59OmuLcs8kOQI9jYKj+8KqHvJoLvqadzJDZ7LNoXiMTbSzDn8atyyWEuqW6IoEKQl2"
    b"55LVnWGp+bdfaLqFruEevO7PSqOr6zFpjCWe2ZJXcowXkKOwNaUqTabBNmyNQt7eYoLKWdx+8UD7hH19aaNRupp0njsDDG/8Ock/"
    b"/WrEstZuLtAQW+zytsWEDDM3qfaqF1qmpQXb2IkZndyCAfuAdlp+xbWo9Zao7O616a0ItHWO2F0v+uH3to6iooNWtbqIEzsQnR+9"
    b"Yc2b6Cy066tPKuWUySXMx4hiHbHqaWz1Oztw7WSrNIW2pnhVHrWn1dpCcrPU6K4j1C3CyR3slwcZHOOD2Iqs+o383l2lxBIIC4L7"
    b"R2rNfVLqVTJHcJLJnBCHofpVd/Fsdk2y+jfKIQsYPO89CamnFJ6lKSWp1Wqy6XLAEiuPKKrtCnvj1rnF1PTIWKzyq21sbUO4k+lY"
    b"73Mt9bR2tzIHicbpXB+cnrwas2zwu0UGi6avmyNtYufuqOrEnvTdJSZlKaudIbyK5Yi2AE+35VA4Wo7dpNPiKzWs17I5zIAO571U"
    b"h1NLBs2dq1xckmLYBxn1J7CiGfX2uXW61GCExL5pEAzt/wBk+9ZOmlsUpxkrC/brYvi4iaCQnALDCge9W1ntwmbOKaVl4c4wD9Pa"
    b"oLOW/wBReW6m0vZMq4ha5XEJHdmpo07UZnLSXcUcjfwxtgH6e1JpdSfZdTY0xoGlL3EccYiXcVkHJpdQku3ukuIbpFGON5wPYAd6"
    b"4PUre9hdmmvJRKXx5rsQoHp9a07ayv72G2eXVBHHERKHkbJf2FN22RVr6HUXmqS2iRz3UwcgENhQMHtVG/8AEDx2kSySoJid7BE+"
    b"XZ6/WsLVrqe51SG2Mqi3UebMCfmwPSlnurXUrSX/AIR2Uv8AIVVp/lB9SfStFFWuzaFPq2T2PxGubm4lj8tI7TJTaDy4HrW1beI7"
    b"J4IJLmXybi4YiLA+UY6A15kf7P09FhiJluUyXJBwo9RW3pFzpitHa3ck8hZdxYr8wz3wegrpnTjyXiTJK9jtrXxHHYTS3OoWxvA4"
    b"Ma7B8qnsc96u300IsoYGgid5RvbB557CuMv/ABFpmnWZjk3w28CkKDzu+g9TXPp8QzqES2trYSW6d7iQ/OB6VwuLI5kkegXF3c2V"
    b"tG4UF2bG10HyDtiqNzrGstKHSwEnHPO0GuUj8WatNuSCwuZlj6XMpGxh7DrUkfiDWL/YJx5PlH5UHf3rNxZk6qN5JtcvLxBqMX7p"
    b"P4DyoHp71qXeqam1pFa6fLDGobMpAyxX+6PSucubnX5IhPb3BjBXblhxXK3ut+JdOmKCxuJcdDCuS5Pc+gqUmmJ1EloeiPrV+1vL"
    b"aTrC28/LGh+79ar22pwWzPcTryBjHYGuQ0qHxTdWcl01sI5mIBjzlyvtV/HiOSAb7QRCMgAkcvScG5XMZVm1qaUly0pZwrGIknOe"
    b"9QxGGRljMOLgEneP4E9TVWGTVWu/9JiWJMYKe/rWut7ZiGPT4bbDSNguByT7n0okkxLfUV7SK4WM22x4wcZEeM++amTT3STyYymx"
    b"+SxPQ1At9LETbxNtXn6UkWuQwP5Fzt+X7rKPvUJPqbJJo0L+aUWscTSxxyRjBkBwXrHn1ODy3AdjgZc9zS60NMuIGvPLklYfdIY7"
    b"UPris+z1LTlQefas+5eZugU1Sp3IbuaKXsMUkIkRh5qb1Ht6n0qe31K2niVJwJJVb5F27u/UntWdGXvVEdmyk9ct3HoDTm1C+jhA"
    b"tNNFqyOEcMOXPr9K0UbExSvqac63N6zXEuqSllGBGqfLn0JqneDWvljgmGAmRjgqferjXMyxCOe6gU4yWyAuapz3enS2ptUm+1yq"
    b"3mSypJtVf9ketapJIfoQ2dpcvaMxvhNErbmeQYbf6irNrpur6gHunSQr/Eqn5APUmkWawJb7LdMUlwrK/RR3xVm0dbWKSG21GYWz"
    b"8Mm/hvc0pONhu60EhinliMIO1F5bB+771Zjt9CtrCbU76+SRYiFjVhnfIeg296ks7E3ksdtbHazrzI5+XHv7UkVvpsEkgnEM7E7I"
    b"QRlWYdT7D3rmUkpXLurEEFxBdxMqzGaYDLJJ/CPb0qzZWdreBmjUwiEDcXHy/QVFdPZvOtkfIERAbgYdvxHak2uA7xKSTwMdNvuK"
    b"py5ib2dy0PNcyyS3KfZ87Y0jXgH0qKDToLmdYZkURuDu29TUVukMUfl27sW6nPT3q/Yyou5pFUBQSCv3jUa3sXDV3Yybw4JLpIgy"
    b"xpGn324Ax0NWDp3kRCWMoApALHq3vTLfWbPVUKCYqC21ll4OBVLUzqhlaWAoLeLp1LMPQVat1Lb7Et62sQTm9tbBr2JxtQM21VH1"
    b"qVFmi0yNo7Py7h5N00aNnA9jTLTWL5hxA7xDqCp25/xrbtjcWy/a5LZjE67QWXox9qSSsUtTNutMvr2MyTXSqQMJC7YIHqx71U0z"
    b"RFSQlr5YUJxvOcGte1tWubiRdTlMdvAhkJ757GsmW9cyJJbyoqdmI3A/WrjFSIklHcswWcaCaYSJLIQUQnoPeoHluYAI7XMoP3wD"
    b"39aeZr3UQ5hMMEUKebIqjGAO9SaVrENo5X7Ckr3K+WXdsCP/AGvrVqPYbl2M6aLV727Wy3qltKACufnz9aVreWzXLXrblfy1hYFs"
    b"++am1Se6DZWKQSE+VEcYLehFQWs2oxSG0uTHHNt3NI4yF/8Ar1Dg0Pl5dSyk0EijZCZpgeMDHTvmkuYhIqzzSMqMeSvPNVRpd1bB"
    b"rxr3cvJPljjB61FA86m5DyMIwm8A9/pTvqRKpbcekkFtcyPZMzpGPmLcnHeop0ikVZxEy4+ZfmycU3/TWtXFkTCH+cll5J96u2N/"
    b"YzQJJNbXDEHa6omdpHr6VTd9EY3T1KUtvc6hbBI7byJxIH3FuiD1qaX7UZ/s41OJ3SPcFKjBX3PrTtS0e9ljeXTDLIzcgRgsB9cV"
    b"W0aLW7MyWt7pVvKoG9/mww98/wBKPeW5PM27JEkxvrGy8+CS3xN2xls+h9Kgi0mQW63c9ybi4cEtHuCqD2AqeW40n7SsW2eNnPKN"
    b"yo+hqqNF87WfNWaV7bcONxrObkWkupZee6WGDNpulB2OUOSo9Aavx/Y1uGtHgmgwu4lmyS3rVea3tbR0ubEOGLkSfNwwB7D1plzq"
    b"2mJfRGHSruXzDteQPuLVKTN4lS21K7hlZLjc6ZKlH6uM9FNW7vUbu8WKCKPzBEduzGQie/vU1xcWIfZDA2RwHcfcPtULa3bW63Fj"
    b"N5UUu35IxwzH1PrV2bBuxBcTXCv51uWCKu0exp41aZ7S3tkzciHJk3PynsT3qGK+1KW2DxILlDxwnWmTSG6QWZtoodx3lU43EUlG"
    b"UXchz0sixa3upXMkj3Oy2iBxGyHAI9DUkOm6awlxH57E5B/55/Ud6uSxw2lmsE0CvJKmHbPEanuaytJ1vSNL1Cc3VjNcywjETI2F"
    b"x6n1qnBz1YJxT1NCbQ7w2rJp1hIXI4ITj61s/Bz4ieMvAGteIPDUDRjTr2COS+hnl27iMhQDj5s5PGBjA9a5bUfHHiO7lEVreiG2"
    b"H3UiXBHsT3rHj1i2N9NcJdBruX5J2c56jBz6VvR/dO5UmnojM+JHhufw14pm+JfgDxZY+HpJ5fNurYOdkuT02qeh5oP7Smi2NkJj"
    b"czXuq7fnjhysTMO/Paq1t4I0W38Uy6tpzo92cSqkyebCAPUFgGHJ4INZHir4OabrV9ca/dXsDX1wd0i28fkRrzwFReAPwr2aeKjO"
    b"PK2dVGVKn7zV2czr3xkvvHfie01nxZflrNJ0D20B+5CDyqA9yOKm03xNJoHxC1DVPg/q9xo/9qgmNJ1VxFF6HPANc3qvwf1FZ2a1"
    b"Dbc7gDKR+XFQab4U1bw9O84glkdlw0hO4kVUVDob4rNsRWSgnotraWF8Z+BfHy3Vzq6axbajJebpblzgMxP93sc/hWnoHwml0+zt"
    b"7zxTd3EWpPOjJHbjcEjyM59yPyqknjrWYpBClkwROmR/nmt7QfH95eXqwTRCMoASHiG0/maJTsrI4KmIq1Pik2ev6de6Ra240uwu"
    b"XeMZKO67T2wCfWnyanLcSXm5mjkZR5bsNo3CuIeaG5iPkxSQ7jlmwQc9yKdcTpPY/NdStHC2PNZuc+g9a4ZRk3cqMrHSpc67MInv"
    b"7lFSLOwq3U9uPf1rVgcSKTLG8agbnXOR9fxrjIBceWt1qFz5kQ4WHPz+xNUbq9vbSB73y7iW1D4RVJBZu4qlBsrmd7nc6pPHdB5b"
    b"a1JiH3VQ7ccVSS9lvAtvPIrgDaonU7o/oR3rlZL7xLZW0d/b2DC2mG5YWPzDPtW7omv6tp2nTT6okNta3K5zKoJ+oNNwaKjU1Ll1"
    b"Y+Iba3eSyuYYoo1LB2OWk/2c9hVLQ5PEsiSRSSHz3G790+Ux2OTWjb+IbW5tHeAST20YxI4X7h9h3q1qHiax0fTbfcQguyFS3SP9"
    b"4/uRTaa2K8yG2tdYs5lfU9SnR5CFJfDGX24p+pXOsrqX9mw2EfkgfPcE8Y9qvabrBgMrNYzyXCJ5vK5CLjoT2qC71O8njjuxYukc"
    b"3zZNUldajcrCDRLeQCa1wsicu+ec1HDqU+n3XkI0zc4fABwPxpunpLe3clxDJ5dxu2xg9CPpVm5WSW7YR2ircKp3j+tOKDnciS51"
    b"nS1uhp0kDTJKuWkzt2mppok1KKEw6i4igOfkP3x6VTntLK7tE+0pJM2OfLG0g/4VFBa3sepB0XbZxALwcDGOlVdF3djpIY7S0gkl"
    b"g2zZA2x55B71R1CzC6rvi1mW3iCiQoTnPt9KptC0U/nR5WNj8gz1p2rade3E0Ah4V1+ZmOCD6fShSSYnex4T8ZLm6sPEs9srkw3e"
    b"Jo33cEetedtqxRPJkuWGeoB4r3H4ufDjxL4m0y3udCsPPu7MMPKQjMin0968qj+BvxMa2ilbwbfCRid28gED1xXvYbFQULNnkYih"
    b"KUrowra6iaUeXKSO1b1sJbmSOKOQiSd1jT1JJxXRaF+zd44nKzatqVjpMWcL5xy7+wHrXr/gr4ZeAPhxNba3qsV34g1a2bzI2/5Y"
    b"ow6ZH1rWpjqaVjOlgak2e3aJ4it7bxz8OvBvkRyW/h7SZZtVRlDIokjUBT+RNc7r2rafqesaknh19lmLmWK2lJyFAJ6HvXMQzXWp"
    b"Xepa0jyWlzqgxK65BCjoo9ua5ufR9T0rS47O0uTNHAxJ+bBYk5ya8apVVWVz0qdGVBWOzVtSjtyk03mtaqZkLnjjrVC28SalrEQu"
    b"9PZIIp8jdj7xHWqlnqusRRWdw2lidHUxNACTweMn8qnTxJLZySWsugJapbgMLeNc5B/u1zuKOhSb3LEF632e4NzZNLJGMGTuR3xS"
    b"WA0uK2VLcQlMkgSLkjPaobK7mlupDACUB2uO4z2x+NV9T07TUu2DvcxkjJWNcgURuS3dmhfYsbhLa6UmRkyMDPlg9iarSSol1Hpt"
    b"kjPPN8w8w4DD/ZqvqkPiCa8mu4MFOu49/eql7pt6lk2o3MhnuflWDYcFWPpXz6XMcXXVGrHptxciSSBy8ecFmH3G7j2q7ZaTKlsZ"
    b"YbkStbnzJR/EAPQVi6Rc3Mdk1vJdvvJJd8859/etTw2ltFdrBfaw8RnyiTp156jHpTg1ewRpRbuWLbVo5IruS0jDw3IzOwPyrnjd"
    b"UNtaiKUWr3STxOvPHykH+tMmvdN0qd9A08xtHG7IzqcbxnqfXNNIghnETuCrnJI7Vq0oo6H/ACotrZ2GmJLcAlDgCFD/ABUutfv5"
    b"IDLcxJbcMu5dzg+1UL2O8vF+z6rIILVuLUtwzY7g96iup4rSNbYTm/j8vbv24I+lNWSKTcdGVHs7X7W/2ONjK4yJC3A98Vo2R1OB"
    b"GN5HGXb/AFLsATjvVCK9kt03R2rgMMHjJHtT7fVZL1xHcpLHGrDe7cYHfFLkS1Qcr3RahmaKcwz8SSZIQp19/YVcxIEilSCH7Mny"
    b"gA5bee49hSu6vaTtEqy+Z0lb75A6D2rMHm28Ulw7llf7gH8IHWs+Zt3Q5S0SLnlfZ123Eb3W1923OMnNZWqXV9fXLC52qg+7FEOA"
    b"PTiob7Ub6RBdJc+XGV4Vjjj1NJHG0pjuoLhdygZw3WnOV1Y5qtWS0K7X9rHAVS284g4MJ/nVBr+0guY72ykuIps4NsOUK+2e9dmI"
    b"fCttLa3t2ztclgksaDg5/nTfEum6VpGrfa30O4drRQyhR8sgYZFNJWuc8ZTlK5XtLp7l0twotrWXDSrt+Y8d6qmOy0+W6a+iK9VU"
    b"gZBX0q1bLc6nF/aEUbWinOICOfpVyHTNQmsJXmswEi+dQ5B3msk7HWpSkij4ev7izuBOts72pQmOH096k+z2V3pdzLFeB0eXfOjj"
    b"OSe4PYiobbRzHqbXK3jxrsygU8Bz/StBRpltbLpz3UKIuWBOCXf3/Gt41eVWNouKWow2GnaIF+1zmNWUH5jjaD0596pXbaWJ21GS"
    b"5CNn9255CY6fWtJtMsNaha61SR2uLP8AeBs5jIHQY9abZ6Xp2oSxv8ohlY5eRcDP0rT2qUS4zSME6pYXLPbfaZ9Ud+ZJCCu4/wBB"
    b"VOaYWkDq8KxuwOyNeoPrXQi5060M1pLEisrkII0AMlRw2mkXStBI7GWZt4Xqdw6D6VMa7Zz1ZJvQ5vS55bUs0cctsxTDFhzn1FOf"
    b"Z9okuJg8qsuNzfeLV2RgsNRlKJC+0LiSYjKg+grJFtJDC0dqsTYkOXb09qnmu9TBwe5ltbXMUEflq3IycDp7U1HkUhTM0ZJ6ZxWu"
    b"9pqUgWIxOiZ+bHUitU+FpI/LuNJmtvKK8iY7mU+/pWcm+hi4tvQxNMu5oEklkk2iHlmzwM+vrVuy12cTNLG0cEKNu37MmT1+tP8A"
    b"+ESlZzDc3cUkkhJ2q3X8KmttFgjZ4HxiIhSSeAai8hJOLM7XvEXibULby7G9XYx+dWwBt7cVf0cT3EkFrLOHvFTch6KT6n2qyfDV"
    b"pe3UEcDx71+6FbhvrUyaFqFs5ljiLqMr8o6VTnbRo6ISm9zH8RWl9fQvos7I8iSb2kHylfp6iovtNjpmlwGUmVtpE65y2R0wO2a6"
    b"LUIr67sLe3kgVponJaTGHYdlJ7iqF3o9swTy4CZW5dSMlj/So9qo9Cm5bnI202q6vFJLpyI8lmGeV2/gU9AfWs1ob82/kK06buWM"
    b"Q7+1dlDp0lizqnlxrKfmij5JP+1V+20OGe3km+0jCLkLH2PcUlWkyZ1JT0Rx/h6HUNNBkTTS9xneZbsbi4H8XtWnMl68z3i5kll+"
    b"Z5WGCfYDsK2FhDR+XJKREOSSeW9qqI9xfia4+WFbb7yNwcDoMVcsTOSUUhOTirFFLGS7K/aV3XPQZGUT3qzpmi6ZYyyfaIXkZuvG"
    b"fmqdPFEViB9k0QBGB8yaV/v+uB2qG08R211bSIkgjiLEucfN9BTk5szU1LQuTwafHIjSeWXX5gE+6B6GntEscIuhPBAJTlItoLFf"
    b"6VkP4iiluhBYQRLtGHLjIjHqfU021Vjdxx3knnMWyWX0olF8ouaHU2Xurd7eSV5MmFPlT+8apw3czxC4E+2B/lBTqx749qfP/Zl0"
    b"/wBlhIT1YHB+lWprfR7SNFW5DyBOg6R+1K3LuRbnM+O7e3ufMtw4cjHB6irNxLPPIjRXDKXGGUH7p9RSSmO2thIrgluN68jHpUP9"
    b"otaowaIxwHkyMvNV7rWhtCnFLUpOjW90YjPJI+NxParV7qq6VaidQpYgKBjJDHvVafUTdXKJaWzyxSH5Tt2lvcGjyDcB7S8Q+YxP"
    b"lKPvHHamoq4ra6CwX7kF2ZMkEtvOAfWnC+t38ueSONo3fam0cj61Tk8tSoks/MRCB5bDqa1xbC9j+0LElvgY+UYUewocbkyUk7EV"
    b"zc2D3i6c97LCmd0jBRsVf6mm3NlZXskZgjZLJDyd2WJ9SB0zWhLpii38ySON5FHVOpFOubddKENxb6eVldCgdTlXU+o9alTurGko"
    b"pasqQaRfXAjjAEaryqx8Hb2JNWtW0l9H09JJJ3a5mfJYtuVU9M+tVL23uvKS8a/ZIzwY1ODj3rb0TxJBp9jP4fm0+LULe4/eQiXn"
    b"yn/vA/0qOZ3sRddDj7jSYPENudPtNY8mS2kEysBkEeh9qsajY2EkMFrNbLLPGR++gyiqPXA6mrtzDosV79oMIjbOHI+VT+VSm8t2"
    b"IaJEEKnJOPyq+dW1D2vJoh0enQR6baxWwUOh3yrKfmI/xpIEjR9+1ZIySfLJ25/Gmx3K3bmSJXIHQkdaY91EYWaSRmDHb+6hMjJ9"
    b"QKycnJ6Bzc7NOa5uBaNEsWwMP4WzgfWsqNbiOWPZ97oN3SpzJDHLDa6dc3FyHG5lkiKtu9MVfs9AvLwT30QO8DDI54BHQgegqlDm"
    b"QpQk2QLEjhnYgyoCfqaSWXU7xIzp8jQSDmVlGQB6VSnsvEQcrDZxtKeCoO3cK3tEttQtLeX+1rJbYhd3kxvu3fjVRSTLV9mV4762"
    b"uIiI5PNkRsMcYJPcVotBbLdRf6THCzLgoT0Wsz7Xe/aZTp+nQW8LAgGVck+tJf61b6daxz3WnvK6LtUJFlj9fak11LhLXU6Gy8GT"
    b"6kGkjW2AHPmLIBke3qaijto7HfDBcs10ThC4yqr3rkbTxLdyzQX1j4ev4JAcYkYjC9yF/rW2tzq19erCLZt0qeYE25ZV7k0+XqjW"
    b"66FqKO50+Eqt0DtbfjtmrGn+KdVYvHd6naeS5wiPH87N7Vl66uq2dstzawoIZBhJGbJY98CmRMuoabJci8tftGnIr/Z2XDnPUqe5"
    b"9qIp7Gam4s3by/tryKeeLKCRAh3AqA3c4PasG3vodJult3smdhzhFzuJ7j1qA6k80kqNdtKCu1geQKfYtD86Q6lIBEp8uRsDYO4B"
    b"PeqcWgcnUZqzSXNzbvNLpLMrk7nXA/Cse9EkckcNnZTSjbvaQDIA9D71LZ39pc2LwSy3bJETsIPyhvc96htdLudXnWIa3PaRg5EK"
    b"Ag/Vvam0tLGUrp2JrsXjwRy/bXUIAQDyVHpU01zfGGK18iN5HIIbqee7egq34m8MTaNbW88Eiy28wCyylujd8Ci71bQ7jS5IbPRb"
    b"uHVZin2i9X/VCJeij696ag3uU5SWjK32+/093twsDrypkQ7lz9KoJd3eoXMbm8ijmjYrkLiJ19/Sr2sxeHFnt9Q0mcmH5VLhzsLY"
    b"+YEU2KS0vLZ7a3SMxSsd4AHzU7WE4uWlzPuRcTz+dbX6zWwbYwi6K/8AhUl/c3ttELeG2ITgvIDgSH+7Wrbadpmmw/vIkjBIdVQ9"
    b"x0zVS7aC6nkku7eeaNuynB/AVD30KVJFa01m8jjey0rXpIy6/vUt2K49iaihmv8AT45J0VpZWIC7wTuPue9aGp35tbeCPS/D/wBl"
    b"SEBjK4BBPq2KnTUL11ikYI8cnJ+X5c+tTKbloVCPKypfC7nRZfIDyZAY7eCx7LTYrqWxU+ZaSxPnahfjc3tV2K/ljjzDIrRxsWCn"
    b"nbnrj3qx9phvglxGvnRrwPOHf8aE9LMt01JmK959mVZ51+WI5wOevWtjT7pZLRvtWkiAFsW7k5Vs9yO1TX9u32FrgQxMFHyJHg8/"
    b"QVhCS8lSW2uYpI7kxiRd+VVV9D71PSyL5OU0ks447hmuYVkGCxXdj9aytTtdAs9sjeF7u/uF+fz43yYwemaWxsrmNkP7wyk4YM2Q"
    b"a1bq1MN4JbqXdEoA+RvmJ9/aqilYcYxZnaRreotp/knRWsLdCQI3H7wD1H1rTFjYoDcXFsjyBQybmx+NVrjUJHDRQPuTosjD58+9"
    b"JBDp1snmatqUs9xNwi4wqitOeKVhyiraFacPc2EsLIcytzIX6ewrNt7B4VmVpjIACcuMZ9h61tQpp6OX85TIchRngj/Gs/VpYrzy"
    b"rfypYBCw8sqCdzdh9KqMtNDmavLUdd+H9Vt0tZZltCskW+N4OfL9396NV0201KeKBNJsYcRBbma3XAdR1Y+5qtJpes214/8ApzOE"
    b"IZgT0Pt7VpwQO9lPDNNh5yNzJ1FVzpnVFKxVttE0mSdEWIwwAABjwePetM6XZPcPPDNEU8vYwJ6gd6beyw3NmllPuKWwVBIqY3VV"
    b"afTYIjp7WcsaZ+Yk5YnsaIq70NFYe3hnRdWQBbtnmj5QqcAfWqa/D7SL++PnXCRxDOVWTlsdiKsRvBZaVLJp6NIryCIhR8zHPIzQ"
    b"kkeoK1tYaZ5bIwnmZ3wUI9D3+laqTXUTitzgtd8B6fcPPBJAkKmTHmqO3b6GpLH4XeGn0/y7a5aadAWAc4GcfzFegXKtqIdZbAp5"
    b"hBZQPvY71DpKwWd0mIk2yNtUuucMO+K1jWktDJQV9DirTw/fz2QvrouIYmEQJGC3b+laUXhGLUGEk1lcm2gU7cjCFj3+tdy/h25u"
    b"gb2PUCybzu5BUn0C9qhlspksE09L+aW384+dH90gn09qtzudMaUWjiJNJs49WXT5rNnAUMJVOBx0BNbN4s80INzcI6QRnYqQjhvU"
    b"DucVqy6TaWjGW2uTJt4CFs4qaGCztrRVlcG5lcEKf4RVKYOKsct4fv8AVda1DbNAoSOJkie6jCsfQAdqc2hrHpk91JbRyzq+Whfn"
    b"yznsOmK6eRoZ7ol1t1e2Yb3PGF9jT7u0iaSZ9MmDyTptRTzhT1z61pzpkcmhjWMh0m2t9ShaOcAEsnkAFT2GO4qCe3sL/VA98tqs"
    b"u3zfPcZKZ7L6Ul1Dqe2NTc5m+ZYewZR1x60TwzyabH9vs9jElQVX5ivtWkZJ6MXIyeS/mUwWOnIGTcEuAo/157EmoYdCuLK/llvL"
    b"zzBOflt3kyIx7DtUL2V/BaxNYRMywuFAB5I9zUepeGNTv5v7VudXA8pg0sSH5gPTNDt0GmuptpomnR2vkC8K3AcuJwME+1MMWl6b"
    b"LE+oXjRmcEFwNzZpvh6WCC9lt9UdTFMN0GDu2DsCexqy62vkhzNCLpJSEEpzhfXFZ8zTLTSZNbDSoLgf6RKfMGNzJ8uDUF3a6com"
    b"Ml3HHCzbUY87j9O1UWn1O3hluZRHIYySdnKY/vCpLWK41BYpBp4hhnG4O4yR/tEelO/cJTRZgmsYbKKK4QSGFspNjgD+tTy6/wCH"
    b"r2Ka3vGlyqg+aI9vH+ye9UY47y3iktLqaOSFm4uduY0Hr9Krzm8Kvo8U1tdQiMyW7qMq/sD2NTo2Zym1sdJZa5p1zFFDFEARgRY6"
    b"n0yfWtY6h5DCG93JJjgMck1x2mx28TrEym3aSPdGuMlz3XHUGtSGzudVlWGKUq8fG5+Sv1q1dbDjJdSzH9g17zLS/t8KmXVgc89i"
    b"Ki07TZoZ1GoXP7hW+Q7fvL6Gp4tGntJls2jA8uNpS6nlquTaesqJcs80luqAyEHJXPHFOyvdmiloZ+pnzdcjt4I41gjG87Bww7Ua"
    b"haaXPaNFBGDcLIJVcHj3Qitux0a3vXuLG2UyJEm/zifmz6ZqvYWWmSvLGWNvcfMy7vuykdRn1o9DOepkzWltZ3lqmkfIzJh0Jyu7"
    b"HJ+lXE0P7dZpfBQk6Bnkc/dbH9003Tlsm1K3ktYWVHJQbzkdO1bFoYbzQPsbx4gimk3KvBXB5xRz23Go3OLtbiG1upL63t5oZZiA"
    b"7kfL6Zq01pcl2LRhsnO4H73vWzqWmW7x/bl3rZRKgfnneTxmobu9tdOmNobcOUAyScEUc+ugOBz8KwMxS4WSVsbEIfAz7j8qpQQr"
    b"YT3EV7GZpd/yKT8qfSoLa4lkAkdssIyM+uBxWzocC6nC91eMzy7PvV83bSx5ftnLQxJotNhkEmyd7h2ySD+7UHrx61NNYNcyJcpa"
    b"ywxQ8oSMKfp61egtILeaRkTPlHKhuRz61dZ3ntJZZZGYx42DPC89hWiVkZuo07mdCILS1Nzf2EDSMcRmRckUyWznlVVacJDKcgAf"
    b"MR9a0vLS5iRJlDAjPNT29lbrZOmzPJ5J5quZmiqytcw47TUEY2/lS3iRcoJfm2L6rU8GmXd3NHCtqJZpFJKp0VR0roNNmeKzOoJg"
    b"SorwD0KnjkVj2MTiKS5S4mR2Plna2Pl9KWpXtnJ6mVq2k39uqy3MDQxIeUjbdtNRWGnvMjTWSyyKw2l27VtyA6YHubZmJVfuudyn"
    b"8DUWmSSNqKypI0YuVzJGnCZ9QO1O7eiN4ty2ZCmlQxkIY7nKjO9T8lbFvbWrKFaIu7jBU9MVVvg0OrnSY5HFusfmYzznr1pI76e2"
    b"s5ZY9pcDALDOKm/Qhtt6dB17o2lMm+6ZXHRQR8oP92oo7fSY4cRWoiEnyOVHTFc9pOv6hqt81teskke4rt24/H61pRs8dxNbLIxj"
    b"JIIJznHrVWVgupas27FptxjfR4JIlOEuD1H1qwZ5buSSSW3kmZBt2MfvViWuq3v2dE83j6Vjat4h1Q7nE+3YdoC8DFCpt9QT5Tq4"
    b"H1e1ma5t4rR/SOcHKD2x1NV7ebWb+dnM6LA2RIsg2uPcVyz+K9YuysEkyKoX+FcH86gGo39w6rJdyYdgDg44qlBCnWa2O/gjs44k"
    b"S7eNGQ7g2fvViz6T4et7lrpJnmZpTOWVchW9PpWDpmoXOra5cWN2QYYlKKq8cf41qWNmlpPO8cspCDCozZUfhVcqM41HNmzDb3Ex"
    b"WG2uYolkXzXPck9B9auWumR2uY5yX3KTyeN3qKwtNBVfvsdzZOTWnPPLMgLueMAYo0NVJ3sQvo9olvMVQPMxGxnP3fXmqsFkIFnm"
    b"iktoJTxl2/8AQafezymQ2xb93sB2+9EkcJsQpgjJjO5XIy2axctdCOVuWpJa2NssQDSzJEoz+7+8xPWqupW2naZPa2q3gMcjb2Kg"
    b"sVPofepU1K6aUW4ZUXZ1UYNaEGm2scUdwFLP5mMsc/jTU+5pfm0MfXNUv7B0Sw06ed3+6VPJ/D1qvaG/jnSPVWubJwhM1pCuWdj0"
    b"LGukigW21pJkZiyHeu45wahbUr6/1KU3U5fy+RwATnsTjmqi1fQIwSMGa11ZP9P0C3nlued7y+npSiPxDLarPqlwlqZcqyoOVHfd"
    b"XSyp/wASi6kR3QocjacUttp1vNpqX82+SRxyGOVPHpQ6nYPZpswtA05dIBuRqEuA+5Fz0HoD71d/tnVr64urc3sduLg7gFBAjA96"
    b"ZpVhHPbztLLKcu2Pm+79KqyjP+hZ/dRqze5Pue9QneQneFjf0y0tr3TY7iW+cyRSFV2v9/6iuhtILbVo79Dq0WmrYwiVEKg+e39w"
    b"n3rzezBtLW5uYXcMo4GeBnvimancyx28cm4sWwSGJIJpwfvWKVXTU176ApdPcWemMl042sofIA9aS3mis9NMcKm3V8vcXDHqf7qi"
    b"sWx1W9jBcTFmA4LckUllrt7dXmy4WKQFWPKdD7UPRkKpZl5Lq11GWFreAQqBwJMj8frVK6vITdXEctwuwAmRuinFTSwLKDIzPmQ7"
    b"Wwe1OOkWM8fkSxbkRcgZ6/WlHRmc/eM17qx1DTvJTEYn+TcR/qh6/jVEaEbaFrlLkuJH2Isa9R/eI7VqXWn2q2zzLGAytjA6U/w4"
    b"CL2K3LMyTA7gea1lK+hCXvWKqaJZyxQLZlQSf3pc4LH1FXX02e0WQRsInIwpLAN9QD1r1n4b/Crwf4o1e9s9WtZ3igiMqBZiMNjO"
    b"a80Ou3MF/qHhme2tby1RpFikuIt0sQH91xjHSmoabms6MXG5zcOi6r54jiuVmJOWdvlPuau3dtcmNljhQxIdud3zufU060jNxGQ8"
    b"sg2jIKtg8VevlW3trRo1GZvvk96ykzP2dtEZml20ilvMWWJVztj681dntrolZoZ5Z42HSXkZo8S31zo+mQzWMpRpOpIzSwXc4itn"
    b"8w5mT5/Q1XQVr7jrCbVRMIcRsmPl+QbU/Gm3tnq/9sQ6lBaIu1CoO8Hju3tVjSbqY6VdIWGDKV6dAPStbTxE9nZSCCNGkkIcqD8w"
    b"96zleL0OmC5VcjhtEuVeZbdC5U/f6HHf61Dp7XUtvl1WKEOWKEZ2gdzU0t/cR3LWilfL3HjHvSX8a2Fldw2+QsoG7Jyau7cRyld3"
    b"CXMW6ZJRIsjdugz6VBPqUlvN5F+qv5X3I4xgsDU0MKXGnl2G0qAq7eMcVbsrS21Swk+2wK7W4YRv0YY96xiuoSjzbnNXmpXE1yvn"
    b"aOz2vH32249jUk+s6edkgtzbSJ8saAZj/Orr6NZpLBnzHyw3B3JDfWumk8P6Ssb2ZtFaIIGUNztz6VcTKVNHNPf6ZfpmTTkkTAUx"
    b"rzgj+KsSUCOcDTYpZoh820KeD6EV2Wn2sCajEY4lTyyUG0YyPQ+tPlnaC9byY403gqwCAZFNu7J9kpK5naNJPcjzrq2ii3KUO8Y4"
    b"9qsQ2z2DyiCL7OrdSgzvolzbw+fEcNuA55FVzLI+tXlmZG8sJHIBnoxNJS1NKcVFWRNaRThJIldsztlzj58egPatuG+bTDEYPKm2"
    b"jb5knJX2A71na3EdM1NLe1lkCNGGOSDk1lTzyDyFBwCzVUXZ6FOSWpu3TPe3XkO4F1NJ5krkYUJ14x/Klk1W5mv5IJ9LVlUABkOM"
    b"4747VhS6jdWDotuwzGQwZhk5pLfUbqeea6d/nkbLY4FRe7G6itextX8lmU8tcGRuCmfu1Vv3nsGiht1kvQ6/vBGAFVR6k9qwLpnj"
    b"mMiud3Jzmny3MsVn9oB3NsJ+YnFOMeYzc1vY6C1aK7mVZl8stGXUD+PHRRTra7Vbf7LdGbJf97JDkNjshPYVx+la1fXdjNfzOpmh"
    b"yiEDG0D0rpJb2eazs7vISSRPn2DAb3NapNGtOSZPqtp50Yiidt5YFAW4HpTVujYwtbxw2+6T5ZhGoOR3IasXUdWvHlETsrA8ZI5x"
    b"S6KWlnw7sQfempWTFUWpMbGKGdhavsB+eJmGN5/u/WrOmwJeXaX/AIhsCkFuM20A481u5celTXcMZGGXcIzvXdzgitDXFAsrC/HE"
    b"06Hee3HTAq1O+oo6bGbd297qrmHTLeGzi3hxHtwoxVtPDmp2upvrUd7G2Ieh6CQdAR6VnX1zOlnG6SsrOfmI71BPcXFhC11BPJuQ"
    b"LhWbK5PfHrUOVmJK7Ozt9bZ7BrnxZpUsbyOGCx/6tvw9DUd1PdPv8m1tIbaYEbNoz5R7D3rn5tYvotPEZl8wLggvyeaZYahc3FsZ"
    b"ZH+bBFW5aaFWu9SN1to7B82aJDG+0LjlxnqBV6WHwZPpWnWlrbzR6ilw8lw8bfJKMfJ9MHrT7e2huNO+2zJvlxgE9hVaGNEhEioA"
    b"4YndjmovcnlS1RHMstxNFbzX0V0sz+S4hXHl/WtCHQdKt7aWyGsyrjI+dwHU+xrDY+TbXjRAK0mWYgc59ay7vmPLkudm7LEkk4pL"
    b"RmiimjrbyCO3it0i8kRkiPzJJc7/AKjuaWdrcRJukk2ou9di8Ej1HYVzNqgntIJHZgXI6Hpz2rUtw214hK4CsVznkj3qN2OK1L9t"
    b"FNdO8uow2ybFEjGEYG3tmm6+loluPs0reVOoxGD8xPoPappkFvZzxxscGM5zz2rk7e3W/itLO6eRkknCMd2GK56ZrW1zR9jaM8el"
    b"lJI7GcuqAnyWzj29zUTXmpXXmNY6dPdNNyRMfmz7n2ro18NaUmoPawxyRxwD5ArnjA/WuL1nWtUjsJLy2vHt5Gn+zjysABM4496l"
    b"x5RvVakMmnXkX+suLlZC3zIDlR7A0li13BPMJgfIVdyNu3Z9vrV6GadYUtBM+x1GSTlue+fWrMEcdvdGBVDIqAhW559alvU5paK6"
    b"M+PXLRpbeO2ikmN1woxgqferiz6hPDIyWvmiCQAqVyCPXNaCQW0s0im2iHlIJEKjBDetFtPLHC0IbKSSfMD3yaORWuTCTbsU5Fmd"
    b"ZjJYqqwkBTFyWJ9BRbNNBbN5jvGZBti3c4b1NWNTRdEvvO07Me9ANpOVGepAPeqljNJJkyHcUlKrnsD1FOPumi1eo+axjupRdXF1"
    b"NazJjiP5km9z6UmnWniNb77TaC2Ea/NKsrj5oh1wPWnS3E1tJNLC+Dg+4rn4ta1C1lcpPu85QxDDOPpWyZs3Y7G4b7HcLf2Wo+b5"
    b"/wBy2nX5Fz1A/pVWZrmBVuGtmWQuMgjdkelY914hv4HhtQkDrIQCXjyw+hrp5bGOWG2jeSXBHmEh+Sf8KqDsxxKOoC1cmSVvsUYO"
    b"Sv8ADmpfPg0vddWd5bnKBUWT7mPU+tE0MN8YEuYlZS+CuODj1rH8QW8Vq6hF3KSWCtyFI9BTbd7kq9zUi1G8hgj1CFoLieN958s5"
    b"XHf/APVVY6jBOEngsZiN5LYHzEn09K5ubXdR0uySe0lUM3XKjH5V3vh5t0s8oRVEtmJXQD5S2M5xWsOZo0ijIu9CvtbgNxpyS2M0"
    b"JwIlmx5nuam0fSpJrSa1ur25+0QECTnI57Ka37W3h1VYruZPKeQAN5JKj8q0tR0Kx0vSYtRtPNEz3CxHLZBH09ad5G3Loc1Hotrp"
    b"sUs4jeUW/LjJP+etUdSni1Mfalt3SGJCo4+81dlb4h+VVXDfeyM5qlqFvFLeJHtCK0qKQowMVotVqS9DiLaG9vHWNbQkKBuhJwT7"
    b"HNazx3GlTb1t1jlWPaE649qVneP4kbVYhLjCunY7RxWzcT/6Feag8MbzxuQrMM4xRGNhbmekdprc1rPcTww+UhUj7u1vXFD6Pd3N"
    b"/Eq6mLuyjG1ZFGNp78VnJePqd8DdRxEycMQuDWl/Ytra2d5eQy3Anij2o/mHK57+maG3cqOqKdzHPpt7NFFJutncR4Bzualu0dAt"
    b"wNPmW6jQrb+UN2/PUSL3qNdFtbPTluUmuHldtzNJJuJPrUdl51ndRX8N1P5rFlO58jFXG6JsipY2dlpFwv8Aa1tPavfZYhjkwt9P"
    b"Sq9zpkrSyyz5WWNtkbHo8Z/iq7ewfa8NdzSTNE7bWc5PXpTpbqaS6iMxEg4TDDjb6VXNd2G7GUIDoWk3E8185slIUTICQ5PY1q6D"
    b"m9snltZnLuoOSc5j/u47GtCYQzWN5ZyWsJgePDR7flPv9aYmmWejaXPLp0XlPJEASCfzFU7MmUUTw2UT6dP5NxGzBtot+igd92az"
    b"4kWxvPtOlRCS0SFiRt+6/cVLbblyoZsOgDc9city2kME0cMaqEMOwjHUGpBQTRjWepBQYjp0auYfOjumPzOD/CPQ1Y06SX7SZbe4"
    b"mUhCyRSdPM9yOtN8RWsVs8cMW4KgDKM9K0fD1jFHDES8khnlYuXbJx6fSqXctR7Eb37PJDHaxulyTiXcc7geo9hV6FmtLaGxaUb3"
    b"JSQ54wela+jWdr/akkT26OCpGWHI/GoJNPtpZ7q1cEoAcHPI/GolJ3sWo6D7O0srTTXk+2NEx+Yoh6kd8+lZtx9tuQyIilbdhcqo"
    b"HOD1IPpUOkr+9ljYllRygDcjAq7cSMNKjvlO2WaXyWI4BTOMVcZMymjH0LTzZXF9em6lnhugJLeF1yLZ88lT6VpTqiwrdOfLQThm"
    b"2Hh/WotTLW9jIYHKeW21QvQD0rL1y4m/smE7z+8lVWpvUUdi7q99eeS+mW1uHjvNpD9gQchvwrk/EmqDWNYmuUtymzbE23+IqAC3"
    b"41oardXFrb2awysAVKnntWSuuXEWYxbWzYPVo8k/Xmq5bl3P/9k="
)
# Manually selected example boxes in crop coordinates (not YOLO measurements).
_STUDIO_PREVIEW_PLAYERS = (
    ((70, 114, 248, 484), 13, (72, 179, 68), 'Team A'),
    ((704, 91, 948, 592), 19, (245, 245, 245), 'Team B'),
)


def studio_preview_source():
    data = np.frombuffer(base64.b64decode(_STUDIO_PREVIEW_JPEG), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError('Не удалось загрузить встроенный пример разметки.')
    return image


def render_studio_preview(source, width, view):
    """Downsample the HD photo first, then draw at the actual display resolution.

    This keeps one-pixel borders crisp and avoids magnifying rasterized labels.
    The same draw_player routine is used for preview and video output.
    """
    h, w = source.shape[:2]
    width = max(1, int(width))
    height = max(1, round(h * width / w))
    rgb = Image.fromarray(cv2.cvtColor(source, cv2.COLOR_BGR2RGB))
    rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
    frame = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    sx, sy = width / w, height / h
    for rect, pid, color, team in _STUDIO_PREVIEW_PLAYERS:
        left, top, right, bottom = rect
        box = (round(left*sx), round(top*sy), round(right*sx), round(bottom*sy))
        draw_player(frame, box, pid, color, team, view)
    return frame


def history_path():
    base = Path(os.environ.get('LOCALAPPDATA') or Path.home() / '.local' / 'share')
    return base / 'FootballAIStudio' / 'history.json'


def load_history():
    try:
        data = json.loads(history_path().read_text(encoding='utf-8'))
        return [r for r in data if isinstance(r,dict) and isinstance(r.get('output'),str)] if isinstance(data,list) else []
    except (OSError,ValueError):
        return []


def persist_history(items):
    path = history_path()
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(items[:200],ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(path)


def timecode(seconds):
    seconds = max(0,int(seconds))
    return f'{seconds//3600:d}:{seconds//60%60:02d}:{seconds%60:02d}' if seconds>=3600 else f'{seconds//60:02d}:{seconds%60:02d}'


class StudioScale(tk.Canvas):
    """One visible thumb, independent of OS/theme; keyboard and mouse input."""
    def __init__(self,parent,variable,lo,hi,step=1,height=34,on_start=None,on_end=None):
        super().__init__(parent,bg=PANEL,height=height,highlightthickness=0,
                         bd=0,takefocus=1,cursor='hand2')
        self.var=variable; self.lo=lo; self.hi=hi; self.step=step
        self.enabled=True; self.drag=False; self.on_start=on_start; self.on_end=on_end
        self.trace=variable.trace_add('write',self.paint)
        self.bind('<Configure>',self.paint); self.bind('<FocusIn>',self.paint)
        self.bind('<FocusOut>',self.paint)
        self.bind('<ButtonPress-1>',self.press); self.bind('<B1-Motion>',self.move)
        self.bind('<ButtonRelease-1>',self.release)
        for key,d in [('Left',-1),('Down',-1),('Right',1),('Up',1)]:
            self.bind('<'+key+'>',lambda e,d=d:self.key(d))
        self.bind('<Home>',lambda e:self.key(0,self.lo)); self.bind('<End>',lambda e:self.key(0,self.hi))
        self.bind('<Destroy>',self.cleanup,add='+')

    def cleanup(self,event):
        if event.widget is self:
            try:self.var.trace_remove('write',self.trace)
            except tk.TclError:pass

    def configure(self,cnf=None,**kw):
        if isinstance(cnf,dict):kw={**cnf,**kw};cnf=None
        if 'to' in kw:self.hi=float(kw.pop('to'))
        if 'state' in kw:
            self.enabled=kw.pop('state')!='disabled'
            if not self.enabled:self.drag=False
            kw['cursor']='hand2' if self.enabled else 'arrow'
        result=super().configure(cnf,**kw)
        if hasattr(self,'var'):self.paint()
        return result
    config=configure

    def paint(self,*_):
        if not self.winfo_exists():return
        self.delete('all')
        w,h=self.winfo_width(),self.winfo_height()
        if w<24 or h<12:return
        left,right=12,w-12;y=h/2
        frac=max(0,min(1,(self.var.get()-self.lo)/max(1e-9,self.hi-self.lo)))
        x=left+(right-left)*frac
        self.create_line(left,y,right,y,fill=FIELD,width=6,capstyle='round')
        if x>left:self.create_line(left,y,x,y,fill=ACCENT if self.enabled else MUTED,width=6,capstyle='round')
        if self.focus_get()==self and self.enabled:self.create_oval(x-11,y-11,x+11,y+11,outline=ACCENT,width=1)
        self.create_oval(x-7,y-7,x+7,y+7,fill=TEXT if self.enabled else MUTED,outline=PANEL,width=1)

    def set_x(self,x):
        frac=max(0,min(1,(x-12)/max(1,self.winfo_width()-24)))
        value=self.lo+frac*(self.hi-self.lo)
        self.var.set(max(self.lo,min(self.hi,self.lo+round((value-self.lo)/self.step)*self.step)))

    def press(self,e):
        if not self.enabled:return 'break'
        self.focus_set();self.drag=True
        if self.on_start:self.on_start()
        self.set_x(e.x)
        return 'break'

    def move(self,e):
        if self.enabled and self.drag:self.set_x(e.x)
        return 'break'

    def release(self,e):
        if self.enabled and self.drag:
            self.set_x(e.x);self.drag=False
            if self.on_end:self.on_end()
        return 'break'

    def key(self,d,value=None):
        if self.enabled:
            if self.on_start:self.on_start()
            self.var.set(max(self.lo,min(self.hi,self.var.get()+d*self.step if value is None else value)))
            if self.on_end:self.on_end()
        return 'break'


class StudioScrollbar(tk.Canvas):
    """Theme-independent vertical scroll thumb, synchronized with Canvas.yview."""
    def __init__(self,parent,command):
        super().__init__(parent,width=12,bg=PANEL,highlightthickness=0,bd=0,takefocus=0)
        self.command=command; self.first=0.; self.last=1.; self.drag_offset=None
        self.bind('<Configure>',self.paint)
        self.bind('<ButtonPress-1>',self.press)
        self.bind('<B1-Motion>',self.move)
        self.bind('<ButtonRelease-1>',self.release)
        self.bind('<Enter>',lambda e:self.paint())
        self.bind('<Leave>',lambda e:self.paint())

    def set(self,first,last):
        self.first=max(0.,min(1.,float(first)))
        self.last=max(self.first,min(1.,float(last)))
        self.paint()

    def geometry_for_thumb(self):
        h=max(1,self.winfo_height()-8)
        visible=min(1.,self.last-self.first)
        size=min(h,max(22.,h*visible))
        travel=max(0.,h-size)
        top=4+travel*self.first/max(1e-9,1-visible)
        return top,size,travel,visible

    def paint(self,*_):
        self.delete('all')
        top,size,travel,visible=self.geometry_for_thumb()
        if visible>=.9999 or travel<=0:
            self.drag_offset=None;self.configure(cursor='arrow');return
        self.configure(cursor='hand2')
        self.create_line(6,5,6,max(5,self.winfo_height()-5),fill=FIELD,width=6,capstyle='round')
        self.create_line(6,top+3,6,top+size-3,fill=ACCENT if self.drag_offset is not None else MUTED,width=6,capstyle='round')

    def press(self,event):
        top,size,travel,visible=self.geometry_for_thumb()
        if visible>=.9999 or travel<=0:return 'break'
        self.drag_offset=event.y-top if top<=event.y<=top+size else size/2
        self.move(event)
        return 'break'

    def move(self,event):
        if self.drag_offset is None:return 'break'
        top,size,travel,visible=self.geometry_for_thumb()
        if travel>0:
            fraction=max(0.,min(1.,(event.y-self.drag_offset-4)/travel))
            self.command('moveto',fraction*(1-visible))
        return 'break'

    def release(self,event):
        self.drag_offset=None;self.paint();return 'break'


class StudioPlayer:
    """Silent OpenCV preview with wall-clock playback, seeking and speed control."""
    def __init__(self,parent,root):
        self.root=root
        self.cap=None
        self.path=None
        self.fps=25.
        self.count=0
        self.index=0
        self.playing=False
        self.live=False
        self.speed=tk.StringVar(value='1×')
        self.position=tk.DoubleVar(value=0.)
        self.clock=tk.StringVar(value='00:00 / 00:00')
        self.last_frame=None
        self.photo=None
        self.dragging=False
        self.anchor=0.
        self.anchor_index=0
        self.fullscreen=False
        self.on_fullscreen=None
        self.calibration=None
        self.image_bounds=None
        self.canvas=tk.Canvas(parent,bg='#080b10',highlightthickness=0,height=300)
        self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Configure>',self.redraw)
        self.canvas.bind('<Double-Button-1>',lambda e: 'break' if self.calibration else self.toggle_fullscreen())
        controls=ttk.Frame(parent,style='Panel.TFrame')
        controls.pack(side='bottom',fill='x',pady=(10,0),before=self.canvas)
        self.slider=StudioScale(controls,self.position,0,1,height=26,on_start=self.seek_start,on_end=self.seek_end)
        self.slider.pack(fill='x',padx=2)
        row=ttk.Frame(controls,style='Panel.TFrame');row.pack(fill='x',pady=(8,0))
        ttk.Button(row,text='−5 сек',command=lambda:self.jump(-5)).pack(side='left')
        self.play_button=ttk.Button(row,text='▶  Воспроизвести',command=self.toggle)
        self.play_button.pack(side='left',padx=6)
        ttk.Button(row,text='+5 сек',command=lambda:self.jump(5)).pack(side='left')
        ttk.Label(row,textvariable=self.clock,style='Muted.TLabel').pack(side='left',padx=10)
        ttk.Button(row,text='⛶',width=4,command=self.toggle_fullscreen).pack(side='right')
        speeds=ttk.Combobox(row,textvariable=self.speed,values=('0.25×','0.5×','1×','1.5×','2×'),state='readonly',width=6)
        speeds.pack(side='right',padx=7)
        speeds.bind('<<ComboboxSelected>>',lambda e:self.reset_anchor())
        self.root.after(25,self.tick)
        self.redraw()

    def pause(self):
        self.playing=False
        self.play_button.configure(text='▶  Воспроизвести')

    def close(self):
        self.pause()
        if self.cap is not None:
            self.cap.release()
        self.cap=None; self.path=None; self.count=0

    def load(self,path):
        cap=cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release(); raise RuntimeError('Не удалось открыть видео.')
        ok,frame=cap.read()
        if not ok:
            cap.release(); raise RuntimeError('Не удалось прочитать первый кадр.')
        self.close(); self.cap=cap; self.path=str(path); self.live=False
        self.fps=float(cap.get(cv2.CAP_PROP_FPS) or 25)
        if not math.isfinite(self.fps) or self.fps<=0: self.fps=25.
        self.count=max(1,int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        self.index=0; self.slider.configure(to=max(1,self.count-1),state='normal')
        self.play_button.configure(state='normal')
        self.update_clock(); self.show_frame(frame)

    def begin_live(self):
        self.close(); self.live=True
        self.slider.configure(state='disabled'); self.play_button.configure(state='disabled')
        self.clock.set('Предпросмотр анализа'); self.position.set(0)
        self.redraw()

    def end_live(self):
        self.live=False; self.slider.configure(state='normal'); self.play_button.configure(state='normal')

    def show_frame(self,frame):
        self.last_frame=frame
        if self.calibration is not None:self.calibration.clear_selection()
        self.redraw()

    def redraw(self,event=None):
        w,h=max(1,self.canvas.winfo_width()),max(1,self.canvas.winfo_height())
        if w<10 or h<10: return
        self.canvas.delete('all')
        self.image_bounds=None
        if self.last_frame is None:
            title='Обработка видео' if self.live else 'Откройте футбольное видео'
            sub='Кадры появятся на этапе разметки' if self.live else 'MP4  /  AVI  /  MKV  /  MOV'
            self.canvas.create_text(w//2,h//2-14,text=title,fill=TEXT,font=('Segoe UI',16,'bold'))
            self.canvas.create_text(w//2,h//2+16,text=sub,fill=MUTED,font=('Segoe UI',10))
            return
        fh,fw=self.last_frame.shape[:2]; ratio=min(w/fw,h/fh)
        size=(max(1,round(fw*ratio)),max(1,round(fh*ratio)))
        frame=cv2.resize(self.last_frame,size,interpolation=cv2.INTER_AREA if ratio<1 else cv2.INTER_LINEAR)
        self.photo=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
        left,top=(w-size[0])//2,(h-size[1])//2
        self.canvas.create_image(left,top,anchor='nw',image=self.photo)
        self.image_bounds=(left,top,size[0],size[1])
        if self.calibration is not None:self.calibration.paint_selection()

    def update_clock(self):
        if not self.dragging:self.position.set(self.index)
        self.clock.set(f'{timecode(self.index/self.fps)} / {timecode(self.count/self.fps)}')

    def reset_anchor(self):
        self.anchor=time.monotonic(); self.anchor_index=self.index

    def toggle(self):
        if self.live or self.calibration is not None or self.cap is None:return
        if self.playing:self.pause();return
        if self.index>=self.count-1:self.seek(0)
        self.reset_anchor();self.playing=True;self.play_button.configure(text='Ⅱ  Пауза')

    def seek(self,idx):
        if self.live or self.cap is None:return
        idx=max(0,min(self.count-1,int(idx)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
        ok,frame=self.cap.read()
        if ok:self.index=idx;self.show_frame(frame)
        else:self.pause()
        self.update_clock();self.reset_anchor()

    def seek_start(self,event=None):
        self.dragging=True

    def seek_end(self,event=None):
        self.dragging=False;self.seek(self.position.get())

    def jump(self,seconds):self.seek(self.index+seconds*self.fps)

    def tick(self):
        if self.playing and self.cap is not None and not self.dragging:
            speed=float(self.speed.get().replace('×',''))
            target=min(self.count-1,self.anchor_index+int((time.monotonic()-self.anchor)*self.fps*speed))
            delta=target-self.index
            if delta>0:
                if delta>12:self.cap.set(cv2.CAP_PROP_POS_FRAMES,target)
                else:
                    for _ in range(delta-1):
                        if not self.cap.grab():break
                ok,frame=self.cap.read()
                if ok:self.index=target;self.show_frame(frame);self.update_clock()
                else:self.pause()
            if self.index>=self.count-1:self.pause()
        self.root.after(25,self.tick)

    def toggle_fullscreen(self):
        self.fullscreen=not self.fullscreen
        self.root.attributes('-fullscreen',self.fullscreen)
        if self.on_fullscreen:self.on_fullscreen(self.fullscreen)

    def exit_fullscreen(self):
        if self.fullscreen:
            self.fullscreen=False;self.root.attributes('-fullscreen',False)
            if self.on_fullscreen:self.on_fullscreen(False)



class StudioCalibration:
    """Paused in-player shirt sampling; no native OpenCV windows or worker UI."""
    NAMES={'A':'Команда A','B':'Команда B','REF':'Судья','GK A':'Вратарь команды A','GK B':'Вратарь команды B'}

    def __init__(self,player,include_roles,on_done,on_cancel,on_status):
        self.player=player;self.on_done=on_done;self.on_cancel=on_cancel;self.on_status=on_status
        self.steps=['A','B']+(list(ROLE_NAMES) if include_roles else [])
        self.samples={};self.step=0;self.roi=None;self.drag_origin=None;self.closed=False
        self.title=tk.StringVar();self.hint=tk.StringVar()
        parent=player.canvas.master
        self.panel=tk.Frame(parent,bg=CARD,padx=10,pady=6)
        self.panel.pack(fill='x',before=player.canvas,pady=(0,8))
        tk.Label(self.panel,textvariable=self.title,bg=CARD,fg=ACCENT,font=('Segoe UI',11,'bold'),anchor='w').pack(fill='x')
        hint=tk.Label(self.panel,textvariable=self.hint,bg=CARD,fg=TEXT,justify='left',anchor='w',wraplength=390)
        hint.pack(fill='x',pady=(3,5))
        self.panel.bind('<Configure>',lambda e:hint.configure(wraplength=max(140,e.width-20)))
        row=ttk.Frame(self.panel,style='Panel.TFrame');row.pack(fill='x')
        self.confirm_button=ttk.Button(row,text='Подтвердить',command=self.confirm,state='disabled');self.confirm_button.pack(side='left')
        self.skip_button=ttk.Button(row,text='Пропустить',command=self.skip);self.skip_button.pack(side='left',padx=4)
        ttk.Button(row,text='Заново',command=self.reset).pack(side='left',padx=2)
        ttk.Button(row,text='Отмена',command=self.on_cancel).pack(side='right')
        nav=ttk.Frame(self.panel,style='Panel.TFrame');nav.pack(fill='x',pady=(4,0))
        ttk.Button(nav,text='‹ Кадр',command=lambda:player.seek(player.index-1)).pack(side='left')
        ttk.Button(nav,text='Кадр ›',command=lambda:player.seek(player.index+1)).pack(side='left',padx=4)
        player.pause();player.calibration=self;player.play_button.configure(state='disabled')
        player.canvas.configure(cursor='crosshair')
        self.bindings=[]
        for seq,fn in [('<ButtonPress-1>',self.press),('<B1-Motion>',self.move),('<ButtonRelease-1>',self.release)]:
            self.bindings.append((seq,player.canvas.bind(seq,fn,add='+')))
        self.refresh()

    def refresh(self):
        role=self.steps[self.step]
        text=f'Калибровка {self.step+1}/{len(self.steps)} • {self.NAMES[role]}'
        self.title.set(text);self.on_status(text)
        self.hint.set('Перемотайте видео и выделите мышью участок футболки. Подтвердите выбор.')
        self.skip_button.configure(state='normal' if role in ROLE_NAMES else 'disabled')
        self.clear_selection();self.player.redraw()

    def clear_selection(self):
        self.roi=None;self.drag_origin=None
        if not self.closed:self.confirm_button.configure(state='disabled')

    def point(self,event,clamp=False):
        bounds=self.player.image_bounds;frame=self.player.last_frame
        if bounds is None or frame is None:return None
        left,top,w,h=bounds;fh,fw=frame.shape[:2]
        if not clamp and not (left<=event.x<left+w and top<=event.y<top+h):return None
        return (max(0.,min(float(fw),(event.x-left)*fw/w)),max(0.,min(float(fh),(event.y-top)*fh/h)))

    def press(self,event):
        self.clear_selection();self.drag_origin=self.point(event)
        self.paint_selection();return 'break'

    def move(self,event):
        if self.drag_origin is None:return 'break'
        point=self.point(event,True)
        if point is None:return 'break'
        x,y=self.drag_origin;u,v=point
        self.roi=(min(x,u),min(y,v),max(x,u),max(y,v));self.paint_selection()
        return 'break'

    def release(self,event):
        self.move(event);self.drag_origin=None
        self.confirm_button.configure(state='normal' if self.roi is not None else 'disabled')
        return 'break'

    def paint_selection(self):
        canvas=self.player.canvas;canvas.delete('calibration_roi')
        if self.roi is None or self.player.image_bounds is None:return
        left,top,w,h=self.player.image_bounds;fh,fw=self.player.last_frame.shape[:2]
        x0,y0,x1,y1=self.roi
        xy=(left+x0*w/fw,top+y0*h/fh,left+x1*w/fw,top+y1*h/fh)
        canvas.create_rectangle(*xy,outline='#10231d',width=4,tags='calibration_roi')
        canvas.create_rectangle(*xy,outline=ACCENT,width=2,tags='calibration_roi')

    def confirm(self):
        if self.roi is None or self.closed:return
        x0,y0,x1,y1=self.roi
        x0,y0,x1,y1=math.floor(x0),math.floor(y0),math.ceil(x1),math.ceil(y1)
        if x1-x0<3 or y1-y0<3:
            self.hint.set('Слишком маленькая область. Выберите не менее 3 × 3 пикселей исходного кадра.');return
        feature,_=_shirt_descriptor(self.player.last_frame[y0:y1,x0:x1])
        if feature is None or not np.isfinite(feature).all():
            self.hint.set('Не удалось выделить цвет. Выберите более однородный участок футболки.');return
        key=self.steps[self.step];limit=22. if key=='B' else 25.
        if self.samples and min(float(np.linalg.norm(feature-c)) for c in self.samples.values())<limit:
            self.hint.set('Цвет слишком похож на сохранённый. Выберите другой участок или начните заново.');return
        self.samples[key]=feature;self.advance()

    def skip(self):
        if not self.closed and self.steps[self.step] in ROLE_NAMES:self.advance()

    def reset(self):
        if not self.closed:self.samples.clear();self.step=0;self.refresh()

    def advance(self):
        self.step+=1
        if self.step<len(self.steps):self.refresh();return
        centers=np.stack((self.samples['A'],self.samples['B']))
        sep=float(np.linalg.norm(centers[0]-centers[1]))
        radii=np.full(2,min(38.,max(19.,sep*.55)),dtype=np.float32)
        roles={key:self.samples[key] for key in ROLE_NAMES if key in self.samples}
        calibration=TeamCalibration(centers,radii,(1,1),sep/float(radii.mean()),roles)
        self.close();self.on_done(calibration)

    def close(self):
        if self.closed:return
        self.closed=True
        for seq,token in self.bindings:self.player.canvas.unbind(seq,token)
        self.player.canvas.delete('calibration_roi');self.player.canvas.configure(cursor='')
        self.player.calibration=None;self.player.play_button.configure(state='normal')
        self.panel.destroy();self.player.redraw()

def build_app():
    app=tk.Tk()
    app.title('Football AI Studio')
    app.configure(bg=BG)
    sw,sh=app.winfo_screenwidth(),app.winfo_screenheight()
    app.geometry(f'{min(1440,max(900,sw-80))}x{min(900,max(650,sh-100))}')
    app.minsize(940,620)
    style=ttk.Style(app);style.theme_use('clam')
    app.option_add('*Font',('Segoe UI',10))
    style.configure('.',background=PANEL,foreground=TEXT,font=('Segoe UI',10))
    style.configure('TFrame',background=BG)
    style.configure('Panel.TFrame',background=PANEL)
    style.configure('TLabel',background=PANEL,foreground=TEXT)
    style.configure('Muted.TLabel',foreground=MUTED,background=PANEL)
    style.configure('Title.TLabel',font=('Segoe UI',13,'bold'),foreground=TEXT,background=PANEL)
    style.configure('TButton',background=FIELD,foreground=TEXT,borderwidth=1,bordercolor=BORDER,lightcolor=FIELD,darkcolor=FIELD,padding=(12,9),relief='flat')
    style.map('TButton',background=[('disabled',PANEL),('active','#334253')],foreground=[('disabled','#687383')])
    style.configure('Accent.TButton',background=ACCENT,foreground='#09271f',font=('Segoe UI',11,'bold'),padding=12)
    style.map('Accent.TButton',background=[('disabled','#33483f'),('active','#79ecc7')],foreground=[('disabled','#a3b8b0')])
    style.configure('TCheckbutton',background=PANEL,foreground=TEXT,padding=(0,7),indicatorcolor=FIELD,indicatorrelief='flat',indicatormargin=(0,0,8,0))
    style.map('TCheckbutton',background=[('active',PANEL)],foreground=[('disabled',MUTED)],indicatorcolor=[('selected',ACCENT),('!selected',FIELD)])
    def checkbox_icon(selected,disabled=False):
        size=max(16,round(16*app.winfo_fpixels('1i')/96))
        im=Image.new('RGBA',(size*3,size*3),(0,0,0,0));d=ImageDraw.Draw(im)
        n=size*3;fill=('#41535c' if disabled else ACCENT) if selected else FIELD
        d.rounded_rectangle((2,2,n-3,n-3),radius=round(n*.22),fill=fill,outline=BORDER if not selected else fill,width=3)
        if selected:
            d.line([(round(n*.25),round(n*.50)),(round(n*.43),round(n*.68)),(round(n*.76),round(n*.32))],fill='#102720' if not disabled else MUTED,width=max(4,round(n*.11)),joint='curve')
        return ImageTk.PhotoImage(im.resize((size,size),Image.Resampling.LANCZOS),master=app)
    app.check_images=[checkbox_icon(False),checkbox_icon(True),checkbox_icon(False,True),checkbox_icon(True,True)]
    off,on,off_disabled,on_disabled=app.check_images
    style.element_create('StudioCheck.indicator','image',off,('disabled','selected',on_disabled),('disabled',off_disabled),('selected',on),border=0,sticky='w')
    style.layout('TCheckbutton',[('Checkbutton.padding',{'sticky':'nswe','children':[
        ('StudioCheck.indicator',{'side':'left','sticky':'w'}),
        ('Checkbutton.focus',{'side':'left','sticky':'w','children':[('Checkbutton.label',{'sticky':'nswe'})]})]})])
    style.configure('TNotebook',background=BG,borderwidth=0,lightcolor=BG,darkcolor=BG,bordercolor=BG)
    style.configure('TNotebook.Tab',background=PANEL,foreground=MUTED,padding=(18,9),borderwidth=0,lightcolor=PANEL,darkcolor=PANEL,bordercolor=PANEL)
    style.map('TNotebook.Tab',background=[('selected',FIELD)],foreground=[('selected',ACCENT)],bordercolor=[('selected',FIELD),('!selected',PANEL)],lightcolor=[('selected',FIELD),('!selected',PANEL)],darkcolor=[('selected',FIELD),('!selected',PANEL)])
    style.configure('TNotebook',tabmargins=(0,0,0,0))
    style.map('TNotebook.Tab',padding=[('selected',(18,9)),('!selected',(18,9))])
    style.configure('Horizontal.TProgressbar',troughcolor=FIELD,background=ACCENT,borderwidth=0,thickness=8,bordercolor=FIELD,lightcolor=ACCENT,darkcolor=ACCENT)
    style.configure('Vertical.TScrollbar',background=FIELD,troughcolor=PANEL,bordercolor=PANEL,lightcolor=FIELD,darkcolor=FIELD,arrowcolor=MUTED,width=10)
    style.configure('Settings.TNotebook',background=PANEL,borderwidth=0,lightcolor=PANEL,darkcolor=PANEL,bordercolor=PANEL,tabmargins=(0,0,0,0))
    style.configure('Settings.TNotebook.Tab',padding=(14,9),background=FIELD,foreground=MUTED,borderwidth=0)
    style.map('Settings.TNotebook.Tab',background=[('selected',CARD)],foreground=[('selected',ACCENT)],bordercolor=[('selected',CARD),('!selected',FIELD)],lightcolor=[('selected',CARD),('!selected',FIELD)],darkcolor=[('selected',CARD),('!selected',FIELD)])
    style.map('Settings.TNotebook.Tab',padding=[('selected',(14,9)),('!selected',(14,9))])
    style.configure('TCombobox',fieldbackground=FIELD,background=FIELD,foreground=TEXT,arrowcolor=TEXT,bordercolor=BORDER,lightcolor=FIELD,darkcolor=FIELD,padding=6)
    style.map('TCombobox',fieldbackground=[('readonly',FIELD)],foreground=[('readonly',TEXT)])
    style.configure('Treeview',background=PANEL,fieldbackground=PANEL,foreground=TEXT,rowheight=35,borderwidth=0,bordercolor=BORDER,lightcolor=PANEL,darkcolor=PANEL,relief='flat')
    style.configure('Treeview.Heading',background=FIELD,foreground=TEXT,padding=7,bordercolor=BORDER,lightcolor=FIELD,darkcolor=FIELD,relief='flat')
    style.map('Treeview',background=[('selected','#285749')],foreground=[('selected',TEXT)])

    state={'source':None,'result':None,'record':None,'busy':False,'closing':False}
    cancel_event=threading.Event()
    events=queue.Queue(); preview_slot=queue.Queue(maxsize=1)
    history=load_history()
    progress_value=tk.DoubleVar(value=0)
    stage_text=tk.StringVar(value='Выберите видео для анализа')
    file_label=tk.StringVar(value='Видео не выбрано')
    model_name=Path(resolve_model_path()).name
    device,hardware=get_hardware()

    header=tk.Frame(app,bg=BG);header.pack(fill='x',padx=24,pady=(18,12))
    brand=tk.Frame(header,bg=BG);brand.pack(side='left')
    tk.Label(brand,text='FOOTBALL AI',font=('Segoe UI',22,'bold'),bg=BG,fg=TEXT).pack(side='left')
    tk.Label(brand,text=' STUDIO',font=('Segoe UI',11,'bold'),bg=BG,fg=ACCENT).pack(side='left',padx=7)
    tk.Label(header,text=f'{hardware}  •  {model_name}',bg=BG,fg=MUTED,font=('Segoe UI',10)).pack(side='right')
    notebook=ttk.Notebook(app);notebook.pack(fill='both',expand=True,padx=24,pady=(0,10))
    analysis=ttk.Frame(notebook);stats_tab=ttk.Frame(notebook,style='Panel.TFrame');history_tab=ttk.Frame(notebook,style='Panel.TFrame')
    notebook.add(analysis,text='Анализ видео');notebook.add(stats_tab,text='Статистика');notebook.add(history_tab,text='Мои результаты')
    analysis.columnconfigure(0,weight=1);analysis.columnconfigure(1,minsize=356);analysis.rowconfigure(0,weight=1)
    player_panel=ttk.Frame(analysis,style='Panel.TFrame',padding=12);player_panel.grid(row=0,column=0,sticky='nsew',padx=(0,12),pady=(10,0))
    right=ttk.Frame(analysis,style='Panel.TFrame',padding=16);right.grid(row=0,column=1,sticky='nsew',pady=(10,0))
    file_row=ttk.Frame(player_panel,style='Panel.TFrame');file_row.pack(fill='x',pady=(0,10))
    ttk.Label(file_row,text='Видеоплеер',style='Title.TLabel').pack(side='left')
    source_button=ttk.Button(file_row,text='Исходное',command=lambda:open_variant('source'));source_button.pack(side='right',padx=(5,0))
    result_button=ttk.Button(file_row,text='Результат',command=lambda:open_variant('result'),state='disabled');result_button.pack(side='right')
    player=StudioPlayer(player_panel,app)
    ttk.Label(player_panel,textvariable=file_label,style='Muted.TLabel',wraplength=550).pack(anchor='w',pady=(0,8),before=player.canvas)
    app.bind('<Escape>',lambda e:cancel() if player.calibration is not None else player.exit_fullscreen())

    manual_mode=tk.BooleanVar(value=False);roles=tk.BooleanVar(value=False)
    detail=tk.BooleanVar(value=False);merge_ids=tk.BooleanVar(value=True);reid=tk.BooleanVar(value=True)
    filter_stands=tk.BooleanVar(value=True);show_ids=tk.BooleanVar(value=True);show_status=tk.BooleanVar(value=True)
    frame_thickness=tk.DoubleVar(value=1)
    id_text_percent=tk.DoubleVar(value=90)
    badge_percent=tk.DoubleVar(value=80)
    settings_widgets=[]
    # Keep start/stop visible on smaller displays; scroll only settings.
    action=ttk.Frame(right,style='Panel.TFrame');action.pack(side='bottom',fill='x',pady=(10,0))
    start_button=ttk.Button(action,text='▶  Запустить анализ',style='Accent.TButton',command=lambda:start());start_button.pack(fill='x',pady=(0,5))
    cancel_button=ttk.Button(action,text='Остановить',command=lambda:cancel(),state='disabled');cancel_button.pack(fill='x')
    ttk.Label(right,text='Настройки',style='Title.TLabel').pack(anchor='w',pady=(0,4))
    ttk.Label(right,text='Подготовка видео и оформление',style='Muted.TLabel').pack(anchor='w',pady=(0,12))
    browse=ttk.Button(right,text='Открыть видео…',command=lambda:browse_file());browse.pack(fill='x',pady=(0,12))
    settings_tabs=ttk.Notebook(right,style='Settings.TNotebook');settings_tabs.pack(fill='both',expand=True)
    pages=[]
    preview_host=None
    def make_settings_page(title,pin_preview=False):
        nonlocal preview_host
        page=ttk.Frame(settings_tabs,style='Panel.TFrame');settings_tabs.add(page,text=title)
        if pin_preview:
            preview_host=ttk.Frame(page,style='Panel.TFrame',padding=(8,5,8,5))
            preview_host.pack(side='top',fill='x')
        canvas=tk.Canvas(page,bg=PANEL,highlightthickness=0,width=300,yscrollincrement=1)
        scroll=StudioScrollbar(page,canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y');canvas.pack(side='left',fill='both',expand=True)
        body=ttk.Frame(canvas,style='Panel.TFrame',padding=(8,8,10,8))
        window=canvas.create_window((0,0),window=body,anchor='nw')
        def sync_scroll(*_):
            width=max(1,canvas.winfo_width())
            height=max(1,canvas.winfo_height())
            canvas.itemconfigure(window,width=width)
            content=max(height,body.winfo_reqheight())
            canvas.configure(scrollregion=(0,0,width,content))
            if content<=height:canvas.yview_moveto(0)
            scroll.set(*canvas.yview())
        body.bind('<Configure>',sync_scroll)
        canvas.bind('<Configure>',sync_scroll)
        page.bind('<Map>',lambda e:page.after_idle(sync_scroll))
        pages.append((canvas,body,scroll));return body
    settings_body=make_settings_page('Анализ')
    display_body=make_settings_page('Разметка',pin_preview=True)
    def section(title):
        ttk.Label(settings_body,text=title,style='Title.TLabel').pack(anchor='w',pady=(13,5))
    def check(title,var):
        widget=ttk.Checkbutton(settings_body,text=title,variable=var);widget.pack(anchor='w',fill='x');settings_widgets.append(widget)
    section('Команды')
    check('Ручная калибровка',manual_mode);check('Указать судью и вратарей',roles)
    ttk.Label(settings_body,text='Выделяйте только участок футболки.',style='Muted.TLabel',wraplength=275).pack(anchor='w',pady=(3,8))
    ttk.Separator(settings_body).pack(fill='x',pady=4)
    section('Трекинг')
    check('Стабилизировать ID',merge_ids);check('ReID (повторное распознавание)',reid)
    check('Дальние игроки (медленнее)',detail);check('Исключать зрителей',filter_stands)
    settings_body=display_body
    def current_view():
        return ViewOptions(show_ids=show_ids.get(),show_status=show_status.get(),
                           detail=detail.get(),merge_ids=merge_ids.get(),calibrate_roles=roles.get(),
                           native_reid=reid.get(),filter_stands=filter_stands.get(),
                           frame_thickness=round(frame_thickness.get()),
                           id_text_percent=round(id_text_percent.get()),
                           badge_percent=round(badge_percent.get()))
    def slider(title,var,lo,hi,suffix='',step=1):
        row=ttk.Frame(settings_body,style='Panel.TFrame');row.pack(fill='x',pady=(3,0))
        ttk.Label(row,text=title).pack(side='left')
        value_label=tk.Label(row,text=f'{round(var.get())}{suffix}',bg=CARD,fg=ACCENT,
                             font=('Segoe UI',10,'bold'),width=5,pady=3)
        value_label.pack(side='right')
        var.trace_add('write',lambda *_:value_label.configure(text=f'{round(var.get())}{suffix}'))
        widget=StudioScale(settings_body,var,lo,hi,step=step,height=26)
        widget.pack(fill='x',pady=(0,1));settings_widgets.append(widget)
    slider('Толщина рамки',frame_thickness,1,5,' px')
    slider('Размер текста ID',id_text_percent,60,160,'%',10)
    slider('Размер плашки ID',badge_percent,40,160,'%',20)
    def reset_display():
        frame_thickness.set(1);id_text_percent.set(90);badge_percent.set(80)
    reset_button=ttk.Button(settings_body,text='Сбросить размеры',command=reset_display)
    reset_button.pack(fill='x',pady=(8,8));settings_widgets.append(reset_button)
    ttk.Label(preview_host,text='Предпросмотр • кадр HD',style='Title.TLabel').pack(anchor='w',pady=(0,4))
    example=ttk.Label(preview_host,anchor='center');example.pack(fill='x')
    preview_source=studio_preview_source()
    preview_state={'job':None,'key':None}
    def update_example():
        preview_state['job']=None
        # Fit inside the available panel without enlarging the window or hiding controls.
        available=preview_host.winfo_width()-16
        if available<100:available=300
        page_h=preview_host.master.winfo_height()
        max_h=max(70,min(180,page_h-225)) if page_h>100 else 150
        width=min(available,352,round(max_h*preview_source.shape[1]/preview_source.shape[0]))
        width=max(100,width)
        view=current_view()
        key=(width,view.frame_thickness,view.id_text_percent,view.badge_percent,view.show_ids)
        if key==preview_state['key']:return
        frame=render_studio_preview(preview_source,width,view)
        image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        photo=ImageTk.PhotoImage(image,master=app)
        example.configure(image=photo);example.image=photo
        preview_state['key']=key
    def schedule_example(*_):
        if preview_state['job'] is None:
            preview_state['job']=app.after_idle(update_example)
    for var in (frame_thickness,id_text_percent,badge_percent,show_ids):
        var.trace_add('write',schedule_example)
    preview_host.bind('<Configure>',schedule_example,add='+')
    preview_host.master.bind('<Configure>',schedule_example,add='+')
    preview_host.master.bind('<Map>',schedule_example,add='+')
    schedule_example()
    ttk.Label(settings_body,text='Размеры применяются при следующем анализе. Готовое видео уже содержит разметку.',style='Muted.TLabel',wraplength=275).pack(anchor='w',pady=(4,9))
    ttk.Separator(settings_body).pack(fill='x',pady=(8,4))
    section('Дополнительно')
    check('Показывать ID',show_ids);check('Статистика на видео',show_status)
    def settings_descendants(widget):
        yield widget
        for child in widget.winfo_children():
            yield from settings_descendants(child)
    def scroll_settings(event,canvas):
        if getattr(event,'num',0)==4: delta=-1
        elif getattr(event,'num',0)==5: delta=1
        else:
            if not event.delta:return 'break'
            delta=-int(event.delta/120) if abs(event.delta)>=120 else (-1 if event.delta>0 else 1)
        canvas.yview_scroll(delta*30,'units')
        return 'break'
    for canvas,body,scroll in pages:
        for widget in [canvas,scroll]+list(settings_descendants(body)):
            for event_name in ('<MouseWheel>','<Button-4>','<Button-5>'):
                widget.bind(event_name,lambda e,c=canvas:scroll_settings(e,c),add='+')
    for widget in settings_descendants(preview_host):
        for event_name in ('<MouseWheel>','<Button-4>','<Button-5>'):
            widget.bind(event_name,lambda e,c=pages[1][0]:scroll_settings(e,c),add='+')
    # Exposed for interface diagnostics.
    settings_tabs.select(0)
    app.settings_tabs=settings_tabs
    app.display_settings=display_body
    app.display_options=current_view
    app.settings_pages=pages
    app.markup_example=example

    footer=tk.Frame(app,bg=BG);footer.pack(side='bottom',fill='x',padx=24,pady=(0,12),before=notebook)
    tk.Label(footer,textvariable=stage_text,bg=BG,fg=MUTED,anchor='w').pack(fill='x',pady=(0,6))
    ttk.Progressbar(footer,maximum=100,variable=progress_value).pack(fill='x')

    def fullscreen_layout(active):
        if active:
            notebook.select(analysis);right.grid_remove();analysis.columnconfigure(1,minsize=0)
            header.pack_forget();footer.pack_configure(padx=12,pady=(4,8))
            player_panel.grid_configure(padx=0,pady=0)
            notebook.pack_configure(padx=0,pady=0)
        else:
            header.pack(side='top',fill='x',padx=24,pady=(18,12),before=notebook)
            footer.pack_configure(padx=24,pady=(0,12))
            right.grid();analysis.columnconfigure(1,minsize=356)
            player_panel.grid_configure(padx=(0,12),pady=(10,0));notebook.pack_configure(padx=24,pady=(0,10))
    player.on_fullscreen=fullscreen_layout

    # Statistics page
    st=ttk.Frame(stats_tab,style='Panel.TFrame',padding=20);st.pack(fill='both',expand=True)
    ttk.Label(st,text='Итоги анализа',style='Title.TLabel').pack(anchor='w')
    stat_name=tk.StringVar(value='Выполните анализ или откройте результат из истории.')
    ttk.Label(st,textvariable=stat_name,style='Muted.TLabel',wraplength=900).pack(anchor='w',pady=(4,16))
    metrics=ttk.Frame(st,style='Panel.TFrame');metrics.pack(fill='x')
    stat_vars={}
    for i,(key,label) in enumerate((('duration','Видео'),('frames','Кадров'),('ids','Итоговых ID'),('elapsed','Время анализа'),('fps','Скорость'))):
        metrics.columnconfigure(i,weight=1)
        c=tk.Frame(metrics,bg=FIELD,padx=12,pady=14);c.grid(row=0,column=i,sticky='nsew',padx=4)
        tk.Label(c,text=label,bg=FIELD,fg=MUTED).pack(anchor='w')
        v=tk.StringVar(value='—');stat_vars[key]=v
        tk.Label(c,textvariable=v,bg=FIELD,fg=TEXT,font=('Segoe UI',19,'bold')).pack(anchor='w',pady=(5,0))
    ttk.Label(st,text='Оценка владения мячом',style='Title.TLabel').pack(anchor='w',pady=(24,6))
    possession=tk.Canvas(st,bg=PANEL,height=82,highlightthickness=0);possession.pack(fill='x')
    coverage=tk.StringVar(value='Недостаточно данных');ttk.Label(st,textvariable=coverage,style='Muted.TLabel',wraplength=900).pack(anchor='w',pady=(8,4))
    ttk.Label(st,text='Оценка основана на расстоянии мяча до ног игрока. Проценты рассчитаны только по определённым кадрам; это не официальная статистика владения.',style='Muted.TLabel',wraplength=850).pack(anchor='w')
    extras=tk.StringVar(value='');ttk.Label(st,textvariable=extras,wraplength=900).pack(anchor='w',pady=16)
    export_button=ttk.Button(st,text='Экспорт отчёта TXT…',command=lambda:export_report(),state='disabled');export_button.pack(anchor='w')

    # Persistent history
    hist=ttk.Frame(history_tab,style='Panel.TFrame',padding=16);hist.pack(fill='both',expand=True)
    ttk.Label(hist,text='История обработок',style='Title.TLabel').pack(anchor='w',pady=(0,10))
    bar=ttk.Frame(hist,style='Panel.TFrame');bar.pack(side='bottom',fill='x',pady=(10,0))
    table_area=ttk.Frame(hist,style='Panel.TFrame');table_area.pack(fill='both',expand=True)
    tree=ttk.Treeview(table_area,columns=('name','date','frames','ids','status'),show='headings',selectmode='browse')
    for col,title,width in [('name','Видео',440),('date','Дата',145),('frames','Кадры',80),('ids','ID',65),('status','Файл',110)]:
        tree.heading(col,text=title);tree.column(col,width=width,minwidth=60,stretch=(col=='name'))
    history_scroll=StudioScrollbar(table_area,tree.yview)
    tree.configure(yscrollcommand=history_scroll.set)
    history_scroll.pack(side='right',fill='y',padx=(8,0));tree.pack(fill='both',expand=True)
    def sync_history_scroll(*_):
        history_scroll.set(*tree.yview())
    tree.bind('<Configure>',sync_history_scroll,add='+')
    history_tab.bind('<Map>',lambda e:app.after_idle(sync_history_scroll),add='+')
    def scroll_history(event):
        if getattr(event,'num',0)==4: delta=-1
        elif getattr(event,'num',0)==5: delta=1
        else:
            if not event.delta:return 'break'
            delta=(-int(event.delta/120) if abs(event.delta)>=120 else (-1 if event.delta>0 else 1))
        tree.yview_scroll(delta*3,'units')
        return 'break'
    for widget in (tree,history_scroll):
        for event_name in ('<MouseWheel>','<Button-4>','<Button-5>'):
            widget.bind(event_name,scroll_history,add='+')
    app.history_tree=tree
    app.history_scroll=history_scroll
    app.preview_example=example
    ttk.Button(bar,text='Открыть результат',command=lambda:open_history()).pack(side='left')
    ttk.Button(bar,text='Открыть папку',command=lambda:open_folder()).pack(side='left',padx=8)
    ttk.Button(bar,text='Убрать из истории',command=lambda:remove_history()).pack(side='right')
    tree.bind('<Double-1>',lambda e:open_history())

    def refresh_history():
        for item in tree.get_children():tree.delete(item)
        for i,r in enumerate(history):
            s=r.get('stats',{});p=Path(r['output'])
            tree.insert('','end',iid=str(i),values=(Path(r.get('source') or p).name,r.get('date',''),s.get('frames','—'),s.get('players','—'),'Готов' if p.is_file() else 'Не найден'))
        tree.yview_moveto(0)
        app.after_idle(sync_history_scroll)
    def selected_history():
        selected=tree.selection()
        return int(selected[0]) if selected else None
    def save_history_safe():
        try:persist_history(history)
        except OSError as exc:messagebox.showwarning('История',f'Не удалось сохранить историю: {exc}',parent=app)
    def remove_history():
        i=selected_history()
        if i is not None:
            history.pop(i);save_history_safe();refresh_history()
    def open_folder():
        i=selected_history()
        if i is None:return
        path=Path(history[i]['output']).parent
        try:
            if not path.is_dir():raise FileNotFoundError(path)
            if sys.platform=='win32':os.startfile(str(path))
            elif sys.platform=='darwin':subprocess.Popen(['open',str(path)])
            else:subprocess.Popen(['xdg-open',str(path)])
        except OSError as exc:messagebox.showerror('Папка',str(exc),parent=app)

    def draw_possession(event=None):
        possession.delete('all');w=max(1,possession.winfo_width());r=state.get('record') or {};s=r.get('stats',{})
        a,b=s.get('near_a',0),s.get('near_b',0);total=a+b
        if not total:
            possession.create_rectangle(0,33,w,56,fill=FIELD,outline='');possession.create_text(w//2,13,text='Нет надёжной оценки',fill=MUTED,font=('Segoe UI',11));return
        colors=s.get('team_colors',[[0,165,255],[255,110,30]])
        def hex_color(c):return '#%02x%02x%02x'%tuple(max(0,min(255,int(v))) for v in reversed(c))
        ca,cb=hex_color(colors[0]),hex_color(colors[1]);split=round(w*a/total)
        possession.create_rectangle(0,32,w,56,fill=FIELD,outline='')
        if split:possession.create_rectangle(0,32,split,56,fill=ca,outline='')
        if split<w:possession.create_rectangle(split,32,w,56,fill=cb,outline='')
        possession.create_text(0,12,text=f'Команда A  {a/total:.1%}',anchor='w',fill=TEXT,font=('Segoe UI',12,'bold'))
        possession.create_text(w,12,text=f'{b/total:.1%}  Команда B',anchor='e',fill=TEXT,font=('Segoe UI',12,'bold'))
    possession.bind('<Configure>',draw_possession)
    def show_stats(record):
        state['record']=record;s=(record or {}).get('stats',{});f=s.get('frames',0);elapsed=s.get('elapsed',0);fps=s.get('source_fps',0)
        values={'duration':timecode(f/fps) if fps else '—','frames':str(f) if f else '—','ids':str(s.get('players','—')),'elapsed':f'{elapsed:.1f} с' if elapsed else '—','fps':f'{f/elapsed:.2f}' if elapsed else '—'}
        for k,v in values.items():stat_vars[k].set(v)
        stat_name.set(Path(record['output']).name if record else 'Выполните анализ или откройте результат из истории.')
        n=s.get('near_a',0)+s.get('near_b',0)
        coverage.set(f'Определено: {n} из {f} кадров ({n/f:.1%}). Мяч обнаружен в {s.get("ball_frames",0)} кадрах.' if f else 'Недостаточно данных')
        extras.set(f'Исходных ID: {s.get("raw_ids","—")}   •   Отсеяно детекций вне газона: {s.get("rejected_stands","—")}\nID — идентификаторы треков, а не количество уникальных людей.' if record else '')
        export_button.configure(state='normal' if record else 'disabled');draw_possession()
    def export_report():
        r=state['record']
        if not r:return
        dest=filedialog.asksaveasfilename(parent=app,defaultextension='.txt',filetypes=[('Текстовый отчёт','*.txt')],initialfile=Path(r['output']).with_suffix('.txt').name)
        if not dest:return
        try:
            source=Path(r.get('report') or Path(r['output']).with_suffix('.txt'))
            if source.is_file():
                if source.resolve()!=Path(dest).resolve():shutil.copyfile(source,dest)
            else:
                s=r['stats'];a,b=s.get('near_a',0),s.get('near_b',0);n=a+b
                text=f'Football AI Studio\nВидео: {r["output"]}\nКадров: {s.get("frames",0)}\nID: {s.get("players",0)}\nВремя: {s.get("elapsed",0):.2f} с\nКадров с мячом возле игрока: {n}\n'
                text+=(f'Оценка владения A: {a/n:.1%}; B: {b/n:.1%}\n' if n else 'Оценка владения: нет данных\n')
                Path(dest).write_text(text+'Метод: близость мяча к ногам игрока.\n',encoding='utf-8')
        except OSError as exc:messagebox.showerror('Экспорт',str(exc),parent=app);return
        messagebox.showinfo('Экспорт','Отчёт сохранён.',parent=app)

    def open_variant(key):
        if state['busy']:return
        path=state.get(key)
        if not path or not Path(path).is_file():messagebox.showwarning('Видео','Файл не найден.',parent=app);return
        try:player.load(path)
        except Exception as exc:messagebox.showerror('Видео',str(exc),parent=app);return
        file_label.set(('Исходное: ' if key=='source' else 'Результат: ')+Path(path).name)
    def browse_file():
        if state['busy']:return
        path=filedialog.askopenfilename(parent=app,title='Открыть видео',filetypes=[('Видео','*.mp4 *.avi *.mkv *.mov *.MP4 *.AVI *.MKV *.MOV'),('Все файлы','*.*')])
        if not path:return
        try:player.load(path)
        except Exception as exc:messagebox.showerror('Видео',str(exc),parent=app);return
        state.update(source=path,result=None);file_label.set('Исходное: '+Path(path).name)
        result_button.configure(state='disabled');source_button.configure(state='normal');show_stats(None)
        progress_value.set(0);stage_text.set('Видео готово к анализу')
    def open_history():
        if state['busy']:messagebox.showinfo('Анализ','Сначала завершите текущую обработку.',parent=app);return
        i=selected_history()
        if i is None:return
        r=history[i]
        if not Path(r['output']).is_file():messagebox.showwarning('Результат','Видео было перемещено или удалено.',parent=app);return
        try:player.load(r['output'])
        except Exception as exc:messagebox.showerror('Видео',str(exc),parent=app);return
        state.update(source=r.get('source'),result=r['output']);file_label.set('Результат: '+Path(r['output']).name)
        source_button.configure(state='normal' if state['source'] and Path(state['source']).is_file() else 'disabled');result_button.configure(state='normal')
        show_stats(r);notebook.select(analysis);stage_text.set('Результат открыт из истории');progress_value.set(100)
    def set_busy(active):
        state['busy']=active
        for widget in settings_widgets:
            widget.configure(state='disabled' if active else 'normal')
        for widget in (browse,start_button):widget.configure(state='disabled' if active else 'normal')
        source_button.configure(state='disabled' if active or not state['source'] or not Path(state['source']).is_file() else 'normal')
        result_button.configure(state='disabled' if active or not state['result'] else 'normal')
        cancel_button.configure(state='normal' if active else 'disabled')
    def cancel():
        cancel_event.set();cancel_button.configure(state='disabled')
        if player.calibration is not None:
            player.calibration.close();set_busy(False);progress_value.set(0);stage_text.set('Калибровка отменена')
            file_label.set('Исходное: '+Path(state['source']).name)
            if state['closing']:player.close();app.destroy()
            return
        stage_text.set('Остановка анализа…')
    def worker(source,manual,view,calibration=None):
        statistics={};last_preview=0.
        def progress(current,total,stage):events.put(('progress',current,total,stage))
        def preview(frame):
            nonlocal last_preview
            now=time.monotonic()
            if now-last_preview<1/20:return
            last_preview=now
            h,w=frame.shape[:2];ratio=min(1.,1280/w)
            image=cv2.resize(frame,(max(1,round(w*ratio)),max(1,round(h*ratio)))) if ratio<1 else frame.copy()
            try:preview_slot.get_nowait()
            except queue.Empty:pass
            try:preview_slot.put_nowait(image)
            except queue.Full:pass
        try:
            output,done,frames,ids,elapsed=run_tracking(source,cancel_event,progress,manual,view,preview,statistics,manual_samples=calibration)
            if done and output is not None:
                report=save_report(source,output,frames,ids,elapsed,statistics)
                record={'source':source,'output':str(output),'report':str(report) if report else None,'stats':statistics,'date':datetime.now().strftime('%d.%m.%Y %H:%M')}
                events.put(('done',record))
            else:events.put(('cancelled',))
        except Exception as exc:
            logger.exception('Ошибка анализа');events.put(('error',str(exc) or 'Неизвестная ошибка'))
    def start():
        if state['busy']:return
        source=state['source']
        if not source or not Path(source).is_file():messagebox.showwarning('Анализ','Сначала выберите исходное видео.',parent=app);return
        cancel_event.clear();state['result']=None;show_stats(None);set_busy(True);progress_value.set(0)
        stage_text.set('Подготовка модели…');notebook.select(analysis)
        view=current_view();manual=bool(manual_mode.get() or roles.get())
        # Always use the original source for calibration and the live preview.
        try:
            if player.path!=str(source):player.load(source)
            player.pause()
        except Exception as exc:
            set_busy(False);stage_text.set('Ошибка открытия видео');messagebox.showerror('Видео',str(exc),parent=app);return
        def launch(calibration=None):
            if cancel_event.is_set():return
            player.begin_live();file_label.set('Анализ: '+Path(source).name)
            stage_text.set('Подготовка модели…')
            threading.Thread(target=worker,args=(source,manual,view,calibration),daemon=True).start()
        if manual:
            file_label.set('Калибровка: '+Path(source).name)
            StudioCalibration(player,view.calibrate_roles,launch,cancel,stage_text.set)
        else:launch()
    def poll():
        try:
            while True:
                event=events.get_nowait();kind=event[0]
                if kind=='progress':
                    _,current,total,stage=event
                    if not cancel_event.is_set():
                        percent=max(0,min(100,100*current/total)) if total else 0
                        progress_value.set(percent);stage_text.set(f'{percent:.1f}%  •  {stage}' if total else stage)
                else:
                    player.end_live()
                    if kind=='done':
                        r=event[1];state['result']=r['output'];history.insert(0,r);del history[200:];save_history_safe();refresh_history();show_stats(r)
                        set_busy(False);progress_value.set(100);stage_text.set('Анализ завершён • результат сохранён');open_variant('result')
                    else:
                        set_busy(False);progress_value.set(0)
                        stage_text.set('Анализ остановлен' if kind=='cancelled' else 'Ошибка анализа')
                        if not state['closing']:
                            if state['source']:open_variant('source')
                            if kind=='error':messagebox.showerror('Ошибка анализа',event[1]+'\n\nПодробности: football_ai.log',parent=app)
                    if state['closing']:
                        player.close();app.destroy();return
        except queue.Empty:pass
        try:
            frame=preview_slot.get_nowait()
            if state['busy'] and player.live:player.show_frame(frame)
        except queue.Empty:pass
        app.after(40,poll)
    def on_close():
        if state['busy']:
            if not messagebox.askyesno('Выход','Остановить анализ и закрыть приложение?',parent=app):return
            state['closing']=True;cancel();return
        player.close();app.destroy()
    app.protocol('WM_DELETE_WINDOW',on_close)
    source_button.configure(state='disabled')
    refresh_history();app.after(40,poll)
    # Exposed solely for local integration tests and support diagnostics.
    app.studio_player=player
    app.studio_state=state
    app.set_busy=set_busy
    app.studio_manual_mode=manual_mode
    app.studio_start=start
    app.studio_cancel=cancel
    app.studio_footer=footer
    app.studio_progress=progress_value
    app.studio_stage=stage_text
    return app


if __name__ == '__main__':
    setup_logging()
    build_app().mainloop()
