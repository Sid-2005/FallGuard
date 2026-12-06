"""
FallGuard AI - Fall Detector (YOLOv8n-Pose + temporal rules, optional YOLOv8n furniture context)
"""

import os
import cv2
import numpy as np
import time
import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List, Dict

_THREADS = int(os.environ.get('FALLGUARD_THREADS', str(min(4, os.cpu_count() or 2))))

import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)

_MAX_CONCURRENT_INFERENCE = int(os.environ.get('FALLGUARD_MAX_CONCURRENT_INFERENCE', '1'))
_inference_gate = threading.Semaphore(_MAX_CONCURRENT_INFERENCE)

# Lightweight settings
POSE_IMGSZ = int(os.environ.get('FALLGUARD_IMGSZ', '320'))
KP_CONF = 0.4                  # keypoints below this are ignored
OBJECT_EVERY_SECONDS = 3.0     # furniture rarely moves, so scan it rarely

# Fall rules (all times are in seconds of VIDEO time, so FPS/laptop speed do not matter)
DROP_WINDOW = 1.2              # how far back to look for the downward movement
DROP_MIN = 0.15                # hip drop, as a fraction of the person's body length
DROP_MEMORY = 1.5              # a drop stays valid this long while the body settles
LYING_ANGLE = 55               # torso angle from horizontal
LYING_ASPECT = 1.0             # person box width / height
UPRIGHT_ANGLE = 55
FALL_CONFIRM_SECONDS = float(os.environ.get('FALLGUARD_CONFIRM_LIVE', '3.0'))
FILE_CONFIRM_SECONDS = float(os.environ.get('FALLGUARD_CONFIRM_FILE', '1.0'))
GRACE_SECONDS = 1.0            # brief non-lying frames (pose jitter) tolerated
RECOVERY_SECONDS = 1.0
POSE_LOST_TIMEOUT = 20.0
SURFACE_DEPTH = 0.4            # part of a bed/couch box (from the top) that counts as 'on it'

# COCO Keypoint Indices (YOLOv8-Pose)
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

SEATED_HIP_KNEE_RATIO = 0.72

POSE_CONNECTIONS = [
    (NOSE,1),(NOSE,2),(1,3),(2,4),
    (5,6),(5,7),(7,9),(6,8),(8,10),
    (5,11),(6,12),(11,12),(11,13),(12,14),
    (13,15),(14,16)
]

@dataclass
class PersonState:
    track: deque = field(default_factory=deque)      # (t, hip_y, box_height, upright)
    state: str = 'NORMAL'                            # NORMAL, POSSIBLE_FALL, FALL_CONFIRMED
    last_drop_t: Optional[float] = None
    lying_since: Optional[float] = None
    last_lying_t: float = 0.0
    upright_since: Optional[float] = None
    last_seen_t: float = 0.0
    still_since: Optional[float] = None
    last_hip_y: Optional[float] = None
    body_len: float = 0.0
    seated_history: deque = field(default_factory=lambda: deque(maxlen=5))

@dataclass
class DetectionResult:
    activity: str = 'unknown'
    is_fall: bool = False
    confidence: float = 0.0
    conf_posture: float = 0.0
    conf_velocity: float = 0.0
    conf_height: float = 0.0
    conf_inactivity: float = 0.0
    conf_context: float = 0.0
    body_angle: float = 90.0
    velocity: float = 0.0
    detected_objects: List[str] = field(default_factory=list)
    context_surface: str = 'floor'
    annotated_frame: Optional[np.ndarray] = None
    persons: List[dict] = field(default_factory=list)
    fps: float = 0.0
    
    @property
    def is_ready(self): return True
    @property
    def error_message(self): return ""

class FallDetector:
    def __init__(self, config: dict = None, socketio=None, enable_yolo: Optional[bool] = None):
        self.config = config or {}
        self._socketio = socketio
        self._enable_yolo_override = enable_yolo

        self.confidence_threshold = self.config.get('FALL_CONFIDENCE_THRESHOLD', 0.85)
        self.inactivity_threshold = self.config.get('INACTIVITY_THRESHOLD_SECONDS', 5)
        self.overlap_threshold = self.config.get('OVERLAP_THRESHOLD', 0.5)

        self.w_posture = self.config.get('WEIGHT_POSTURE', 0.30)
        self.w_velocity = self.config.get('WEIGHT_VELOCITY', 0.25)
        self.w_height = self.config.get('WEIGHT_HEIGHT_CHANGE', 0.20)
        self.w_inactivity = self.config.get('WEIGHT_INACTIVITY', 0.15)
        self.w_context = self.config.get('WEIGHT_OBJECT_CONTEXT', 0.10)

        self._fps_tracker = deque(maxlen=30)
        self._frame_count = 0
        self._yolo = None
        self._pose_model = None
        self._ready = False
        self._error_msg = ""
        self.reset()
        self._init_models()

    def reset(self):
        """Forget everything. Call whenever a new camera or video is started."""
        self._person_state = PersonState()
        self._last_result = None
        self._context: Dict[str, List] = {}
        self._context_t: Optional[float] = None
        self._last_frame_t = None
        self._fps_tracker.clear()
        self._frame_count = 0

    def _init_models(self):
        try:
            torch.set_num_threads(_THREADS)
        except Exception:
            pass
        try:
            self._pose_model = YOLO('yolov8n-pose.pt')
            self._ready = True
            logger.info("YOLOv8n-Pose loaded (imgsz=%d, threads=%d).", POSE_IMGSZ, _THREADS)
        except Exception as e:
            self._error_msg = f"Pose model load error: {e}"
            logger.error(self._error_msg)
        if self._objects_enabled():
            self._load_yolo()

    def _objects_enabled(self) -> bool:
        import app.services.detection.detection_config as dcfg
        if self._enable_yolo_override is not None:
            return self._enable_yolo_override
        return dcfg.ENABLE_OBJECT_DETECTOR

    def _load_yolo(self):
        try:
            self._yolo = YOLO('yolov8n.pt')
        except Exception as e:
            logger.info("YOLOv8n unavailable for context: %s", e)

    @property
    def fps(self) -> float:
        if not self._fps_tracker: return 0.0
        return round(sum(self._fps_tracker) / len(self._fps_tracker), 1)

    @property
    def is_ready(self) -> bool: return self._ready
    @property
    def error_message(self) -> str: return self._error_msg

    def update_config(self, new_cfg: dict):
        self.config.update(new_cfg)
        if 'FALL_CONFIDENCE_THRESHOLD' in new_cfg:
            self.confidence_threshold = float(new_cfg['FALL_CONFIDENCE_THRESHOLD'])

    def get_metrics(self) -> dict:
        return {'fps': self.fps, 'frame_count': self._frame_count}

    def reset_fall_state(self):
        """Clear a fall after the alert is resolved."""
        self._person_state = PersonState()
        if self._last_result and self._last_result.is_fall:
            self._last_result.is_fall = False
            self._last_result.activity = 'unknown'

    def process_frame(self, frame: np.ndarray, is_file: bool = False,
                      video_time: Optional[float] = None) -> DetectionResult:
        """video_time: position in the video in seconds (files). Live cameras use the clock."""
        self._frame_count += 1
        wall = time.time()
        if self._last_frame_t and wall > self._last_frame_t:
            self._fps_tracker.append(1.0 / (wall - self._last_frame_t))
        self._last_frame_t = wall
        t = video_time if (is_file and video_time is not None) else wall

        h, w = frame.shape[:2]
        result = DetectionResult(fps=self.fps)
        ps = self._person_state

        with _inference_gate:
            kp = self._run_pose(frame)
            if self._objects_enabled():
                if self._context_t is None or t - self._context_t >= OBJECT_EVERY_SECONDS:
                    if self._yolo is None:
                        self._load_yolo()
                    self._context = self._run_objects(frame)
                    self._context_t = t
            else:
                self._context = {}

        if not kp:
            return self._handle_no_pose(frame, result, ps, t, is_file)

        x1, y1, x2, y2 = person_box = kp['box']
        box_h = max(1, y2 - y1)
        aspect = (x2 - x1) / box_h
        angle = self._body_angle(kp)
        hip_x, hip_y = kp['hip_mid']

        lying = angle < LYING_ANGLE or aspect > LYING_ASPECT
        upright = angle > UPRIGHT_ANGLE and aspect < 0.8

        # Downward hip movement relative to the person's recent upright height
        while ps.track and t - ps.track[0][0] > 3.0:
            ps.track.popleft()
        drop = 0.0
        heights = [bh for (_, _, bh, up) in ps.track if up]
        # Body length seen recently, in any posture (also works for falls from a bed or chair)
        body_len = max([ps.body_len * 0.995, float(max(x2 - x1, box_h))])
        ps.body_len = body_len
        recent = [y for (ts, y, _, _) in ps.track if t - ts <= DROP_WINDOW]
        if recent:
            drop = max(0.0, (hip_y - min(recent)) / body_len)
        ps.track.append((t, hip_y, box_h, upright))
        if drop >= DROP_MIN:
            ps.last_drop_t = t

        moved = abs(hip_y - ps.last_hip_y) / h if ps.last_hip_y is not None else 1.0
        ps.last_hip_y = hip_y
        if moved < 0.01:
            ps.still_since = ps.still_since if ps.still_since is not None else t
        else:
            ps.still_since = None
        ps.last_seen_t = t

        surface = self._surface(hip_x, hip_y)
        c_posture = self._score_posture(angle)
        c_velocity = self._score_velocity(drop)
        c_height = self._score_height(box_h, heights)
        c_inactivity = (min(1.0, (t - ps.still_since) / max(self.inactivity_threshold, 1))
                        if ps.still_since is not None else 0.0)
        c_context = 0.0 if surface != 'floor' else 0.8
        conf = (self.w_posture * c_posture + self.w_velocity * c_velocity + self.w_height * c_height
                + self.w_inactivity * c_inactivity + self.w_context * c_context)

        is_fall = self._update_state(ps, t, lying, upright, surface,
                                     FILE_CONFIRM_SECONDS if is_file else FALL_CONFIRM_SECONDS)

        seated = False
        if kp['knee_mid'] is not None:
            torso = max(1.0, abs(hip_y - kp['shoulder_mid'][1]))
            ps.seated_history.append(abs(kp['knee_mid'][1] - hip_y) / torso < SEATED_HIP_KNEE_RATIO)
            seated = sum(ps.seated_history) >= len(ps.seated_history) / 2.0

        activity = self._classify(angle, drop, surface, conf, c_posture, seated)
        if is_fall:
            activity = 'fallen'
        elif ps.state == 'POSSIBLE_FALL':
            activity = 'possible_fall'

        result.activity = activity
        result.is_fall = is_fall
        result.body_angle = round(angle, 1)
        result.velocity = round(drop, 4)
        result.conf_posture = round(c_posture, 3)
        result.conf_velocity = round(c_velocity, 3)
        result.conf_height = round(c_height, 3)
        result.conf_inactivity = round(c_inactivity, 3)
        result.conf_context = round(c_context, 3)
        result.confidence = round(max(0.0, min(1.0, conf)), 3)
        result.context_surface = surface
        result.detected_objects = list(self._context.keys())
        result.persons = [{'track_id': 1, 'posture': activity, 'status': activity,
                           'fall_score': result.confidence, 'surface': surface,
                           'is_resting': surface != 'floor',
                           'stage': 5 if is_fall else (3 if activity == 'possible_fall' else 0)}]
        result.annotated_frame = self._annotate(frame.copy(), kp, result, person_box, self._context, w, h)
        self._last_result = result
        return result

    def _update_state(self, ps, t, lying, upright, surface, confirm_seconds) -> bool:
        if ps.state == 'FALL_CONFIRMED':
            if upright:
                ps.upright_since = ps.upright_since if ps.upright_since is not None else t
                if t - ps.upright_since >= RECOVERY_SECONDS:
                    ps.state, ps.lying_since, ps.last_drop_t, ps.upright_since = 'NORMAL', None, None, None
            else:
                ps.upright_since = None
            return ps.state == 'FALL_CONFIRMED'

        if surface != 'floor':
            ps.state, ps.lying_since, ps.last_drop_t = 'NORMAL', None, None
            return False

        if ps.state == 'NORMAL':
            recent_drop = ps.last_drop_t is not None and t - ps.last_drop_t <= DROP_MEMORY
            if lying and recent_drop:
                ps.state, ps.lying_since, ps.last_lying_t = 'POSSIBLE_FALL', t, t
                logger.info("t=%.2fs POSSIBLE_FALL", t)
        elif ps.state == 'POSSIBLE_FALL':
            if lying:
                ps.last_lying_t = t
                if t - ps.lying_since >= confirm_seconds:
                    ps.state = 'FALL_CONFIRMED'
                    logger.warning("t=%.2fs FALL CONFIRMED", t)
            elif t - ps.last_lying_t > GRACE_SECONDS:
                ps.state, ps.lying_since, ps.last_drop_t = 'NORMAL', None, None
        return ps.state == 'FALL_CONFIRMED'

    def _handle_no_pose(self, frame, result, ps, t, is_file):
        """The pose model often loses people who are lying down, so do not forget a fall."""
        gone = t - ps.last_seen_t
        if ps.state == 'POSSIBLE_FALL' and gone <= 2.0:
            confirm = FILE_CONFIRM_SECONDS if is_file else FALL_CONFIRM_SECONDS
            if t - ps.lying_since >= confirm:
                ps.state = 'FALL_CONFIRMED'
                logger.warning("t=%.2fs FALL CONFIRMED (pose lost after drop)", t)
        elif ps.state == 'POSSIBLE_FALL' or (ps.state == 'FALL_CONFIRMED' and gone > POSE_LOST_TIMEOUT):
            ps.state, ps.lying_since, ps.last_drop_t = 'NORMAL', None, None

        if ps.state == 'FALL_CONFIRMED':
            result.activity, result.is_fall = 'fallen', True
            result.confidence = self._last_result.confidence if self._last_result else 0.6
        else:
            result.activity = 'possible_fall' if ps.state == 'POSSIBLE_FALL' else 'no_person'
        result.annotated_frame = self._annotate_empty(frame.copy())
        self._last_result = result
        return result

    def _run_pose(self, frame):
        if not self._pose_model: return None
        try:
            res = self._pose_model(frame, verbose=False, conf=0.25, imgsz=POSE_IMGSZ)[0]
            if res.boxes is None or not len(res.boxes): return None
            # Track the largest person (more stable than "most confident")
            xyxy = res.boxes.xyxy.cpu().numpy()
            i = int(np.argmax((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])))
            kps = res.keypoints.data[i].cpu().numpy()

            def mid(a, b):
                pts = [kps[j, :2] for j in (a, b) if kps[j, 2] >= KP_CONF]
                if not pts: return None
                m = np.mean(pts, axis=0)
                return (int(m[0]), int(m[1]))

            sm, hm = mid(L_SHOULDER, R_SHOULDER), mid(L_HIP, R_HIP)
            if sm is None or hm is None: return None
            return {'shoulder_mid': sm, 'hip_mid': hm, 'knee_mid': mid(L_KNEE, R_KNEE),
                    'box': tuple(int(v) for v in xyxy[i]), '_landmarks': kps}
        except Exception as e:
            logger.error("Pose error: %s", e)
            return None

    def _run_objects(self, frame):
        if not self._yolo: return {}
        try:
            res = self._yolo(frame, verbose=False, conf=0.4, imgsz=POSE_IMGSZ, classes=[57, 59])[0]
            ctx = {}
            for box in res.boxes:
                label = res.names[int(box.cls[0])]
                ctx.setdefault(label, []).append(tuple(map(int, box.xyxy[0])))
            return ctx
        except Exception as e:
            logger.error("Object detector error: %s", e)
            return {}

    def _surface(self, x, y) -> str:
        """Only a bed/couch directly under the hips suppresses a fall."""
        for name in ('bed', 'couch'):
            for x1, y1, x2, y2 in self._context.get(name, []):
                if x1 <= x <= x2 and y1 <= y <= y1 + SURFACE_DEPTH * (y2 - y1):
                    return name
        return 'floor'

    def _body_angle(self, kp):
        sm, hm = kp['shoulder_mid'], kp['hip_mid']
        return float(np.degrees(np.arctan2(abs(hm[1]-sm[1]), abs(hm[0]-sm[0]) + 1e-6)))

    def _score_posture(self, angle):
        if angle < 20: return 1.0
        if angle < 35: return 0.85
        if angle < 50: return 0.5
        if angle < 65: return 0.2
        return 0.0

    def _score_velocity(self, v):
        if v > 0.35: return 1.0
        if v > 0.20: return 0.7
        if v > 0.10: return 0.3
        return 0.0

    def _score_height(self, box_h, upright_heights):
        if not upright_heights: return 0.0
        drop = 1.0 - box_h / max(upright_heights)
        if drop > 0.40: return 1.0
        if drop > 0.25: return 0.6
        if drop > 0.10: return 0.2
        return 0.0

    def _classify(self, angle, velocity, surface, conf, c_posture, seated=False):
        if surface == 'bed': return 'sleeping'
        if surface == 'couch': return 'lying_down'
        if surface == 'chair': return 'sitting'
        if angle > 65:
            if seated: return 'sitting'
            return 'walking' if velocity > 0.04 else 'standing'
        if angle > 45: return 'bending'
        if angle > 30: return 'sitting'
        if c_posture > 0.5 and velocity < 0.02: return 'lying'
        return 'falling' if conf > 0.6 else 'unknown'

    def _annotate(self, frame, kp, result, person_box, context_boxes, w, h):
        kps = kp.get('_landmarks')
        if kps is not None:
            for a, b in POSE_CONNECTIONS:
                try:
                    if kps[a, 2] > 0.3 and kps[b, 2] > 0.3:
                        pa = (int(kps[a, 0]), int(kps[a, 1]))
                        pb = (int(kps[b, 0]), int(kps[b, 1]))
                        cv2.line(frame, pa, pb, (0,200,255), 2, cv2.LINE_AA)
                except: pass
            for lm in kps:
                try:
                    if lm[2] > 0.3:
                        cv2.circle(frame, (int(lm[0]), int(lm[1])), 4, (255,255,255), -1)
                except: pass

        if person_box:
            color = (0,0,255) if result.is_fall else (0,255,100)
            cv2.rectangle(frame, person_box[:2], person_box[2:], color, 2)

        for label, boxes in context_boxes.items():
            for box in boxes:
                cv2.rectangle(frame, box[:2], box[2:], (255,200,0), 1)
                cv2.putText(frame, label, (box[0], box[1]-4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,200,0), 1)

        overlay = frame.copy()
        cv2.rectangle(overlay, (0,0), (260,180), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
        color = (0,0,255) if result.is_fall else (0,255,150)
        for i, (text, col) in enumerate([
            (f"Activity : {result.activity.upper()}", color),
            (f"Confidence: {result.confidence:.0%}",  (200,200,200)),
            (f"Angle    : {result.body_angle:.1f} deg",(200,200,200)),
            (f"Drop     : {result.velocity:.3f}",      (200,200,200)),
            (f"Surface  : {result.context_surface}",   (200,200,200)),
            (f"FPS      : {self.fps:.1f}",              (150,150,150)),
        ]):
            cv2.putText(frame, text, (8, 22+i*26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)

        if result.is_fall:
            cv2.rectangle(frame, (0,0), (w,h), (0,0,255), 4)
            cv2.putText(frame, "!! FALL DETECTED !!", (w//2-140, h-20), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0,0,255), 2, cv2.LINE_AA)
        return frame

    def _annotate_empty(self, frame):
        cv2.putText(frame, "No person detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100,100,100), 1)
        return frame

    def release(self):
        pass