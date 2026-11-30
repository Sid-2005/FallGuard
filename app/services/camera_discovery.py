"""FallGuard AI - generic local camera discovery and source resolution.

Ported from Vedu USB Project to add:
  • resolve_source()  — normalises any camera spec (index, 'dshow:1', URL, file path)
  • scan_cameras()    — probes local devices (DirectShow / MSMF on Windows, V4L2 on Linux)
    including Iriun Webcam USB when it shows up as a DirectShow device.
"""
from __future__ import annotations

import logging
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import cv2

logger = logging.getLogger(__name__)
IS_WINDOWS = sys.platform.startswith("win")
IS_LINUX = sys.platform.startswith("linux")
_NETWORK_SCHEMES = ("http://", "https://", "rtsp://", "rtmp://", "udp://", "tcp://")
_DEVICE_ID_RE = re.compile(r"^(dshow|msmf|v4l2|any):(\d+)$", re.IGNORECASE)
_scan_lock = threading.Lock()


def _backend_flag(name: str) -> int:
    table = {
        "dshow": getattr(cv2, "CAP_DSHOW", 700),
        "msmf": getattr(cv2, "CAP_MSMF", 1400),
        "v4l2": getattr(cv2, "CAP_V4L2", 200),
        "any": getattr(cv2, "CAP_ANY", 0),
    }
    return table.get((name or "").lower(), table["any"])


def default_device_backend() -> str:
    if IS_WINDOWS:
        return "dshow"
    if IS_LINUX:
        return "v4l2"
    return "any"


@dataclass
class ResolvedSource:
    cv_source: Any
    backend: int
    kind: str
    source_id: str
    backend_name: str = "any"


def resolve_source(spec: Any) -> ResolvedSource:
    """Normalise any camera specification into a ResolvedSource.

    Accepts:
      - int               → local device index
      - "0", "dshow:0"    → local device
      - "http://…", "rtsp://…" → IP/network stream
      - "/path/to/file"   → video file
      - dict with keys url / id / index+backend
    """
    if isinstance(spec, dict):
        if spec.get("url"):
            return resolve_source(spec["url"])
        if spec.get("id"):
            return resolve_source(spec["id"])
        if spec.get("index") is not None:
            b = str(spec.get("backend") or default_device_backend()).lower()
            return resolve_source(f"{b}:{int(spec['index'])}")
        raise ValueError("Unrecognised camera source dict")
    if isinstance(spec, bool):
        raise ValueError("Invalid camera source")
    if isinstance(spec, int):
        b = default_device_backend()
        return ResolvedSource(spec, _backend_flag(b), "device", f"{b}:{spec}", b)
    if not isinstance(spec, str):
        raise ValueError(f"Unsupported camera source type: {type(spec).__name__}")
    s = spec.strip()
    if not s:
        raise ValueError("Empty camera source")
    if s.lower().startswith("url:"):
        s = s[4:].strip()
    if s.isdigit():
        return resolve_source(int(s))
    m = _DEVICE_ID_RE.match(s)
    if m:
        b, idx = m.group(1).lower(), int(m.group(2))
        return ResolvedSource(idx, _backend_flag(b), "device", f"{b}:{idx}", b)
    if s.lower().startswith(_NETWORK_SCHEMES):
        return ResolvedSource(s, _backend_flag("any"), "ip", f"url:{s}", "any")
    return ResolvedSource(s, _backend_flag("any"), "file", s, "any")


_last_names_error: Optional[str] = None


def _names_from_pygrabber() -> Optional[List[str]]:
    """Return DirectShow device names via pygrabber (Windows only)."""
    global _last_names_error
    _last_names_error = None
    com_ready = False
    try:
        if IS_WINDOWS:
            try:
                import comtypes  # type: ignore
                comtypes.CoInitialize()
                com_ready = True
            except Exception:
                pass
            from pygrabber.dshow_graph import FilterGraph  # type: ignore
            return list(FilterGraph().get_input_devices())
    except Exception as e:
        _last_names_error = f"{type(e).__name__}: {e}"
        logger.debug("Camera name lookup failed: %s", _last_names_error)
    finally:
        if com_ready:
            try:
                import comtypes  # type: ignore
                comtypes.CoUninitialize()
            except Exception:
                pass
    return None


def _names_from_powershell() -> List[str]:
    """Fallback device enumeration via PowerShell WMI (Windows only)."""
    if not IS_WINDOWS:
        return []
    cmd = ("Get-CimInstance Win32_PnPEntity | "
           "Where-Object { $_.PNPClass -in 'Camera','Image' -and $_.Name } | "
           "Select-Object -ExpandProperty Name")
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
            capture_output=True, text=True, timeout=6,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
        return [ln.strip() for ln in out.splitlines() if ln.strip()]
    except Exception as e:
        logger.debug("PowerShell camera listing failed: %s", e)
        return []


def _probe_device(index: int, backend_name: str, budget_s: float = 1.2):
    """Open index with backend and attempt to grab one frame within budget_s seconds.

    Returns (opened, got_frame, width, height).
    Iriun Webcam USB appears as a normal DirectShow device (index 0, 1, etc.)
    so it is probed identically to any other camera.
    """
    cap = None
    try:
        cap = cv2.VideoCapture(index, _backend_flag(backend_name))
        if not cap.isOpened():
            return False, False, 0, 0
        deadline = time.time() + budget_s
        while time.time() < deadline:
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                h, w = frame.shape[:2]
                return True, True, int(w), int(h)
            time.sleep(0.08)
        return True, False, 0, 0
    except Exception as e:
        logger.debug("probe %s:%s failed: %s", backend_name, index, e)
        return False, False, 0, 0
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def scan_cameras(active_source_id: Optional[str] = None, max_index: int = 8) -> Dict[str, Any]:
    """Scan for all available local camera devices — including Iriun Webcam USB.

    Iriun registers itself as a standard DirectShow virtual camera on Windows
    (usually index 0 or 1 when the Iriun desktop app is running and the phone
    is connected via USB). It will appear in the results labelled with its
    DirectShow device name, e.g. "✓ Iriun Webcam 640×480 — Available".

    Returns a dict with keys:
      cameras      list of camera dicts
      recommended  id of the best pick
      busy         True if a scan is already running
      hints        list of user-friendly hint strings
      names_source "pygrabber" | "none"
      count        int
    """
    if not _scan_lock.acquire(blocking=False):
        return {"cameras": [], "recommended": None, "busy": True,
                "hints": ["A camera scan is already in progress."],
                "names_source": "none", "count": 0}
    try:
        backend = default_device_backend()
        names = _names_from_pygrabber() if IS_WINDOWS else None
        names_source = "pygrabber" if names is not None else "none"
        indices = list(range(len(names))) if names is not None else list(range(max_index))
        cameras: List[Dict[str, Any]] = []
        misses = 0

        for idx in indices:
            dev_id = f"{backend}:{idx}"
            in_use = active_source_id == dev_id if active_source_id else False
            if in_use:
                opened, got, w, h = True, True, 0, 0
            else:
                opened, got, w, h = _probe_device(idx, backend)

            if names is None and not opened:
                misses += 1
                if misses >= 2 and idx >= 1:
                    break
                continue
            if not got:
                # Only include devices that actually produce frames
                continue
            misses = 0
            raw_name = names[idx] if names and idx < len(names) else ""
            label = raw_name or f"Camera {idx + 1}"
            cameras.append({
                "id": dev_id,
                "backend": backend,
                "index": idx,
                "url": None,
                "name": raw_name or f"Camera {idx + 1}",
                "kind": "camera",
                "label": label,
                "working": True,
                "in_use": in_use,
                "width": w,
                "height": h,
                "note": "Currently in use" if in_use else "Available",
            })

        # On Windows, also probe MSMF only when DirectShow found nothing.
        # This avoids duplicating the same physical camera in the list while
        # still catching cameras exposed only through Media Foundation.
        if IS_WINDOWS and not cameras:
            for idx in range(max_index):
                if active_source_id == f"msmf:{idx}":
                    continue
                opened, got, w, h = _probe_device(idx, "msmf")
                if got:
                    cameras.append({
                        "id": f"msmf:{idx}", "backend": "msmf", "index": idx,
                        "url": None, "name": f"Camera {idx + 1}",
                        "kind": "camera", "label": f"Camera {idx + 1}",
                        "working": True, "in_use": False,
                        "width": w, "height": h, "note": "Available",
                    })

        cameras = cameras[:4]
        return {
            "cameras": cameras,
            "recommended": cameras[0]["id"] if cameras else None,
            "busy": False,
            "hints": ([] if cameras else ["No connected camera with a live video signal was found. "
                                          "If using Iriun Webcam, ensure the Iriun desktop app is "
                                          "running and your phone is connected via USB."]),
            "names_source": names_source,
            "names_error": _last_names_error,
            "count": len(cameras),
        }
    finally:
        _scan_lock.release()

