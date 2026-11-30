# FallGuard AI — Healthcare Fall Detection Platform

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-3.0-green?style=flat-square)
![YOLOv8](https://img.shields.io/badge/YOLOv8-ultralytics-purple?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

A local-first AI healthcare monitoring platform for real-time fall detection, multi-camera ward supervision, automated alerting, and clinical event reporting.

---

## A. Project Overview

FallGuard AI monitors live webcam, USB/virtual camera (e.g., Iriun Webcam), IP/phone stream, or pre-recorded video feeds to detect human falls in real time while minimizing false positives from normal sitting, bending, or resting on furniture.

### Key Objectives
- Detect falls accurately using pose geometry, temporal stillness confirmation, and furniture context awareness.
- Alert caregivers immediately via live dashboard popups, browser notifications, offline text-to-speech voice alerts, email (SMTP), and SMS (Twilio).
- Provide role-based access control (`admin`, `caregiver`, `viewer`) for multi-user hospital or home care environments.

---

## B. Technology Stack

| Layer | Technologies Used |
|---|---|
| **Backend** | Python 3.11, Flask 3.0.0, Flask-Login 0.6.3, Flask-SocketIO 5.3.6 (`threading` mode), Werkzeug 3.0.1, python-dotenv 1.0.0 |
| **Database** | SQLite (`fallguard.db`) via Flask-SQLAlchemy 3.1.1 / SQLAlchemy 2.0.16 (supports `DATABASE_URL` override) |
| **AI / Computer Vision** | Ultralytics YOLOv8-Pose (`yolov8n-pose.pt`), Ultralytics YOLOv8n (`yolov8n.pt`), PyTorch, OpenCV 4.9.0.80, NumPy 1.26.0, ST-GCN++ (`stgcn_classifier.py` with heuristic fallback) |
| **Frontend** | Jinja2 templates, HTML5, CSS3 (`static/css/main.css`), Vanilla JavaScript (`static/js/main.js`), Socket.IO 4.7.2 client, Chart.js, FontAwesome 6.5.0 |
| **Alerts & Hardware** | `pyttsx3` 2.90 (offline voice alerts), `twilio` (SMS), Python `smtplib` (Email), `pygrabber` (Windows DirectShow camera names) |
| **Reporting & Exports** | Python `csv` (CSV export), `matplotlib` (`PdfPages` A4 vector PDF export; `weasyprint` optional) |

---

## C. Project Architecture

The Flask application factory (`create_app`) lives in `app/__init__.py` and is launched by `run.py`, which initializes `FallDetector`, `CameraService`, and `MultiCameraManager` and serves the web UI and Socket.IO stream on `http://localhost:5000`.

```text
FallGuard/
├── run.py                              # Application entry point & service startup
├── requirements.txt                    # Python dependencies
├── .env.example                        # Environment variable template
├── fallguard.db                        # SQLite database (auto-created on first run)
├── yolov8n-pose.pt                     # YOLOv8-Pose weights (posture estimation)
├── yolov8n.pt                          # YOLOv8n weights (furniture/context detection)
├── pose_landmarker.task                # Model file checked at startup by run.py
├── config/
│   └── settings.py                     # Development, Production, and Testing configs
├── app/
│   ├── __init__.py                     # Flask app factory, extensions, RBAC hooks
│   ├── models/
│   │   ├── database.py                 # DB initialization & default admin seeding
│   │   ├── user.py                     # User model & ROLES definitions
│   │   ├── event.py                    # Event & Alert models
│   │   ├── contact.py                  # EmergencyContact model
│   │   ├── settings_model.py           # UserSettings model
│   │   └── camera_node.py              # CameraNode model (multi-camera registry)
│   ├── routes/
│   │   ├── auth.py                     # /auth/login, /auth/signup, /auth/logout
│   │   ├── dashboard.py                # /, /monitor, /history, /about
│   │   ├── alerts.py                   # /alerts/, /alerts/resolve/<id>
│   │   ├── analytics.py                # /analytics/, /analytics/data
│   │   ├── central.py                  # /dashboard/central, /dashboard/registry, /api/nodes*
│   │   ├── settings.py                 # /settings/, /settings/save, /settings/contacts/*
│   │   └── api.py                      # REST API (camera, events, exports, reports, voice)
│   ├── services/
│   │   ├── fall_detector.py            # YOLOv8-Pose + YOLOv8n + ST-GCN++ fall detector
│   │   ├── camera_service.py           # Frame capture, MJPEG/SocketIO broadcast, clip trigger
│   │   ├── multi_camera_manager.py     # Parallel CameraService + FallDetector per node
│   │   ├── alert_service.py            # SMTP Email & Twilio SMS dispatch
│   │   ├── voice_alert.py              # Offline pyttsx3 voice alert worker
│   │   ├── video_clip_recorder.py      # Rolling buffer fall clip recorder
│   │   ├── report_service.py           # CSV & PDF report generation
│   │   ├── daily_report.py             # Daily & weekly HTML activity reports
│   │   ├── camera_discovery.py         # Local/USB/IP camera enumeration & resolution
│   │   └── detection/
│   │       ├── detection_config.py     # Runtime feature flags (object detector, skip frames)
│   │       └── stgcn_classifier.py     # ST-GCN++ classifier with heuristic fallback
│   └── utils/
│       └── authz.py                    # Viewer RBAC enforcement & 401/403 handlers
├── static/
│   ├── css/main.css                    # Application stylesheet (dark/light themes)
│   ├── js/main.js                      # Socket.IO client, alert modal, UI helpers
│   ├── clips/                          # Recorded fall video clips
│   ├── events/                         # Saved fall snapshot images
│   ├── exports/                        # Export directory
│   ├── reports/                        # Generated HTML reports
│   └── uploads/                        # Uploaded test videos
└── templates/
    ├── base.html                       # Sidebar layout, topbar, fall alert modal
    └── pages/
        ├── login.html
        ├── signup.html
        ├── monitor.html                # Live Monitoring Dashboard
        ├── alerts.html                 # Fall Alert History
        ├── history.html                # Full Event History
        ├── analytics.html              # Charts & Statistics
        ├── central_dashboard.html      # Multi-Camera Central View
        ├── camera_registry.html        # Camera Node Registry
        ├── settings.html               # Detection, Voice, Contacts, Reports
        ├── about.html                  # System Info
        └── 403.html                    # Access Denied page
```

---

## D. Features and Functionalities

- **Live Monitoring (`/monitor`):** Real-time annotated video stream over Socket.IO (`frame_update`), torso angle/velocity/surface telemetry, 5-factor confidence breakdown, Multi-Person Status panel, and source switching (Webcam / Iriun USB, Phone IP stream, or uploaded video file).
- **Fall Detection & Recovery:**
  - YOLOv8-Pose extracts body keypoints; torso angle is computed from shoulder-to-hip vectors to prevent seated false positives.
  - Temporal confirmation (`FALL_CONFIRM_SECONDS`) + stillness check (`FALL_STILLNESS_VELOCITY`) + YOLOv8n bed/couch/chair overlap suppression.
  - Upright torso recovery (`angle >= 45°`) and alert acknowledgement/resolution (`/alerts/resolve/<id>`) immediately clear active fall state on the detector and UI.
- **Fall Alert History (`/alerts/`):** Lists fall events with confidence breakdown, snapshot preview, CSV export, and one-click **Resolve**.
- **Event History (`/history`):** Filterable, paginated log of all recorded events with **Export CSV** (`/api/export/csv`) and **PDF Report** (`/api/export/pdf`).
- **Analytics (`/analytics/`):** 7-day fall trend chart, activity distribution chart, and summary metrics via Chart.js.
- **Central View & Camera Registry (`/dashboard/central`, `/dashboard/registry`):** Manage and monitor multiple local/IP camera nodes simultaneously.
- **Settings (`/settings/`):** Configure detection thresholds, alert channels (sound, browser notifications, email, SMS), emergency contacts, voice alert testing, pipeline toggles, and **Today's Report / Weekly Report** (HTML) or **Download Daily / Download Weekly** (PDF).

---

## E. User Roles and Access Control

Roles are defined in `app/models/user.py` (`User.ROLES`) and enforced server-side in `app/utils/authz.py` as well as in the UI (`templates/base.html`, `templates/pages/monitor.html`):

| Role | Permissions | Allowed Routes & Actions |
|---|---|---|
| **Admin (`admin`)** | Full access (`view`, `edit`, `delete`, `manage_users`, `export`, `settings`) | All pages, camera controls, alert resolution, reports, settings, and node management |
| **Caregiver (`caregiver`)** | Operational access (`view`, `edit`, `export`, `settings`) | Live Monitor, Alerts, History, Analytics, Central View, Camera Registry, Settings, and exports |
| **Viewer (`viewer`)** | Read-only dashboard access (`view`) | Restricted exclusively to `/monitor` (Live Monitoring Dashboard) in read-only mode and read-only dashboard telemetry (`GET /api/camera/status`, `GET /api/events`, `GET /api/detection/status`, `GET /api/detection/persons`). All other pages return `403 Forbidden` (`403.html`), and all write/restricted API requests return `403` JSON. |

### Assigning Roles
- New registrations via `/auth/signup` are assigned `role='caregiver'` by default.
- The default seeded administrator account (`admin` / `admin123`) is created on first run in `app/models/database.py`.
- Because there is no separate user-management UI in Settings, an administrator can create or update a user's `role` (`'admin'`, `'caregiver'`, or `'viewer'`) directly in `fallguard.db` (`users.role`) or via a Python/Flask shell script using `User` and `db.session`.

---

## F. Installation and Local Setup

### 1. Create and Activate Virtual Environment
```powershell
python -m venv venv
# Windows (cmd):
venv\Scripts\activate.bat
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
# CPU-only PyTorch (or install CUDA build per requirements.txt):
pip install torch torchvision torchaudio
```

### 3. Configure Environment Variables
```powershell
copy .env.example .env
```
Edit `.env` to set `SECRET_KEY` and optional SMTP / Twilio credentials.

### 4. Run the Application
```powershell
python run.py
```
The SQLite database (`fallguard.db`) is initialized automatically on startup. Open **http://localhost:5000** in your browser.

---

## G. API Endpoints

| Method | Endpoint | Description | Viewer Access |
|---|---|---|---|
| `GET` | `/api/camera/status` | Current camera running state & FPS | Allowed |
| `GET` | `/api/events` | Paginated event list | Allowed |
| `GET` | `/api/detection/status` | Detector readiness & backend status | Allowed |
| `GET` | `/api/detection/persons` | Current tracked persons in frame | Allowed |
| `GET` | `/api/camera/scan` | Enumerate available local/USB cameras | Denied (`403`) |
| `POST` | `/api/camera/start` | Start camera capture | Denied (`403`) |
| `POST` | `/api/camera/stop` | Stop camera capture | Denied (`403`) |
| `POST` | `/api/camera/switch` | Switch camera source | Denied (`403`) |
| `POST` | `/api/camera/upload` | Upload and process a video file | Denied (`403`) |
| `POST` | `/api/events/<event_id>/resolve` | Mark fall event resolved & reset detector | Denied (`403`) |
| `POST` | `/alerts/resolve/<event_id>` | Mark alert resolved & reset detector | Denied (`403`) |
| `GET` | `/api/export/csv` | Download events as CSV | Denied (`403`) |
| `GET` | `/api/export/pdf` | Download events as PDF | Denied (`403`) |
| `GET` | `/api/reports/daily` | View today's HTML report | Denied (`403`) |
| `GET` | `/api/reports/weekly` | View weekly HTML report | Denied (`403`) |
| `GET` | `/api/reports/download/daily` | Download daily report as PDF | Denied (`403`) |
| `GET` | `/api/reports/download/weekly` | Download weekly report as PDF | Denied (`403`) |
| `GET` | `/analytics/data` | JSON analytics data for charts | Denied (`403`) |
| `POST` | `/settings/save` | Save user & detector settings | Denied (`403`) |
| `POST/DELETE` | `/api/nodes*` | Manage multi-camera nodes | Denied (`403`) |

Unauthenticated requests to `/api/*` endpoints return `401 Unauthorized`.

---

## H. Database Structure

Defined in `app/models/`:
- **`users`**: `id`, `username`, `email`, `password_hash`, `full_name`, `role` (`admin` / `caregiver` / `viewer`), `is_active`, `phone`, `created_at`, `last_login`
- **`events`**: `id`, `event_id` (UUID), `user_id` (FK), `event_type`, `activity_label`, `is_fall`, `confidence_total`, `confidence_posture`, `confidence_velocity`, `confidence_height`, `confidence_inactivity`, `confidence_context`, `body_angle`, `velocity`, `detected_objects` (JSON), `image_path`, `is_resolved`, `resolved_at`, `timestamp`
- **`alerts`**: `id`, `event_id` (FK), `alert_type`, `status`, `recipient`, `sent_at`
- **`emergency_contacts`**: `id`, `user_id` (FK), `name`, `relationship`, `phone`, `email`, `notify_sms`, `notify_email`
- **`user_settings`**: `id`, `user_id` (FK), `confidence_threshold`, `alert_cooldown`, `inactivity_threshold`, `enable_sound`, `enable_browser_notif`, `enable_sms`, `enable_email`, `dark_mode`, `camera_index`
- **`camera_nodes`**: `id`, `name`, `location`, `stream_url`, `is_local`, `enabled`, `is_running`

---

## I. Troubleshooting

- **Virtual environment activation in Windows cmd:** Use `venv\Scripts\activate.bat` from the `FallGuard` root directory.
- **No webcam frames / virtual camera not listed:** Click **Scan** on the Live Monitor page (requires `pygrabber` on Windows for DirectShow device names).
- **PDF export issues:** PDF generation uses `matplotlib` (`PdfPages`) automatically when `weasyprint` is not installed.

---

## License

MIT — free for personal, academic, and commercial use.
