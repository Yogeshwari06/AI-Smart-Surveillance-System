from flask import Flask, Response, jsonify
import cv2
from ultralytics import YOLO
import os
import time
import math

app = Flask(__name__)

# Load YOLO model
model = YOLO(os.path.join(os.path.dirname(__file__), 'yolov8n.pt'))

# Video path
VIDEO_PATH = os.path.join(os.path.dirname(__file__), 'videos', 'sample.mp4')

# Tracking and alerting
TRACKERS = {}
NEXT_TRACKER_ID = 1
ALERTS = []
MAX_TRACK_DISTANCE = 80
LOW_LOITER_SECONDS = 5.0
MEDIUM_LOITER_SECONDS = 10.0
HIGH_LOITER_SECONDS = 20.0
ALERT_THROTTLE_SECONDS = 15.0
MAX_ALERTS = 10
CAMERA_ID = 'CAM_001'


def current_timestamp():
    return time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())


def euclidean_distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def get_risk_level(duration):
    if duration >= HIGH_LOITER_SECONDS:
        return 'HIGH'
    elif duration >= MEDIUM_LOITER_SECONDS:
        return 'MEDIUM'
    elif duration >= LOW_LOITER_SECONDS:
        return 'LOW'
    return None


def create_alert(tracker_id, risk_level, reason):
    global ALERTS
    alert = {
        'camera_id': CAMERA_ID,
        'timestamp': current_timestamp(),
        'risk_level': risk_level,
        'reason': reason,
        'tracker_id': tracker_id,
    }
    ALERTS.append(alert)
    if len(ALERTS) > MAX_ALERTS:
        ALERTS.pop(0)  # Remove oldest
    return alert


def update_trackers(detections):
    global NEXT_TRACKER_ID, TRACKERS
    now = time.time()
    updated = {}
    used_indices = set()

    for tracker_id, tracker in TRACKERS.items():
        best_match = None
        best_distance = None

        for idx, detection in enumerate(detections):
            if idx in used_indices:
                continue
            distance = euclidean_distance(tracker['centroid'], detection['centroid'])
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_match = idx

        if best_match is not None and best_distance is not None and best_distance < MAX_TRACK_DISTANCE:
            detection = detections[best_match]
            used_indices.add(best_match)

            tracker['centroid'] = detection['centroid']
            tracker['bbox'] = detection['bbox']
            tracker['last_seen'] = now

            # Check for loitering alert with throttling
            duration = now - tracker['first_seen']
            current_risk = get_risk_level(duration)
            if current_risk and current_risk != tracker.get('last_alerted_risk'):
                if now - tracker.get('last_alert_time', 0) >= ALERT_THROTTLE_SECONDS:
                    create_alert(tracker_id, current_risk, 'Loitering detected')
                    tracker['last_alert_time'] = now
                    tracker['last_alerted_risk'] = current_risk

            updated[tracker_id] = tracker

    for idx, detection in enumerate(detections):
        if idx in used_indices:
            continue
        tracker = {
            'id': NEXT_TRACKER_ID,
            'centroid': detection['centroid'],
            'bbox': detection['bbox'],
            'first_seen': now,
            'last_seen': now,
            'last_alert_time': 0,
            'last_alerted_risk': None,
        }
        updated[NEXT_TRACKER_ID] = tracker
        NEXT_TRACKER_ID += 1

    TRACKERS = {
        tid: tracker for tid, tracker in updated.items()
        if now - tracker['last_seen'] < 5.0
    }

    return TRACKERS


def parse_persons(results):
    persons = []
    if len(results) == 0:
        return persons

    for box in results[0].boxes:
        try:
            cls = int(box.cls[0].item())
        except Exception:
            cls = int(box.cls[0])
        if cls != 0:
            continue

        xyxy = box.xyxy[0]
        if hasattr(xyxy, 'cpu'):
            xyxy = xyxy.cpu().numpy()
        x1, y1, x2, y2 = map(int, xyxy.tolist())
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        persons.append({
            'bbox': (x1, y1, x2, y2),
            'centroid': (cx, cy),
        })
    return persons


def draw_alerts(frame, trackers):
    for tracker in trackers.values():
        x1, y1, x2, y2 = tracker['bbox']
        risk = tracker.get('last_alerted_risk')
        if risk == 'HIGH':
            color = (0, 0, 255)  # Red
        elif risk == 'MEDIUM':
            color = (0, 165, 255)  # Orange
        elif risk == 'LOW':
            color = (0, 255, 255)  # Yellow
        else:
            color = (0, 255, 0)  # Green
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f'ID {tracker["id"]}'
        if risk:
            label += f' {risk}'
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if risk:
            cv2.putText(frame, 'LOITERING DETECTED', (x1, y2 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def generate_frames():
    cap = cv2.VideoCapture(VIDEO_PATH)

    while True:
        success, frame = cap.read()

        if not success:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            success, frame = cap.read()
            if not success:
                print('Failed to restart video')
                break

        print('Reading frame')
        results = model(frame)
        detections = parse_persons(results)
        trackers = update_trackers(detections)

        annotated_frame = frame.copy()
        draw_alerts(annotated_frame, trackers)

        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        if not ret:
            print('Frame encode failed, skipping frame')
            continue

        frame_bytes = buffer.tobytes()

        print('Streaming frame')
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' +
               frame_bytes +
               b'\r\n')


@app.route('/video_feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/alerts')
def alerts():
    return jsonify(ALERTS)


@app.route('/status')
def status():
    return jsonify({
        'active_cameras': 1,
        'alert_count': len(ALERTS),
        'system_status': 'ACTIVE'
    })


@app.route('/')
def home():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Smart Surveillance Dashboard</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

                @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Orbitron:wght@500;700;900&display=swap');

        :root {
            color-scheme: dark;
            font-family: 'Inter', 'Orbitron', 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
            font-synthesis: none;
            --panel-bg: rgba(12, 18, 42, 0.94);
            --panel-border: rgba(255,255,255,0.09);
            --text-soft: rgba(237, 242, 255, 0.72);
            --accent-cool: #7c93ff;
            --accent-warm: #ff5f6d;
        }

        body {
            min-height: 100vh;
            background: radial-gradient(circle at top left, rgba(92, 122, 255, 0.16), transparent 24%),
                        radial-gradient(circle at bottom right, rgba(255, 80, 130, 0.12), transparent 20%),
                        linear-gradient(135deg, #05070f 0%, #0f1427 100%);
            color: #edf2ff;
            overflow-x: hidden;
        }

        .dashboard {
            display: grid;
            grid-template-columns: 1.8fr 1fr;
            gap: 24px;
            min-height: 100vh;
            padding: 24px;
        }

        header {
            grid-column: 1 / -1;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 16px;
            padding: 24px 32px;
            border-radius: 24px;
            background: rgba(14, 18, 42, 0.90);
            border: 1px solid rgba(255,255,255,0.08);
            box-shadow: 0 24px 64px rgba(0, 0, 0, 0.28);
            backdrop-filter: blur(18px);
        }

        .brand {
            display: grid;
            gap: 10px;
        }

        .brand h1 {
            font-size: clamp(2rem, 3vw, 2.6rem);
            letter-spacing: -0.04em;
            text-transform: uppercase;
            font-weight: 800;
            color: #ffffff;
        }

        .brand p {
            color: rgba(237, 242, 255, 0.74);
            font-size: 0.98rem;
            line-height: 1.5;
        }

        .header-meta {
            display: flex;
            gap: 16px;
            align-items: center;
            flex-wrap: wrap;
        }

        .header-meta .box {
            display: grid;
            gap: 6px;
            padding: 12px 16px;
            border-radius: 18px;
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.10);
            min-width: 160px;
            box-shadow: inset 0 0 0 1px rgba(255,255,255,0.02);
        }

        .header-meta .box span {
            color: var(--text-soft);
            font-size: 0.88rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        .header-meta .box strong {
            font-size: 1.05rem;
            letter-spacing: 0.08em;
            color: #ffffff;
        }

        .live-pill {
            display: inline-flex;
            align-items: center;
            gap: 10px;
            color: #ff6b73;
            font-weight: 700;
            letter-spacing: 0.08em;
        }

        .live-pill::before {
            content: '';
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background: #ff3d48;
            box-shadow: 0 0 16px rgba(255, 61, 72, 0.5);
            animation: pulse 1.6s ease-out infinite;
        }

        @keyframes pulse {
            0% { transform: scale(0.9); opacity: 0.85; }
            70% { transform: scale(1.3); opacity: 0; }
            100% { transform: scale(1.5); opacity: 0; }
        }

        .main-content {
            display: grid;
            grid-template-columns: 1.8fr 1fr;
            gap: 24px;
        }

        .panel {
            border-radius: 24px;
            background: var(--panel-bg);
            border: 1px solid var(--panel-border);
            box-shadow: 0 28px 80px rgba(0, 0, 0, 0.30);
            padding: 20px;
            backdrop-filter: blur(20px);
        }

        .panel h2 {
            font-size: 1.3rem;
            margin-bottom: 14px;
            color: #c7d2ff;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }

        .video-panel {
            display: grid;
            gap: 18px;
        }

        .status-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
        }

        .pill {
            display: inline-flex;
            align-items: center;
            gap: 10px;
            padding: 10px 14px;
            border-radius: 999px;
            background: rgba(255,255,255,0.06);
            color: #f7f9ff;
            font-size: 0.95rem;
            border: 1px solid rgba(255,255,255,0.10);
        }

        #videoStream {
            width: 100%;
            min-height: 520px;
            border-radius: 22px;
            border: 1px solid rgba(102, 126, 234, 0.35);
            box-shadow: 0 18px 60px rgba(0, 0, 0, 0.35);
        }

        .alerts-panel {
            display: grid;
            gap: 18px;
            max-height: calc(100vh - 180px);
            overflow: hidden;
        }

.alert-list {
            display: grid;
            gap: 10px;
            max-height: calc(100vh - 280px);
            overflow-y: auto;
            padding-right: 6px;
        }

        .alert-card {
            display: grid;
            gap: 6px;
            padding: 12px 14px;
            border-radius: 18px;
            border-left: 4px solid;
            background: rgba(255,255,255,0.05);
            transition: transform 0.22s ease, box-shadow 0.22s ease, background 0.22s ease;
            cursor: pointer;
            box-shadow: 0 0 0 rgba(0,0,0,0);
            opacity: 0;
            transform: translateY(10px);
            animation: fadeInUp 0.4s ease forwards;
        }

        .alert-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 18px 36px rgba(0, 0, 0, 0.22);
            background: rgba(255,255,255,0.08);
        }

        .alert-card.high {
            border-left-color: #ff5f6d;
            background: rgba(255, 95, 109, 0.14);
            box-shadow: 0 0 28px rgba(255, 95, 109, 0.24);
        }

        .alert-card.medium {
            border-left-color: #ffac57;
            background: rgba(255, 172, 87, 0.14);
            box-shadow: 0 0 24px rgba(255, 172, 87, 0.18);
        }

        .alert-card.low {
            border-left-color: #ffe679;
            background: rgba(255, 230, 121, 0.14);
            box-shadow: 0 0 20px rgba(255, 230, 121, 0.16);
        }

        .alert-card .risk {
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            font-size: 0.82rem;
            color: #ffffff;
        }

        .alert-card .reason {
            font-size: 0.98rem;
            color: #f4f7ff;
            line-height: 1.35;
            font-weight: 500;
        }

        .alert-card .details {
            font-size: 0.84rem;
            color: rgba(237, 242, 255, 0.68);
            line-height: 1.45;
        }

        .alert-card .open-camera {
            align-self: start;
            max-width: fit-content;
            padding: 8px 12px;
            border-radius: 999px;
            border: 1px solid rgba(255,255,255,0.16);
            background: rgba(124, 147, 255, 0.14);
            color: #edf2ff;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            font-size: 0.78rem;
            cursor: pointer;
            transition: background 0.18s ease, transform 0.18s ease, box-shadow 0.18s ease;
        }

        .alert-card .open-camera:hover {
            background: rgba(124, 147, 255, 0.30);
            transform: translateY(-1px);
            box-shadow: 0 0 14px rgba(124, 147, 255, 0.24);
        }

        .footer-note {
            margin-top: 10px;
            color: rgba(237, 242, 255, 0.62);
            font-size: 0.88rem;
        }

        @keyframes fadeInUp {
            from { opacity: 0; transform: translateY(14px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @media (max-width: 1120px) {
            .dashboard {
                grid-template-columns: 1fr;
            }
            #videoStream {
                min-height: 420px;
            }
        }

        @media (max-width: 720px) {
            header {
                flex-direction: column;
                align-items: flex-start;
            }
            .header-meta {
                width: 100%;
                justify-content: space-between;
            }
            .main-content {
                gap: 16px;
            }
        }
    </style>
</head>
<body>
    <div class="dashboard">
        <header>
            <div class="brand">
                <h1>Smart Surveillance</h1>
                <p>Next-gen AI control room dashboard for live risk monitoring.</p>
            </div>
            <div class="header-meta">
                <div class="box">
                    <span>System Time</span>
                    <strong id="currentTime">00:00:00</strong>
                </div>
                <div class="box">
                    <span>System Status</span>
                    <strong><span class="live-pill">LIVE</span></strong>
                </div>
            </div>
        </header>

        <section class="panel video-panel">
            <div class="status-strip">
                <span class="pill">ACTIVE CAMERAS: <strong id="activeCameras">1</strong></span>
                <span class="pill">ALERT COUNT: <strong id="alertCount">0</strong></span>
            </div>
            <h2>Live CCTV Feed</h2>
            <img id="videoStream" src="/video_feed" alt="Live CCTV Feed" />
            <div class="footer-note">Tap an alert card to spotlight the live feed.</div>
        </section>

        <aside class="panel alerts-panel">
            <h2>Active Alerts</h2>
            <div class="alert-list" id="alertsContainer">
                <p style="text-align: center; opacity: 0.6;">No active alerts</p>
            </div>
        </aside>
    </div>

    <script>
        let alertsData = [];

        function updateStatus() {
            fetch('/status')
                .then(response => response.json())
                .then(data => {
                    document.getElementById('activeCameras').textContent = data.active_cameras;
                    document.getElementById('alertCount').textContent = data.alert_count;
                })
                .catch(error => console.error('Error fetching status:', error));
        }

        function updateAlerts() {
            fetch('/alerts')
                .then(response => response.json())
                .then(data => {
                    alertsData = data;
                    renderAlerts();
                    updateStatus();
                })
                .catch(error => console.error('Error fetching alerts:', error));
        }

        function renderAlerts() {
            const container = document.getElementById('alertsContainer');
            container.innerHTML = '';

            if (!alertsData.length) {
                container.innerHTML = '<p style="text-align: center; opacity: 0.6;">No active alerts</p>';
                return;
            }

            alertsData.forEach(alert => {
                const card = document.createElement('div');
                card.className = `alert-card ${alert.risk_level.toLowerCase()}`;

                card.innerHTML = `
                    <div class="risk">${alert.risk_level} RISK</div>
                    <div class="reason">Suspicious Activity Detected</div>
                    <div class="details">Camera: ${alert.camera_id} • ${alert.timestamp}</div>
                    <div class="details">Reason: ${alert.reason}</div>
                    <button class="open-camera">Open Camera</button>
                `;

                card.addEventListener('click', focusCamera);
                card.querySelector('.open-camera').addEventListener('click', event => {
                    event.stopPropagation();
                    focusCamera();
                });

                container.appendChild(card);
            });
        }

        function focusCamera() {
            document.getElementById('videoStream').scrollIntoView({ behavior: 'smooth', block: 'center' });
        }

        function updateClock() {
            const now = new Date();
            const timeString = now.toLocaleTimeString('en-US', { hour12: false });
            document.getElementById('currentTime').textContent = timeString;
        }

        updateAlerts();
        updateClock();
        setInterval(updateAlerts, 5000);
        setInterval(updateClock, 1000);
    </script>
</body>
</html>
    """


if __name__ == "__main__":
    app.run(debug=True)