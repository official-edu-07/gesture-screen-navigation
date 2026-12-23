# Note: Spatial tracking performance may degrade or fail if hand motion exceeds the sampling rate of a standard 30fps 720p webcam, particularly under high-frequency flickering from fluorescent lab lighting.

import os
import time
import json
import mimetypes
import threading
import warnings
from collections import deque
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(BASE_DIR, "data", "gestures.csv")
MODEL_PATH = os.path.join(BASE_DIR, "gesture_model.pkl")
TEMPLATES_DIR = os.path.join(os.path.dirname(__file__), "templates")
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

DEBOUNCE_COOLDOWN = 1.5
SWIPE_THRESHOLD_X = 0.25
SWIPE_THRESHOLD_Y = 0.20


class GestureEngine:
    def __init__(self):
        self.lock = threading.Lock()
        self.cap = None
        self.is_running = True
        self.engine_active = False
        self.camera_state = "idle"
        self.latest_jpeg = None
        self.current_gesture = "NONE"
        self.current_confidence = 0.0
        self.last_action = "None"
        self.last_action_time = 0.0
        self.action_counter = 0
        self.recent_actions = deque(maxlen=8)
        self.fps = 0.0
        self.hand_detected = False
        
        # State machine for data collection
        self.is_recording = False
        self.target_label = "SELECT"
        self.memory_buffer = []
        self.total_saved = 0
        self.status_msg = "Ready"

        # Model Inference & Probabilities
        self.model = None
        self.confidences = {"SELECT": 0.0, "BACK": 0.0, "OPEN": 0.0, "NONE": 0.0}
        self.load_model()

        self.wrist_buffer = deque(maxlen=15)
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )

        # Generate initial standby frame so stream is never blank
        standby = self.generate_standby_frame("Camera paused — click Start")
        ret, buffer = cv2.imencode('.jpg', standby, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ret:
            self.latest_jpeg = buffer.tobytes()

    def load_model(self):
        if os.path.exists(MODEL_PATH):
            try:
                self.model = joblib.load(MODEL_PATH)
            except Exception as e:
                print(f"[WARN] Error loading model from {MODEL_PATH}: {e}")
                self.model = None
        else:
            self.model = None

    def extract_normalized_landmarks(self, landmarks):
        wrist = landmarks[0]
        normalized = []
        for lm in landmarks:
            normalized.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
        return normalized

    def get_class_counts(self):
        counts = {"SELECT": 0, "BACK": 0, "OPEN": 0, "NONE": 0}
        if os.path.exists(DATA_PATH) and os.path.getsize(DATA_PATH) > 0:
            try:
                df = pd.read_csv(DATA_PATH, usecols=["label"])
                val_counts = df["label"].value_counts().to_dict()
                for k, v in val_counts.items():
                    counts[str(k).upper()] = int(v)
            except Exception:
                pass
        return counts

    def train_model_live(self):
        if not os.path.exists(DATA_PATH) or os.path.getsize(DATA_PATH) == 0:
            return False, 0.0, "Dataset gestures.csv is empty or not found."

        try:
            dataset = pd.read_csv(DATA_PATH)
            if "label" not in dataset.columns or len(dataset) < 10:
                return False, 0.0, "Need at least 10 samples to train."

            features = dataset.drop("label", axis=1)
            labels = dataset["label"]

            unique_classes = labels.nunique()
            if unique_classes < 2:
                return False, 0.0, "Need at least 2 distinct classes to train."

            strat = labels if labels.value_counts().min() > 1 else None
            x_train, x_test, y_train, y_test = train_test_split(
                features, labels, test_size=0.2, random_state=42, stratify=strat
            )

            classifier = RandomForestClassifier(n_estimators=100, random_state=42)
            classifier.fit(x_train, y_train)

            predictions = classifier.predict(x_test)
            accuracy = float(accuracy_score(y_test, predictions))

            joblib.dump(classifier, MODEL_PATH)
            with self.lock:
                self.model = classifier
                self.status_msg = f"Model retrained ({accuracy * 100:.1f}%)"

            return True, accuracy, ""
        except Exception as e:
            return False, 0.0, str(e)

    def set_state(self, action, label=None):
        with self.lock:
            if label:
                self.target_label = label.upper()
                self.status_msg = f"Target: {self.target_label}"

            if action == "engine_start":
                self.engine_active = True
                self.camera_state = "loading"
                self.status_msg = "Starting camera..."
            elif action == "engine_stop":
                self.engine_active = False
                self.camera_state = "idle"
                self.hand_detected = False
                self.current_gesture = "NONE"
                self.current_confidence = 0.0
                self.fps = 0.0
                self.wrist_buffer.clear()
                self.status_msg = "Paused"
            elif action == "start":
                self.is_recording = True
                self.status_msg = f"Recording {self.target_label}"
            elif action == "stop":
                self.is_recording = False
                self.status_msg = f"Paused ({len(self.memory_buffer)} in buf)"
            elif action == "clear":
                discarded = len(self.memory_buffer)
                self.memory_buffer.clear()
                self.status_msg = f"Cleared {discarded} frames"
            elif action == "save":
                self.is_recording = False
                if self.memory_buffer:
                    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
                    file_exists = os.path.isfile(DATA_PATH) and os.path.getsize(DATA_PATH) > 0
                    with open(DATA_PATH, mode="a", newline="") as f:
                        import csv
                        writer = csv.writer(f)
                        if not file_exists:
                            writer.writerow([f"feature_{i}" for i in range(63)] + ["label"])
                        writer.writerows(self.memory_buffer)
                    count = len(self.memory_buffer)
                    self.total_saved += count
                    self.status_msg = f"Saved {count} frames to CSV"
                    self.memory_buffer.clear()
                else:
                    self.status_msg = "Buffer was empty"

    def get_stats(self):
        with self.lock:
            now = time.time()
            if not self.engine_active:
                state = "idle"
            elif self.model is None:
                state = "model_missing"
            elif self.camera_state == "loading":
                state = "loading"
            elif self.camera_state == "blocked":
                state = "camera_blocked"
            elif not self.hand_detected:
                state = "no_hand"
            else:
                state = "running"

            return {
                "state": state,
                "engine_active": self.engine_active,
                "model_loaded": self.model is not None,
                "camera_state": self.camera_state,
                "gesture": self.current_gesture,
                "confidence": round(self.current_confidence, 1),
                "action": self.last_action,
                "action_id": self.action_counter,
                "recent_actions": list(self.recent_actions),
                "cooldown": (now - self.last_action_time) < DEBOUNCE_COOLDOWN,
                "cooldown_remaining": max(0.0, round(DEBOUNCE_COOLDOWN - (now - self.last_action_time), 2)),
                "is_recording": self.is_recording,
                "target_label": self.target_label,
                "unsaved_frames": len(self.memory_buffer),
                "total_saved": self.total_saved,
                "status_msg": self.status_msg,
                "hand_detected": self.hand_detected,
                "fps": round(self.fps, 1),
                "confidences": self.confidences,
                "swipe_progress": len(self.wrist_buffer) / 15.0 if len(self.wrist_buffer) > 0 else 0.0,
                "class_counts": self.get_class_counts(),
            }

    def generate_standby_frame(self, message="Waiting for camera..."):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = (32, 16, 11)
        return frame

    def _encode_standby(self, message):
        standby = self.generate_standby_frame(message)
        ret, buffer = cv2.imencode('.jpg', standby, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ret:
            with self.lock:
                self.latest_jpeg = buffer.tobytes()

    def start_loop(self):
        prev_time = time.time()
        last_cam_attempt = 0.0

        while self.is_running:
            if not self.engine_active:
                if self.cap is not None:
                    self.cap.release()
                    self.cap = None
                self._encode_standby("Paused")
                time.sleep(0.15)
                continue

            if self.cap is None or not self.cap.isOpened():
                now = time.time()
                if now - last_cam_attempt > 2.0:
                    last_cam_attempt = now
                    with self.lock:
                        if self.camera_state != "blocked":
                            self.camera_state = "loading"
                    try:
                        if self.cap is not None:
                            self.cap.release()
                        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                        if not cap.isOpened():
                            cap = cv2.VideoCapture(0)
                        self.cap = cap
                    except Exception:
                        self.cap = None

                if self.cap is None or not self.cap.isOpened():
                    with self.lock:
                        self.camera_state = "blocked"
                        self.fps = 0.0
                    self._encode_standby("Camera unavailable")
                    time.sleep(0.2)
                    continue

            ret, frame = self.cap.read()
            if not ret:
                with self.lock:
                    self.camera_state = "blocked"
                    self.fps = 0.0
                self._encode_standby("Camera frame unavailable")
                time.sleep(0.1)
                continue

            with self.lock:
                self.camera_state = "ok"

            current_time = time.time()
            dt = current_time - prev_time
            prev_time = current_time
            if dt > 0:
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)

            detected = bool(results.multi_hand_landmarks)
            gesture = "NONE"
            action_triggered = None
            current_confidences = {"SELECT": 0.0, "BACK": 0.0, "OPEN": 0.0, "NONE": 0.0}

            if detected:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing.DrawingSpec(color=(0, 240, 255), thickness=2, circle_radius=3),
                        self.mp_drawing.DrawingSpec(color=(139, 92, 246), thickness=2)
                    )

                    features = self.extract_normalized_landmarks(hand_landmarks.landmark)

                    # State machine data collection
                    with self.lock:
                        if self.is_recording:
                            row = list(features) + [self.target_label]
                            self.memory_buffer.append(row)

                    # Model prediction & probabilities
                    if self.model is not None:
                        try:
                            gesture = self.model.predict([features])[0]
                            if hasattr(self.model, "predict_proba"):
                                probas = self.model.predict_proba([features])[0]
                                for cls, p in zip(self.model.classes_, probas):
                                    current_confidences[str(cls)] = round(float(p) * 100, 1)
                            else:
                                current_confidences[gesture] = 100.0
                        except Exception:
                            pass

                    # Temporal Gesture Swipe & Debounce Logic
                    cooldown = (current_time - self.last_action_time) < DEBOUNCE_COOLDOWN
                    if not cooldown:
                        if gesture == "SELECT":
                            action_triggered = "SELECT (Enter)"
                            self.last_action_time = current_time
                            self.action_counter += 1
                            self.wrist_buffer.clear()
                        elif gesture == "BACK":
                            action_triggered = "BACK (Esc)"
                            self.last_action_time = current_time
                            self.action_counter += 1
                            self.wrist_buffer.clear()
                        elif gesture == "OPEN":
                            wrist_pt = hand_landmarks.landmark[0]
                            self.wrist_buffer.append((wrist_pt.x, wrist_pt.y))
                            if len(self.wrist_buffer) == 15:
                                delta_x = self.wrist_buffer[14][0] - self.wrist_buffer[0][0]
                                delta_y = self.wrist_buffer[14][1] - self.wrist_buffer[0][1]
                                if delta_x < -SWIPE_THRESHOLD_X:
                                    action_triggered = "SWIPE LEFT (Alt+Left)"
                                    self.last_action_time = current_time
                                    self.action_counter += 1
                                    self.wrist_buffer.clear()
                                elif delta_x > SWIPE_THRESHOLD_X:
                                    action_triggered = "SWIPE RIGHT (Alt+Right)"
                                    self.last_action_time = current_time
                                    self.action_counter += 1
                                    self.wrist_buffer.clear()
                                elif delta_y < -SWIPE_THRESHOLD_Y:
                                    action_triggered = "SCROLL UP"
                                    self.last_action_time = current_time
                                    self.action_counter += 1
                                    self.wrist_buffer.clear()
                                elif delta_y > SWIPE_THRESHOLD_Y:
                                    action_triggered = "SCROLL DOWN"
                                    self.last_action_time = current_time
                                    self.action_counter += 1
                                    self.wrist_buffer.clear()
                    else:
                        if gesture != "OPEN":
                            self.wrist_buffer.clear()
            else:
                self.wrist_buffer.clear()

            with self.lock:
                self.hand_detected = detected
                self.current_gesture = gesture
                self.current_confidence = float(current_confidences.get(str(gesture), 0.0))
                self.confidences = current_confidences
                if action_triggered:
                    self.last_action = action_triggered
                    self.recent_actions.appendleft({
                        "id": self.action_counter,
                        "action": action_triggered,
                        "time": time.strftime("%H:%M:%S"),
                    })

            # Encode clean camera frame to JPEG (HUD is rendered in the dashboard)
            ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ret:
                with self.lock:
                    self.latest_jpeg = buffer.tobytes()

        if self.cap:
            self.cap.release()
        self.hands.close()

    def render_hud(self, frame, current_time):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 80), (10, 15, 26), -1)
        cv2.rectangle(overlay, (0, h - 35), (w, h), (10, 15, 26), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Line 1
        cv2.putText(frame, f"Gesture: {self.current_gesture}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 240, 255), 2)
        rec_text = "REC: ACTIVE" if self.is_recording else "REC: STANDBY"
        rec_color = (16, 185, 129) if self.is_recording else (244, 63, 94)
        cv2.putText(frame, rec_text, (280, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.70, rec_color, 2)
        
        # Line 2
        cooldown = (current_time - self.last_action_time) < DEBOUNCE_COOLDOWN
        cd_text = f"Action: {self.last_action}" + (" [COOLDOWN]" if cooldown else "")
        cv2.putText(frame, cd_text, (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (220, 220, 220), 2)
        cv2.putText(frame, f"Unsaved: {len(self.memory_buffer)}", (380, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (245, 158, 11), 2)

        # Bottom
        menu = "[A] Start | [T] Stop | [S] Save | [C] Clear | Live Glassmorphic Control Center"
        cv2.putText(frame, menu, (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (148, 163, 184), 1)


engine = GestureEngine()


class RequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Silence HTTP request polling noise from console
        return

    def _is_same_origin(self):
        sec_fetch = (self.headers.get("Sec-Fetch-Site") or "").lower()
        if sec_fetch and sec_fetch not in ("same-origin", "none"):
            return False
        host = (self.headers.get("Host") or "").lower()
        allowed_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if host and host not in allowed_hosts:
            return False
        origin = self.headers.get("Origin")
        if origin:
            from urllib.parse import urlparse
            parsed = urlparse(origin)
            if parsed.netloc.lower() not in allowed_hosts:
                return False
        return True

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            index_path = os.path.join(TEMPLATES_DIR, "index.html")
            if os.path.exists(index_path):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                with open(index_path, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"Template index.html not found.")

        elif self.path.startswith("/static/"):
            # Clean static file handler for CSS, JS, Assets
            rel_path = self.path[len("/static/"):]
            file_path = os.path.abspath(os.path.join(STATIC_DIR, rel_path))

            # Security path traversal check
            static_root = os.path.abspath(STATIC_DIR)
            try:
                in_static = os.path.commonpath([static_root, file_path]) == static_root
            except ValueError:
                in_static = False
            if not in_static:
                self.send_response(403)
                self.end_headers()
                return

            if os.path.exists(file_path) and os.path.isfile(file_path):
                content_type, _ = mimetypes.guess_type(file_path)
                if not content_type:
                    if file_path.endswith(".css"):
                        content_type = "text/css"
                    elif file_path.endswith(".js"):
                        content_type = "application/javascript"
                    else:
                        content_type = "application/octet-stream"

                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                with open(file_path, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.send_response(404)
                self.end_headers()

        elif self.path == "/video_feed":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache, private")
            self.end_headers()

            while engine.is_running:
                jpeg = engine.latest_jpeg
                if jpeg is not None:
                    try:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n\r\n")
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                        time.sleep(0.033)
                    except (BrokenPipeError, ConnectionResetError):
                        break
                else:
                    time.sleep(0.05)

        elif self.path == "/api/stats":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            stats = engine.get_stats()
            self.wfile.write(json.dumps(stats).encode("utf-8"))

        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if not self._is_same_origin():
            self.send_response(403)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "Cross-site requests are blocked."}).encode("utf-8"))
            return

        if self.path == "/api/control":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            try:
                data = json.loads(body.decode("utf-8"))
                action = data.get("action")
                label = data.get("label")
                engine.set_state(action=action, label=label)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"success": True, "stats": engine.get_stats()}).encode("utf-8"))
            except Exception as e:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))

        elif self.path == "/api/train":
            success, acc, err = engine.train_model_live()
            self.send_response(200 if success else 400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"success": success, "accuracy": acc, "error": err}).encode("utf-8"))

        else:
            self.send_response(404)
            self.end_headers()


def run_server(port=8000):
    cam_thread = threading.Thread(target=engine.start_loop, daemon=True)
    cam_thread.start()

    server_address = ("127.0.0.1", port)
    class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
        daemon_threads = True

    httpd = ThreadedHTTPServer(server_address, RequestHandler)
    print("\n" + "=" * 68)
    print(" [ONLINE] Gesture Navigation Local Dashboard")
    print(f" URL: http://127.0.0.1:{port}")
    print("=" * 68 + "\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.is_running = False
        httpd.server_close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="GestureOS Live Control Center")
    parser.add_argument("--port", type=int, default=8000, help="Web server port (default: 8000)")
    args = parser.parse_args()
    run_server(port=args.port)
