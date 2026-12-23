"""
Gesture Calibration and Visual Debugging Tool.

Hardware Constraint Note:
Rendering real-time diagnostic Heads-Up Display (HUD) overlays, trackbars, and probability bar gauges adds execution overhead to the image processing loop. As a result, this calibration utility runs at a slightly lower framerate than the production main.py script. Gesture swipes may feel slightly more sluggish here than in the final build.
"""

import os
import sys
import time
from collections import deque
import cv2
import joblib
import mediapipe as mp
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "gesture_model.pkl")
DEBOUNCE_COOLDOWN = 1.5
MIN_CONFIDENCE = 0.70
CONFIRM_FRAMES = 5

def extract_normalized_landmarks(landmarks):
    # Wrist (landmark 0) is used as the coordinate origin to achieve translation invariance,
    # ensuring spatial gesture features remain identical regardless of hand position in the camera frame.
    wrist = landmarks[0]
    normalized = []
    for lm in landmarks:
        normalized.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
    return normalized

def on_trackbar_change(val):
    # OpenCV cv2.createTrackbar requirement; state is read directly via cv2.getTrackbarPos in the loop.
    pass

def run_calibration():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model file not found at {MODEL_PATH}. Run src/train_model.py first.")
        sys.exit(1)

    model = joblib.load(MODEL_PATH)
    class_labels = model.classes_

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam (index 0). Connect a camera and retry.")
        sys.exit(1)

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    window_name = "Gesture Calibration & Debug HUD"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # Scale float threshold range (0.05 to 0.50) into integer slider positions (5 to 50)
    cv2.createTrackbar("Threshold x100", window_name, 25, 50, on_trackbar_change)

    wrist_buffer = deque(maxlen=15)
    gesture_streak = deque(maxlen=CONFIRM_FRAMES)
    last_action_time = 0.0
    last_triggered_action = "NONE"

    try:
        while cap.isOpened():
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            current_time = time.time()
            cooldown_elapsed = current_time - last_action_time
            debounce_locked = cooldown_elapsed < DEBOUNCE_COOLDOWN

            trackbar_val = cv2.getTrackbarPos("Threshold x100", window_name)
            swipe_threshold = max(0.05, trackbar_val / 100.0)

            predicted_gesture = "NONE"
            confidence_prob = 0.0
            delta_x = 0.0
            delta_y = 0.0

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                features = np.asarray(extract_normalized_landmarks(hand_landmarks.landmark), dtype=float).reshape(1, -1)
                probs = model.predict_proba(features)[0]
                max_idx = int(np.argmax(probs))
                confidence_prob = float(probs[max_idx])
                predicted_gesture = str(class_labels[max_idx]) if confidence_prob >= MIN_CONFIDENCE else "NONE"
                gesture_streak.append(predicted_gesture)
                confirmed = (
                    len(gesture_streak) == CONFIRM_FRAMES
                    and all(g == predicted_gesture for g in gesture_streak)
                )

                if confirmed and predicted_gesture == "OPEN":
                    wrist_landmark = hand_landmarks.landmark[0]
                    wrist_buffer.append((wrist_landmark.x, wrist_landmark.y))

                    if len(wrist_buffer) == 15:
                        delta_x = wrist_buffer[14][0] - wrist_buffer[0][0]
                        delta_y = wrist_buffer[14][1] - wrist_buffer[0][1]

                        if not debounce_locked:
                            if abs(delta_x) >= swipe_threshold:
                                direction = "SWIPE_LEFT" if delta_x < 0 else "SWIPE_RIGHT"
                                last_triggered_action = f"{direction} (dx={delta_x:.2f})"
                                last_action_time = current_time
                                wrist_buffer.clear()
                                gesture_streak.clear()
                            elif abs(delta_y) >= swipe_threshold:
                                direction = "SCROLL_UP" if delta_y < 0 else "SCROLL_DOWN"
                                last_triggered_action = f"{direction} (dy={delta_y:.2f})"
                                last_action_time = current_time
                                wrist_buffer.clear()
                                gesture_streak.clear()
                else:
                    if not debounce_locked and confirmed and predicted_gesture in ["SELECT", "BACK"]:
                        last_triggered_action = f"STATIC_{predicted_gesture}"
                        last_action_time = current_time
                        wrist_buffer.clear()
                        gesture_streak.clear()
                    elif predicted_gesture != "OPEN":
                        wrist_buffer.clear()
            else:
                wrist_buffer.clear()
                gesture_streak.clear()

            # HUD Panel background: semi-transparent composite rectangle calculation
            hud_bg = frame.copy()
            cv2.rectangle(hud_bg, (10, 10), (420, 240), (20, 20, 20), -1)
            cv2.addWeighted(hud_bg, 0.65, frame, 0.35, 0, frame)
            cv2.rectangle(frame, (10, 10), (420, 240), (0, 255, 255), 1)

            cv2.putText(frame, f"Gesture: {predicted_gesture}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Confidence: {confidence_prob * 100:.1f}%", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            # Confidence horizontal gauge bar fill width calculation
            bar_width = int(180 * confidence_prob)
            cv2.rectangle(frame, (230, 55), (410, 72), (50, 50, 50), -1)
            cv2.rectangle(frame, (230, 55), (230 + bar_width, 72), (0, 255, 0), -1)
            cv2.rectangle(frame, (230, 55), (410, 72), (255, 255, 255), 1)

            cv2.putText(frame, f"Buffer: {len(wrist_buffer)}/15 frames", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
            cv2.putText(frame, f"Delta X: {delta_x:+.4f} | Target: {swipe_threshold:.2f}", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

            # Visual indicator badge for 1.5s time.time() debounce lock state
            if debounce_locked:
                remaining_cooldown = DEBOUNCE_COOLDOWN - cooldown_elapsed
                status_text = f"DEBOUNCE LOCKED ({remaining_cooldown:.1f}s)"
                cv2.rectangle(frame, (20, 150), (400, 185), (0, 0, 200), -1)
                cv2.putText(frame, status_text, (30, 173), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            else:
                cv2.rectangle(frame, (20, 150), (400, 185), (0, 180, 0), -1)
                cv2.putText(frame, "DEBOUNCE OPEN (READY)", (30, 173), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.putText(frame, f"Last Action: {last_triggered_action}", (20, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

            cv2.imshow(window_name, frame)

            if (cv2.waitKey(1) & 0xFF) in (ord('q'), ord('Q'), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    run_calibration()
