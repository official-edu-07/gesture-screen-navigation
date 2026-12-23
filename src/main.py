# Note: Spatial tracking performance may degrade or fail if hand motion exceeds the sampling rate of a standard 30fps 720p webcam, particularly under high-frequency flickering from fluorescent lab lighting.

import os
import sys
import time
from collections import deque
import cv2
import joblib
import mediapipe as mp
import numpy as np
import pyautogui

pyautogui.FAILSAFE = True

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "gesture_model.pkl")
DEBOUNCE_COOLDOWN = 1.5
SWIPE_THRESHOLD_X = 0.25
SWIPE_THRESHOLD_Y = 0.20
MIN_CONFIDENCE = 0.70
CONFIRM_FRAMES = 5
SWIPE_WINDOW = 15

def is_cooldown_active(current_time, last_action_time, cooldown=DEBOUNCE_COOLDOWN):
    return (current_time - last_action_time) < cooldown

def detect_swipe(wrist_buffer, threshold_x=SWIPE_THRESHOLD_X, threshold_y=SWIPE_THRESHOLD_Y):
    if len(wrist_buffer) < SWIPE_WINDOW:
        return None
    delta_x = wrist_buffer[-1][0] - wrist_buffer[0][0]
    delta_y = wrist_buffer[-1][1] - wrist_buffer[0][1]
    if delta_x < -threshold_x:
        return "SWIPE_LEFT"
    if delta_x > threshold_x:
        return "SWIPE_RIGHT"
    if delta_y < -threshold_y:
        return "SCROLL_UP"
    if delta_y > threshold_y:
        return "SCROLL_DOWN"
    return None

def predict_with_confidence(model, features, min_confidence=MIN_CONFIDENCE):
    sample = np.asarray(features, dtype=float).reshape(1, -1)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(sample)[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        if conf >= min_confidence:
            return str(model.classes_[idx]), conf
        return "NONE", conf
    return str(model.predict(sample)[0]), 1.0

def extract_normalized_landmarks(landmarks):
    # Wrist (landmark 0) is used as the coordinate origin to achieve translation invariance,
    # ensuring spatial gesture features remain identical regardless of hand position in the camera frame.
    wrist = landmarks[0]
    normalized = []
    for lm in landmarks:
        normalized.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
    return normalized

def run_navigation():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model file not found at {MODEL_PATH}. Run src/train_model.py first or download the release model.")
        sys.exit(1)

    try:
        model = joblib.load(MODEL_PATH)
    except Exception as exc:
        print(f"[ERROR] Failed to load model at {MODEL_PATH}: {exc}")
        sys.exit(1)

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

    wrist_buffer = deque(maxlen=SWIPE_WINDOW)
    gesture_streak = deque(maxlen=CONFIRM_FRAMES)
    last_action_time = 0.0
    window_name = "Gesture Screen Navigation"

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Camera frame read failed; exiting.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)
            current_time = time.time()
            predicted_gesture = "NONE"
            confidence = 0.0

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                features = extract_normalized_landmarks(hand_landmarks.landmark)
                predicted_gesture, confidence = predict_with_confidence(model, features)
                gesture_streak.append(predicted_gesture)

                confirmed = (
                    len(gesture_streak) == CONFIRM_FRAMES
                    and all(g == predicted_gesture for g in gesture_streak)
                )
                cooldown_active = is_cooldown_active(current_time, last_action_time)

                if confirmed and predicted_gesture == "OPEN":
                    wrist_landmark = hand_landmarks.landmark[0]
                    wrist_buffer.append((wrist_landmark.x, wrist_landmark.y))
                elif predicted_gesture != "OPEN":
                    wrist_buffer.clear()

                if not cooldown_active and confirmed:
                    if predicted_gesture == "SELECT":
                        pyautogui.press('enter')
                        last_action_time = current_time
                        wrist_buffer.clear()
                        gesture_streak.clear()
                    elif predicted_gesture == "BACK":
                        pyautogui.press('esc')
                        last_action_time = current_time
                        wrist_buffer.clear()
                        gesture_streak.clear()
                    elif predicted_gesture == "OPEN":
                        swipe = detect_swipe(wrist_buffer)
                        if swipe == "SWIPE_LEFT":
                            pyautogui.hotkey('alt', 'left')
                        elif swipe == "SWIPE_RIGHT":
                            pyautogui.hotkey('alt', 'right')
                        elif swipe == "SCROLL_UP":
                            pyautogui.scroll(300)
                        elif swipe == "SCROLL_DOWN":
                            pyautogui.scroll(-300)
                        if swipe is not None:
                            last_action_time = current_time
                            wrist_buffer.clear()
                            gesture_streak.clear()
            else:
                wrist_buffer.clear()
                gesture_streak.clear()

            status = f"Gesture: {predicted_gesture} ({confidence:.2f})"
            if is_cooldown_active(current_time, last_action_time):
                status += " [COOLDOWN]"
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    except (KeyboardInterrupt, pyautogui.FailSafeException) as exc:
        print(f"[INFO] Stopped: {exc}")
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    run_navigation()
