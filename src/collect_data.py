# Note: Spatial tracking performance may degrade or fail if hand motion exceeds the sampling rate of a standard 30fps 720p webcam, particularly under high-frequency flickering from fluorescent lab lighting.

import os
import csv
import time
import argparse
import cv2
import mediapipe as mp
import numpy as np

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "gestures.csv")
VALID_LABELS = ("SELECT", "BACK", "OPEN", "NONE")


def extract_normalized_landmarks(landmarks):
    # Wrist (landmark 0) is used as the coordinate origin to achieve translation invariance,
    # ensuring spatial gesture features remain identical regardless of hand position in the camera frame.
    wrist = landmarks[0]
    normalized = []
    for lm in landmarks:
        normalized.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
    return normalized


def save_buffer_to_csv(memory_buffer, data_path=DATA_PATH):
    """
    Appends the memory buffer rows to gestures.csv.
    Initializes header if the file does not exist or is empty.
    Returns the number of rows written.
    """
    if not memory_buffer:
        return 0

    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    file_exists = os.path.isfile(data_path) and os.path.getsize(data_path) > 0

    with open(data_path, mode="a", newline="") as csv_file:
        writer = csv.writer(csv_file)
        if not file_exists:
            header = [f"feature_{i}" for i in range(63)] + ["label", "session"]
            writer.writerow(header)
        writer.writerows(memory_buffer)
        csv_file.flush()

    return len(memory_buffer)


def draw_hud(frame, current_label, is_recording, unsaved_count, status_message=""):
    """
    Renders high-contrast visual HUD displaying:
    - Target label
    - Recording status (Green if active, Red if stopped)
    - Unsaved frames in buffer
    - Key bindings menu: [A] Start | [T] Stop | [S] Save | [C] Clear | [Q] Quit
    """
    h, w = frame.shape[:2]

    # Semi-transparent overlay panels for crisp readability under fluorescent lighting
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 85), (20, 20, 20), -1)
    cv2.rectangle(overlay, (0, h - 42), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)

    # Top HUD - Line 1: Target Label and Recording Status
    label_text = f"Label: {current_label}"
    cv2.putText(frame, label_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    rec_status_text = "Recording: ACTIVE" if is_recording else "Recording: STOPPED"
    rec_color = (0, 255, 0) if is_recording else (0, 0, 255)  # Green for True, Red for False
    cv2.putText(frame, rec_status_text, (260, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, rec_color, 2)

    # Top HUD - Line 2: Unsaved Frames and Status Message
    buffer_text = f"Unsaved Frames: {unsaved_count}"
    buffer_color = (0, 255, 255) if unsaved_count > 0 else (180, 180, 180)
    cv2.putText(frame, buffer_text, (15, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.70, buffer_color, 2)

    if status_message:
        cv2.putText(frame, status_message, (340, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 200, 255), 2)

    # Bottom HUD: Key Bindings Menu
    menu_text = "[A] Start  |  [T] Stop  |  [S] Save  |  [C] Clear  |  [Q] Quit  |  [1-4] Label"
    cv2.putText(frame, menu_text, (15, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)


def collect_data(default_label="SELECT", camera_id=0, session_id=None):
    if default_label not in VALID_LABELS:
        raise ValueError(f"Invalid label '{default_label}'. Choose from: {', '.join(VALID_LABELS)}")
    session_id = session_id or time.strftime("%Y%m%d_%H%M%S")
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open webcam index {camera_id}.")
        return

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    current_label = default_label
    is_recording = False
    memory_buffer = []
    total_saved_session = 0
    status_message = "Ready"

    label_shortcuts = {
        ord('1'): "SELECT",
        ord('2'): "BACK",
        ord('3'): "OPEN",
        ord('4'): "NONE",
    }

    print("=" * 65)
    print(" Gesture Data Collector - Decoupled State Machine")
    print("=" * 65)
    print("  [A] Start : Activate recording to memory buffer")
    print("  [T] Stop  : Pause recording, keep buffer in memory")
    print("  [S] Save  : Commit buffer to gestures.csv and clear")
    print("  [C] Clear : Discard buffer contents without saving")
    print("  [Q] Quit  : Exit data collection")
    print("  [1-4]     : Switch label (1:SELECT, 2:BACK, 3:OPEN, 4:NONE)")
    print("=" * 65)
    print(f"Session: {session_id} | Target Label: {current_label} | Destination: {DATA_PATH}\n")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Camera frame capture failed or stream ended.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            hand_detected = bool(results.multi_hand_landmarks)

            if hand_detected:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    if is_recording:
                        features = extract_normalized_landmarks(hand_landmarks.landmark)
                        features.extend([current_label, session_id])
                        memory_buffer.append(features)

            # Draw HUD overlay
            draw_hud(
                frame=frame,
                current_label=current_label,
                is_recording=is_recording,
                unsaved_count=len(memory_buffer),
                status_message=status_message
            )

            cv2.imshow("Gesture Data Collection", frame)

            key = cv2.waitKey(1) & 0xFF

            # State Machine Transitions
            if key in (ord('a'), ord('A')):
                # [A] Start: Sets is_recording = True
                is_recording = True
                status_message = "REC Active"
                print(f"[START] Recording started for label '{current_label}'.")

            elif key in (ord('t'), ord('T')):
                # [T] Stop: Sets is_recording = False but keeps data in memory
                is_recording = False
                status_message = f"Stopped ({len(memory_buffer)} in buf)"
                print(f"[STOP] Recording stopped. {len(memory_buffer)} unsaved frames retained in memory.")

            elif key in (ord('s'), ord('S')):
                # [S] Save: Writes current memory buffer to CSV (append mode), clears buffer, ensures is_recording = False
                is_recording = False
                saved_count = save_buffer_to_csv(memory_buffer, DATA_PATH)
                if saved_count > 0:
                    total_saved_session += saved_count
                    status_message = f"Saved {saved_count} frames"
                    print(f"[SAVE] Successfully appended {saved_count} frames to {DATA_PATH} (Session total: {total_saved_session}).")
                else:
                    status_message = "Buffer was empty"
                    print("[SAVE] Memory buffer is empty. Nothing written to disk.")
                memory_buffer.clear()

            elif key in (ord('c'), ord('C')):
                # [C] Clear: Empties memory buffer without saving anything
                discarded_count = len(memory_buffer)
                memory_buffer.clear()
                status_message = f"Dumped {discarded_count} frames"
                print(f"[CLEAR] Discarded {discarded_count} corrupted frames from memory buffer.")

            elif key in (ord('q'), ord('Q'), 27):
                # [Q] Quit / ESC: Exits script cleanly
                if memory_buffer:
                    print(f"[QUIT] Exiting. Discarded {len(memory_buffer)} unsaved frames from memory.")
                else:
                    print("[QUIT] Exiting data collection cleanly.")
                break

            elif key in label_shortcuts:
                current_label = label_shortcuts[key]
                status_message = f"Label -> {current_label}"
                print(f"[LABEL] Active target label changed to: {current_label}")
    except KeyboardInterrupt:
        print("[QUIT] Interrupted; exiting cleanly.")
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect hand gesture landmark data with decoupled state machine.")
    parser.add_argument(
        "--label",
        type=str.upper,
        default="SELECT",
        choices=VALID_LABELS,
        help="Initial target label for data collection (SELECT, BACK, OPEN, NONE)"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0)"
    )
    parser.add_argument(
        "--session",
        type=str,
        default=None,
        help="Recording session ID for leak-free train/test splitting (default: timestamp)"
    )
    args = parser.parse_args()
    collect_data(default_label=args.label, camera_id=args.camera, session_id=args.session)
