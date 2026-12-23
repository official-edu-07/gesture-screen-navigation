# Note: Spatial tracking performance may degrade or fail if hand motion exceeds the sampling rate of a standard 30fps 720p webcam, particularly under high-frequency flickering from fluorescent lab lighting.

import os
import csv
import numpy as np

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "gestures.csv")

def generate_base_pose(gesture_type):
    # Wrist is origin (0,0,0)
    wrist = [0.0, 0.0, 0.0]
    
    if gesture_type == "OPEN":
        # All fingers fully extended upwards
        thumb  = [[-0.10, -0.15, -0.02], [-0.20, -0.25, -0.04], [-0.30, -0.30, -0.05], [-0.35, -0.35, -0.06]]
        index  = [[-0.05, -0.15, -0.02], [-0.08, -0.30, -0.03], [-0.10, -0.42, -0.04], [-0.11, -0.52, -0.05]]
        middle = [[ 0.00, -0.16, -0.02], [ 0.00, -0.32, -0.03], [ 0.00, -0.45, -0.04], [ 0.00, -0.55, -0.05]]
        ring   = [[ 0.05, -0.15, -0.02], [ 0.08, -0.30, -0.03], [ 0.10, -0.42, -0.04], [ 0.11, -0.51, -0.05]]
        pinky  = [[ 0.10, -0.13, -0.02], [ 0.15, -0.25, -0.03], [ 0.18, -0.35, -0.04], [ 0.20, -0.43, -0.05]]
    
    elif gesture_type == "SELECT":
        # Index finger extended straight up, other fingers curled into palm
        thumb  = [[-0.05, -0.08, -0.02], [-0.08, -0.12, -0.03], [-0.06, -0.15, -0.04], [-0.04, -0.16, -0.05]]
        index  = [[-0.05, -0.15, -0.02], [-0.08, -0.30, -0.03], [-0.10, -0.42, -0.04], [-0.11, -0.52, -0.05]]
        middle = [[ 0.00, -0.14, -0.02], [ 0.01, -0.16, -0.05], [ 0.01, -0.12, -0.07], [ 0.00, -0.08, -0.08]]
        ring   = [[ 0.05, -0.13, -0.02], [ 0.06, -0.15, -0.05], [ 0.05, -0.11, -0.07], [ 0.04, -0.07, -0.08]]
        pinky  = [[ 0.10, -0.11, -0.02], [ 0.11, -0.13, -0.05], [ 0.10, -0.09, -0.07], [ 0.08, -0.06, -0.08]]
        
    elif gesture_type == "BACK":
        # Thumbs up / Fist: Thumb extended up, all four fingers curled down
        thumb  = [[-0.10, -0.15, -0.02], [-0.18, -0.28, -0.03], [-0.23, -0.38, -0.04], [-0.26, -0.45, -0.05]]
        index  = [[-0.05, -0.12, -0.02], [-0.04, -0.14, -0.05], [-0.03, -0.10, -0.07], [-0.02, -0.06, -0.08]]
        middle = [[ 0.00, -0.12, -0.02], [ 0.01, -0.14, -0.05], [ 0.01, -0.10, -0.07], [ 0.00, -0.06, -0.08]]
        ring   = [[ 0.05, -0.12, -0.02], [ 0.05, -0.14, -0.05], [ 0.04, -0.10, -0.07], [ 0.03, -0.06, -0.08]]
        pinky  = [[ 0.10, -0.10, -0.02], [ 0.09, -0.12, -0.05], [ 0.08, -0.08, -0.07], [ 0.07, -0.05, -0.08]]
        
    else:  # NONE
        # Neutral slightly relaxed hand
        thumb  = [[-0.08, -0.10, -0.02], [-0.14, -0.18, -0.03], [-0.18, -0.22, -0.04], [-0.20, -0.25, -0.05]]
        index  = [[-0.04, -0.12, -0.02], [-0.06, -0.22, -0.03], [-0.07, -0.28, -0.04], [-0.08, -0.32, -0.05]]
        middle = [[ 0.00, -0.13, -0.02], [ 0.00, -0.24, -0.03], [ 0.00, -0.30, -0.04], [ 0.00, -0.34, -0.05]]
        ring   = [[ 0.04, -0.12, -0.02], [ 0.06, -0.22, -0.03], [ 0.07, -0.28, -0.04], [ 0.08, -0.31, -0.05]]
        pinky  = [[ 0.08, -0.10, -0.02], [ 0.11, -0.18, -0.03], [ 0.13, -0.23, -0.04], [ 0.14, -0.26, -0.05]]
        
    landmarks = [wrist] + thumb + index + middle + ring + pinky
    flat_coords = []
    for lm in landmarks:
        flat_coords.extend(lm)
    return np.array(flat_coords)

def build_dataset(num_samples_per_class=300):
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    
    header = [f"feature_{i}" for i in range(63)] + ["label"]
    rows = [header]

    np.random.seed(42)
    gestures = ["SELECT", "BACK", "OPEN", "NONE"]

    for gesture in gestures:
        base_features = generate_base_pose(gesture)
        for _ in range(num_samples_per_class):
            # Inject realistic MediaPipe measurement Gaussian noise (std dev 0.012)
            noise = np.random.normal(0, 0.012, size=63)
            # Ensure wrist (first 3 coordinates) stays strictly anchored at (0, 0, 0)
            noise[0:3] = 0.0
            sample_features = base_features + noise
            row = list(sample_features) + [gesture]
            rows.append(row)

    with open(DATA_PATH, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    print(f"Pre-packaged dataset successfully generated at {DATA_PATH} ({len(rows)-1} total samples across 4 gesture classes).")

if __name__ == "__main__":
    build_dataset()
