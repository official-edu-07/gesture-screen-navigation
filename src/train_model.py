# Note: Spatial tracking performance may degrade or fail if hand motion exceeds the sampling rate of a standard 30fps 720p webcam, particularly under high-frequency flickering from fluorescent lab lighting.

import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, accuracy_score

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "gestures.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "gesture_model.pkl")

def train_model():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Please run collect_data.py first.")

    dataset = pd.read_csv(DATA_PATH)
    if "session" not in dataset.columns:
        raise ValueError(
            "Dataset is missing a 'session' column. Re-collect data with src/collect_data.py "
            "using at least 2 distinct --session IDs to prevent frame leakage."
        )

    sessions = dataset["session"].astype(str)
    if sessions.nunique() < 2:
        raise ValueError(
            f"Found only {sessions.nunique()} recording session(s). "
            "Record at least 2 distinct sessions with --session for a valid group split."
        )

    features = dataset.drop(["label", "session"], axis=1).to_numpy()
    labels = dataset["label"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(features, labels, groups=sessions))
    x_train, x_test = features[train_idx], features[test_idx]
    y_train, y_test = labels.iloc[train_idx], labels.iloc[test_idx]

    classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    classifier.fit(x_train, y_train)

    predictions = classifier.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Session-split Model Accuracy: {accuracy * 100:.2f}%\n")
    print(classification_report(y_test, predictions, zero_division=0))

    joblib.dump(classifier, MODEL_PATH)
    print(f"Model exported successfully to {MODEL_PATH}")

if __name__ == "__main__":
    train_model()
