import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from main import (
    DEBOUNCE_COOLDOWN,
    SWIPE_WINDOW,
    detect_swipe,
    extract_normalized_landmarks,
    is_cooldown_active,
    predict_with_confidence,
)


def _make_landmarks(offset_x=0.0, offset_y=0.0, offset_z=0.0):
    return [
        SimpleNamespace(x=i * 0.01 + offset_x, y=i * 0.02 + offset_y, z=i * 0.03 + offset_z)
        for i in range(21)
    ]


def test_normalization_is_translation_invariant_and_wrist_origin():
    a = extract_normalized_landmarks(_make_landmarks(0.0, 0.0, 0.0))
    b = extract_normalized_landmarks(_make_landmarks(0.4, -0.3, 0.1))
    assert len(a) == 63
    assert a[:3] == [0.0, 0.0, 0.0]
    assert np.allclose(a, b)


def test_swipe_requires_full_window_and_detects_directions():
    assert detect_swipe([(0.0, 0.0)] * (SWIPE_WINDOW - 1)) is None

    def _buf(end_x, end_y):
        pts = [(0.5, 0.5)] * (SWIPE_WINDOW - 1)
        pts.append((end_x, end_y))
        return pts

    assert detect_swipe(_buf(0.1, 0.5)) == "SWIPE_LEFT"
    assert detect_swipe(_buf(0.9, 0.5)) == "SWIPE_RIGHT"
    assert detect_swipe(_buf(0.5, 0.1)) == "SCROLL_UP"
    assert detect_swipe(_buf(0.5, 0.9)) == "SCROLL_DOWN"
    assert detect_swipe(_buf(0.55, 0.55)) is None


def test_cooldown_window():
    assert is_cooldown_active(10.0, 9.0) is True
    assert is_cooldown_active(10.0 + DEBOUNCE_COOLDOWN, 10.0) is False
    assert is_cooldown_active(12.0, 10.0) is False


def test_predict_with_confidence_gates_unknown_poses():
    class DummyModel:
        classes_ = np.array(["BACK", "NONE", "OPEN", "SELECT"])

        def __init__(self, probs):
            self._probs = np.array([probs])

        def predict_proba(self, x):
            return self._probs

    low_conf = DummyModel([0.4, 0.2, 0.2, 0.2])
    assert predict_with_confidence(low_conf, [0.0] * 63, min_confidence=0.7) == ("NONE", 0.4)

    high_conf = DummyModel([0.05, 0.05, 0.05, 0.85])
    assert predict_with_confidence(high_conf, [0.0] * 63, min_confidence=0.7) == ("SELECT", 0.85)
